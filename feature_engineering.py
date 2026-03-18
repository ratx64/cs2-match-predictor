from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
import math
from typing import Any

import polars as pl

from config import CS2_MAPS, FEATURE_COLUMNS, MAP_FEATURE_COLUMNS, MAP_NAME_TO_ID
from ratings import (
    blend_map_elo,
    get_team_map_rating_features,
    get_team_rating_features,
    load_team_map_rating_snapshot,
    load_team_rating_snapshot,
)

EPSILON = 1e-6
PLAYER_SORT_KEYS = ("rating_3_0", "rating_2_1", "rating_2_0", "rating", "impact", "kills")


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text or text in {"-", "N/A", "TBD"}:
        return default
    text = text.replace("%", "").replace(",", "").replace("+", "")
    try:
        return float(text)
    except ValueError:
        return default


def _percentage_points(value: Any) -> float:
    parsed = _safe_float(value, default=0.0)
    if 0.0 <= parsed <= 1.0:
        return parsed * 100.0
    return parsed


def map_win_pct_to_elo(value: Any) -> float:
    pct_points = _percentage_points(value)
    probability = min(max(pct_points / 100.0, 0.01), 0.99)
    return 400.0 * math.log10(probability / (1.0 - probability))


def _first_value(
    container: dict[str, Any] | None, candidates: Iterable[str], default: float = 0.0
) -> float:
    if not container:
        return default
    for key in candidates:
        if key in container and container[key] is not None:
            return _safe_float(container[key], default=default)
    return default


def _normalize_map_name(value: Any) -> str:
    return str(value or "").strip().lower()


def _players_list(payload: Any) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("players", "roster", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def _sort_players(players: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        players,
        key=lambda player: tuple(
            _safe_float(player.get(key)) for key in PLAYER_SORT_KEYS
        ),
        reverse=True,
    )


def _player_average(
    players: list[dict[str, Any]],
    metric_keys: Iterable[str],
    limit: int,
) -> float:
    ranked_players = _sort_players(players)[:limit]
    if not ranked_players:
        return 0.0
    values = [_first_value(player, metric_keys) for player in ranked_players]
    return sum(values) / len(values) if values else 0.0


def _player_depth_average(
    players: list[dict[str, Any]],
    metric_keys: Iterable[str],
    start_index: int,
) -> float:
    ranked_players = _sort_players(players)[start_index:]
    if not ranked_players:
        return 0.0
    values = [_first_value(player, metric_keys) for player in ranked_players]
    return sum(values) / len(values) if values else 0.0


def _player_std(players: list[dict[str, Any]], metric_keys: Iterable[str]) -> float:
    ranked_players = _sort_players(players)[:5]
    if not ranked_players:
        return 0.0
    values = [_first_value(player, metric_keys) for player in ranked_players]
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return variance**0.5


@lru_cache(maxsize=1)
def _team_rating_snapshot() -> dict[str, dict[str, Any]]:
    return load_team_rating_snapshot()


@lru_cache(maxsize=1)
def _team_map_rating_snapshot() -> dict[str, dict[str, Any]]:
    return load_team_map_rating_snapshot()


def _map_stats_lookup(team: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = team.get("map_stats") or team.get("maps") or {}
    if isinstance(raw, dict):
        return {
            _normalize_map_name(name): stats
            for name, stats in raw.items()
            if isinstance(stats, dict)
        }
    if isinstance(raw, list):
        mapped: dict[str, dict[str, Any]] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = item.get("map") or item.get("map_name") or item.get("name")
            mapped[_normalize_map_name(name)] = item
        return mapped
    return {}


def _map_average(
    team: dict[str, Any], maps: list[str], metric_keys: Iterable[str]
) -> float:
    map_lookup = _map_stats_lookup(team)
    selected_maps = [
        _normalize_map_name(name)
        for name in maps
        if _normalize_map_name(name) in map_lookup
    ]
    if not selected_maps:
        selected_maps = list(map_lookup.keys())
    if not selected_maps:
        return 0.0

    values = [
        _first_value(map_lookup[map_name], metric_keys) for map_name in selected_maps
    ]
    return sum(values) / len(values) if values else 0.0


def _stat_or_map_average(
    stats_container: dict[str, Any] | None,
    stat_keys: Iterable[str],
    team: dict[str, Any],
    maps: list[str],
    map_keys: Iterable[str],
) -> float:
    direct = _first_value(stats_container, stat_keys, default=0.0)
    if direct > 0.0:
        return direct
    return _map_average(team, maps, map_keys)


def _recent_form_win_pct(team: dict[str, Any]) -> float:
    recent_maps = team.get("recent_maps") or team.get("last_10_maps") or []
    if isinstance(recent_maps, dict):
        if "wins" in recent_maps and "played" in recent_maps:
            played = max(_safe_float(recent_maps.get("played")), 1.0)
            return _safe_float(recent_maps.get("wins")) / played
        recent_maps = recent_maps.get("items") or []

    if not isinstance(recent_maps, list) or not recent_maps:
        return _first_value(team, ("recent_form_win_pct", "last_10_map_win_pct"))

    results = []
    for item in recent_maps[:10]:
        if isinstance(item, dict):
            if "win" in item:
                results.append(1.0 if item["win"] else 0.0)
            elif "result" in item:
                result = str(item["result"]).strip().lower()
                results.append(1.0 if result in {"win", "w"} else 0.0)
        elif isinstance(item, str):
            results.append(1.0 if item.strip().lower() in {"win", "w"} else 0.0)
        elif isinstance(item, bool):
            results.append(1.0 if item else 0.0)
    return sum(results) / len(results) if results else 0.0


def _ranking_tier(team: dict[str, Any]) -> float:
    direct = _first_value(team, ("ranking_tier", "rank_tier"), default=-1.0)
    if direct > 0:
        return direct

    rank = _first_value(team, ("world_rank", "rank", "ranking"), default=999.0)
    if rank <= 5:
        return 1.0
    if rank <= 10:
        return 2.0
    if rank <= 20:
        return 3.0
    return 4.0


def _roster_stability_days(team: dict[str, Any]) -> float:
    return _first_value(
        team,
        ("roster_stability_days", "days_since_last_change", "lineup_stability_days"),
    )


def _h2h_map_pool_win_pct(
    team_slot: str, h2h: dict[str, Any], maps: list[str]
) -> float:
    map_pool = h2h.get("map_pool") or {}
    if isinstance(map_pool, dict):
        selected = []
        for map_name in maps:
            map_stats = map_pool.get(map_name) or map_pool.get(
                _normalize_map_name(map_name)
            )
            if not isinstance(map_stats, dict):
                continue
            selected.append(
                _first_value(
                    map_stats,
                    (
                        f"{team_slot}_win_pct",
                        f"{team_slot}_map_win_pct",
                        team_slot,
                    ),
                )
            )
        if selected:
            return sum(selected) / len(selected)

    return _first_value(
        h2h,
        (
            f"{team_slot}_win_pct",
            f"{team_slot}_map_pool_win_pct",
        ),
    )


class FeatureEngineer:
    def build_feature_frame(self, match_contexts: list[dict[str, Any]]) -> pl.DataFrame:
        if not match_contexts:
            return pl.DataFrame(
                schema={column: pl.Float64 for column in FEATURE_COLUMNS}
            )

        base_rows = [self._build_base_row(context) for context in match_contexts]
        frame = pl.DataFrame(base_rows, strict=False)

        numeric_columns = [
            "team_a_rating_3m",
            "team_b_rating_3m",
            "team_a_top2_player_rating_3m",
            "team_b_top2_player_rating_3m",
            "team_a_adr_3m",
            "team_b_adr_3m",
            "team_a_adr_6m",
            "team_b_adr_6m",
            "team_a_kd_3m",
            "team_b_kd_3m",
            "team_a_veto_map_win_pct",
            "team_b_veto_map_win_pct",
            "team_a_recent_form_win_pct",
            "team_b_recent_form_win_pct",
            "team_a_opening_duel_win_pct",
            "team_b_opening_duel_win_pct",
            "team_a_utility_damage",
            "team_b_utility_damage",
            "team_a_h2h_map_pool_win_pct",
            "team_b_h2h_map_pool_win_pct",
            "team_a_ranking_tier",
            "team_b_ranking_tier",
            "team_a_roster_stability_days",
            "team_b_roster_stability_days",
            "team_a_player_kpr",
            "team_b_player_kpr",
            "team_a_player_hs_pct",
            "team_b_player_hs_pct",
            "team_a_player_clutch_win_pct",
            "team_b_player_clutch_win_pct",
            "team_a_player_impact",
            "team_b_player_impact",
        ]

        frame = frame.with_columns(
            [
                pl.col(column).cast(pl.Float64, strict=False).fill_null(0.0)
                for column in numeric_columns
            ]
        )

        feature_frame = (
            frame.with_columns(
                (pl.col("team_a_rating_3m") - pl.col("team_b_rating_3m")).alias(
                    "team_rating_diff_3m"
                ),
                (
                    pl.col("team_a_top2_player_rating_3m")
                    - pl.col("team_b_top2_player_rating_3m")
                ).alias("top2_player_rating_diff_3m"),
                (pl.col("team_a_adr_3m") - pl.col("team_b_adr_3m")).alias(
                    "adr_diff_3m"
                ),
                (pl.col("team_a_adr_6m") - pl.col("team_b_adr_6m")).alias(
                    "adr_diff_6m"
                ),
                (pl.col("team_a_kd_3m") - pl.col("team_b_kd_3m")).alias("kd_diff_3m"),
                (
                    pl.col("team_a_veto_map_win_pct")
                    - pl.col("team_b_veto_map_win_pct")
                ).alias("map_win_pct_diff_veto"),
                (
                    pl.col("team_a_recent_form_win_pct")
                    - pl.col("team_b_recent_form_win_pct")
                ).alias("recent_form_win_pct_diff"),
                (
                    pl.col("team_a_opening_duel_win_pct")
                    - pl.col("team_b_opening_duel_win_pct")
                ).alias("opening_duel_win_pct_diff"),
                (
                    pl.col("team_a_utility_damage") - pl.col("team_b_utility_damage")
                ).alias("utility_damage_diff"),
                (
                    pl.col("team_a_h2h_map_pool_win_pct")
                    - pl.col("team_b_h2h_map_pool_win_pct")
                ).alias("h2h_map_pool_win_pct_diff"),
                (pl.col("team_b_ranking_tier") - pl.col("team_a_ranking_tier")).alias(
                    "ranking_tier_diff"
                ),
                (
                    pl.col("team_a_roster_stability_days")
                    - pl.col("team_b_roster_stability_days")
                ).alias("roster_stability_diff_days"),
                (pl.col("team_a_player_kpr") - pl.col("team_b_player_kpr")).alias(
                    "player_kpr_diff"
                ),
                (pl.col("team_a_player_hs_pct") - pl.col("team_b_player_hs_pct")).alias(
                    "player_hs_pct_diff"
                ),
                (
                    pl.col("team_a_player_clutch_win_pct")
                    - pl.col("team_b_player_clutch_win_pct")
                ).alias("player_clutch_win_pct_diff"),
                (pl.col("team_a_player_impact") - pl.col("team_b_player_impact")).alias(
                    "player_impact_diff"
                ),
                self._ratio_expr("team_a_rating_3m", "team_b_rating_3m").alias(
                    "team_rating_ratio_3m"
                ),
                self._ratio_expr("team_a_adr_3m", "team_b_adr_3m").alias(
                    "adr_ratio_3m"
                ),
            )
            .with_columns(
                (
                    (pl.col("top2_player_rating_diff_3m") + pl.col("player_kpr_diff"))
                    * (1.0 + pl.col("player_impact_diff"))
                ).alias("firepower_interaction"),
                (
                    (
                        pl.col("map_win_pct_diff_veto")
                        + pl.col("recent_form_win_pct_diff")
                    )
                    * (1.0 + pl.col("h2h_map_pool_win_pct_diff"))
                ).alias("map_edge_interaction"),
            )
            .with_columns(
                [
                    pl.col(column).cast(pl.Float64, strict=False).fill_null(0.0)
                    for column in FEATURE_COLUMNS
                ]
            )
        )

        selected_columns = [
            column
            for column in ("match_id", "team_a", "team_b", "best_of", "label")
            if column in feature_frame.columns
        ]
        selected_columns.extend(FEATURE_COLUMNS)
        return feature_frame.select(selected_columns)

    def build_feature_row(self, match_context: dict[str, Any]) -> dict[str, Any]:
        frame = self.build_feature_frame([match_context])
        if frame.is_empty():
            return {}
        return frame.to_dicts()[0]

    def _build_base_row(self, context: dict[str, Any]) -> dict[str, Any]:
        team_a = context.get("team_a") or {}
        team_b = context.get("team_b") or {}
        team_a_stats_3m = team_a.get("stats_3m") or {}
        team_b_stats_3m = team_b.get("stats_3m") or {}
        team_a_stats_6m = team_a.get("stats_6m") or team_a_stats_3m
        team_b_stats_6m = team_b.get("stats_6m") or team_b_stats_3m
        team_a_players_3m = _players_list(
            team_a.get("players_3m") or team_a.get("player_stats_3m")
        )
        team_b_players_3m = _players_list(
            team_b.get("players_3m") or team_b.get("player_stats_3m")
        )
        maps = (
            context.get("veto_maps")
            or context.get("projected_maps")
            or context.get("maps")
            or []
        )
        h2h = context.get("h2h") or {}
        rating_snapshot = _team_rating_snapshot()
        team_a_rating_state = get_team_rating_features(team_a.get("name"), rating_snapshot)
        team_b_rating_state = get_team_rating_features(team_b.get("name"), rating_snapshot)

        base_row: dict[str, Any] = {
            "match_id": context.get("match_id"),
            "team_a": team_a.get("name") or context.get("team_a_name"),
            "team_b": team_b.get("name") or context.get("team_b_name"),
            "best_of": _safe_float(context.get("best_of")),
            "team_a_rating_3m": _first_value(
                team_a_stats_3m, ("rating_3_0", "rating_2_1", "rating_2_0", "rating")
            ),
            "team_b_rating_3m": _first_value(
                team_b_stats_3m, ("rating_3_0", "rating_2_1", "rating_2_0", "rating")
            ),
            "team_a_top2_player_rating_3m": _player_average(
                team_a_players_3m,
                ("rating_3_0", "rating_2_1", "rating_2_0", "rating"),
                limit=2,
            ),
            "team_b_top2_player_rating_3m": _player_average(
                team_b_players_3m,
                ("rating_3_0", "rating_2_1", "rating_2_0", "rating"),
                limit=2,
            ),
            "team_a_adr_3m": _first_value(
                team_a_stats_3m, ("adr", "average_damage_per_round")
            ),
            "team_b_adr_3m": _first_value(
                team_b_stats_3m, ("adr", "average_damage_per_round")
            ),
            "team_a_adr_6m": _first_value(
                team_a_stats_6m, ("adr", "average_damage_per_round")
            ),
            "team_b_adr_6m": _first_value(
                team_b_stats_6m, ("adr", "average_damage_per_round")
            ),
            "team_a_kd_3m": _first_value(team_a_stats_3m, ("k_d", "kd", "k_d_ratio")),
            "team_b_kd_3m": _first_value(team_b_stats_3m, ("k_d", "kd", "k_d_ratio")),
            "team_a_veto_map_win_pct": _map_average(
                team_a, maps, ("win_pct", "win_rate", "win_percentage")
            ),
            "team_b_veto_map_win_pct": _map_average(
                team_b, maps, ("win_pct", "win_rate", "win_percentage")
            ),
            "team_a_recent_form_win_pct": _recent_form_win_pct(team_a),
            "team_b_recent_form_win_pct": _recent_form_win_pct(team_b),
            "team_a_opening_duel_win_pct": _stat_or_map_average(
                team_a_stats_3m,
                (
                    "opening_duel_win_pct",
                    "opening_kill_win_pct",
                    "opening_duels_won_pct",
                ),
                team_a,
                maps,
                (
                    "opening_duel_win_pct",
                    "first_kill_round_win_pct",
                ),
            ),
            "team_b_opening_duel_win_pct": _stat_or_map_average(
                team_b_stats_3m,
                (
                    "opening_duel_win_pct",
                    "opening_kill_win_pct",
                    "opening_duels_won_pct",
                ),
                team_b,
                maps,
                (
                    "opening_duel_win_pct",
                    "first_kill_round_win_pct",
                ),
            ),
            "team_a_utility_damage": _first_value(
                team_a_stats_3m,
                ("utility_damage", "utility_damage_per_round", "udpr"),
            ),
            "team_b_utility_damage": _first_value(
                team_b_stats_3m,
                ("utility_damage", "utility_damage_per_round", "udpr"),
            ),
            "team_a_h2h_map_pool_win_pct": _h2h_map_pool_win_pct("team1", h2h, maps),
            "team_b_h2h_map_pool_win_pct": _h2h_map_pool_win_pct("team2", h2h, maps),
            "team_a_ranking_tier": _ranking_tier(team_a),
            "team_b_ranking_tier": _ranking_tier(team_b),
            "team_a_roster_stability_days": _roster_stability_days(team_a),
            "team_b_roster_stability_days": _roster_stability_days(team_b),
            "team_a_player_kpr": _player_average(
                team_a_players_3m, ("kpr", "kills_per_round"), limit=5
            ),
            "team_b_player_kpr": _player_average(
                team_b_players_3m, ("kpr", "kills_per_round"), limit=5
            ),
            "team_a_player_hs_pct": _player_average(
                team_a_players_3m, ("hs_pct", "headshot_pct"), limit=5
            ),
            "team_b_player_hs_pct": _player_average(
                team_b_players_3m, ("hs_pct", "headshot_pct"), limit=5
            ),
            "team_a_player_clutch_win_pct": _player_average(
                team_a_players_3m,
                ("clutch_win_pct", "clutches_pct", "clutches_won_pct"),
                limit=5,
            ),
            "team_b_player_clutch_win_pct": _player_average(
                team_b_players_3m,
                ("clutch_win_pct", "clutches_pct", "clutches_won_pct"),
                limit=5,
            ),
            "team_a_player_impact": _player_average(
                team_a_players_3m, ("impact", "impact_rating"), limit=5
            ),
            "team_b_player_impact": _player_average(
                team_b_players_3m, ("impact", "impact_rating"), limit=5
            ),
            "player_rating_depth_diff": _player_depth_average(
                team_a_players_3m,
                ("rating_3_0", "rating_2_1", "rating_2_0", "rating"),
                start_index=2,
            )
            - _player_depth_average(
                team_b_players_3m,
                ("rating_3_0", "rating_2_1", "rating_2_0", "rating"),
                start_index=2,
            ),
            "lineup_balance_diff": _player_std(
                team_b_players_3m,
                ("rating_3_0", "rating_2_1", "rating_2_0", "rating"),
            )
            - _player_std(
                team_a_players_3m,
                ("rating_3_0", "rating_2_1", "rating_2_0", "rating"),
            ),
            "team_elo_diff": team_a_rating_state["rating"] - team_b_rating_state["rating"],
            "team_elo_form_diff": team_a_rating_state["form"] - team_b_rating_state["form"],
        }

        for key in ("team_a_veto_map_win_pct", "team_b_veto_map_win_pct"):
            base_row[key] = _percentage_points(base_row.get(key))

        actual_winner = context.get("actual_winner")
        if actual_winner is not None:
            team_a_name = str(base_row.get("team_a") or "").strip().lower()
            base_row["label"] = (
                1 if str(actual_winner).strip().lower() == team_a_name else 0
            )

        return base_row

    @staticmethod
    def _ratio_expr(numerator: str, denominator: str) -> pl.Expr:
        return (
            pl.when(pl.col(denominator).abs() > EPSILON)
            .then(pl.col(numerator) / pl.col(denominator))
            .otherwise(0.0)
        )

    def build_map_feature_frame(
        self, match_contexts: list[dict[str, Any]]
    ) -> pl.DataFrame:
        """Build one feature row per (match, map) pair for per-map prediction.

        Each row contains all base FEATURE_COLUMNS plus map-specific columns:
        map_id, team_a_map_win_pct, team_b_map_win_pct, map_win_pct_diff,
        map_win_pct_ratio, team_a_map_games_played, team_b_map_games_played.
        A ``map_name`` string column is also included for readability.
        """
        rows: list[dict[str, Any]] = []
        for ctx in match_contexts:
            veto_maps: list[str] = ctx.get("veto_maps") or []
            if not veto_maps:
                continue

            team_a = ctx.get("team_a") or {}
            team_b = ctx.get("team_b") or {}
            map_stats_a = _map_stats_lookup(team_a)
            map_stats_b = _map_stats_lookup(team_b)
            map_rating_snapshot = _team_map_rating_snapshot()

            base_frame = self.build_feature_frame([ctx])
            if base_frame.is_empty():
                continue
            base_row = base_frame.to_dicts()[0]

            for map_name in veto_maps:
                norm = _normalize_map_name(map_name)
                a_stats = map_stats_a.get(norm, {})
                b_stats = map_stats_b.get(norm, {})

                a_wp = _percentage_points(
                    _first_value(a_stats, ("win_pct", "win_rate", "win_percentage"))
                )
                b_wp = _percentage_points(
                    _first_value(b_stats, ("win_pct", "win_rate", "win_percentage"))
                )
                a_games = _safe_float(
                    a_stats.get("total")
                    or a_stats.get("games_played")
                    or a_stats.get("played")
                )
                b_games = _safe_float(
                    b_stats.get("total")
                    or b_stats.get("games_played")
                    or b_stats.get("played")
                )
                diff = a_wp - b_wp
                ratio = a_wp / b_wp if b_wp > EPSILON else 0.0
                a_dynamic = get_team_map_rating_features(
                    team_a.get("name"), norm, map_rating_snapshot
                )
                b_dynamic = get_team_map_rating_features(
                    team_b.get("name"), norm, map_rating_snapshot
                )
                a_map_elo = blend_map_elo(
                    a_wp,
                    dynamic_rating=a_dynamic.get("rating"),
                    dynamic_form=a_dynamic.get("form"),
                    games_played=a_games,
                )
                b_map_elo = blend_map_elo(
                    b_wp,
                    dynamic_rating=b_dynamic.get("rating"),
                    dynamic_form=b_dynamic.get("form"),
                    games_played=b_games,
                )

                rows.append(
                    {
                        **base_row,
                        "map_name": norm,
                        "map_id": float(MAP_NAME_TO_ID.get(norm, len(CS2_MAPS))),
                        "team_a_map_win_pct": a_wp,
                        "team_b_map_win_pct": b_wp,
                        "map_win_pct_diff": diff,
                        "map_win_pct_ratio": ratio,
                        "team_a_map_games_played": a_games,
                        "team_b_map_games_played": b_games,
                        "team_a_map_elo": a_map_elo,
                        "team_b_map_elo": b_map_elo,
                        "map_elo_diff": a_map_elo - b_map_elo,
                    }
                )

        if not rows:
            schema = {col: pl.Float64 for col in MAP_FEATURE_COLUMNS}
            schema["map_name"] = pl.Utf8
            return pl.DataFrame(schema=schema)

        frame = pl.DataFrame(rows, strict=False)
        cast_exprs = [
            pl.col(col).cast(pl.Float64, strict=False).fill_null(0.0)
            for col in MAP_FEATURE_COLUMNS
            if col in frame.columns
        ]
        if cast_exprs:
            frame = frame.with_columns(cast_exprs)
        return frame


_ENGINEER = FeatureEngineer()


def build_feature_frame(match_contexts: list[dict[str, Any]]) -> pl.DataFrame:
    return _ENGINEER.build_feature_frame(match_contexts)


def build_feature_row(match_context: dict[str, Any]) -> dict[str, Any]:
    return _ENGINEER.build_feature_row(match_context)


def build_map_feature_frame(match_contexts: list[dict[str, Any]]) -> pl.DataFrame:
    """Module-level convenience wrapper around FeatureEngineer.build_map_feature_frame."""
    return _ENGINEER.build_map_feature_frame(match_contexts)
