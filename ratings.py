from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from config import CS2_MAPS, TEAM_MAP_RATING_SNAPSHOT_PATH, TEAM_RATING_SNAPSHOT_PATH

INITIAL_ELO = 1500.0
BASE_K_FACTOR = 24.0
FORM_WINDOW = 5
INITIAL_MAP_ELO = 0.0
MAP_BASE_ALPHA = 0.18
MAP_FORM_WEIGHT = 0.1


def _map_win_pct_to_elo(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return INITIAL_MAP_ELO
    if 0.0 <= numeric <= 1.0:
        numeric *= 100.0
    probability = min(max(numeric / 100.0, 0.01), 0.99)
    return 400.0 * math.log10(probability / (1.0 - probability))


def _has_map_observation(value: Any, played: Any) -> bool:
    try:
        played_value = float(played)
    except (TypeError, ValueError):
        played_value = 0.0
    if played_value > 0.0:
        return True
    try:
        return abs(float(value)) > 1e-9
    except (TypeError, ValueError):
        return False


def _map_update_alpha(games_played: Any) -> float:
    try:
        sample_size = max(float(games_played), 0.0)
    except (TypeError, ValueError):
        sample_size = 0.0
    return MAP_BASE_ALPHA + min(sample_size, 20.0) / 20.0 * 0.12


def normalize_team_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


@dataclass
class TeamRatingState:
    name: str
    rating: float = INITIAL_ELO
    matches: int = 0
    wins: int = 0
    losses: int = 0
    recent_deltas: list[float] = field(default_factory=list)
    last_match_date: str | None = None

    @property
    def form(self) -> float:
        if not self.recent_deltas:
            return 0.0
        return sum(self.recent_deltas) / len(self.recent_deltas)

    def add_delta(self, delta: float) -> None:
        self.recent_deltas.append(float(delta))
        if len(self.recent_deltas) > FORM_WINDOW:
            self.recent_deltas = self.recent_deltas[-FORM_WINDOW:]


@dataclass
class TeamMapRatingState:
    rating: float = INITIAL_MAP_ELO
    observations: int = 0
    recent_deltas: list[float] = field(default_factory=list)
    last_match_date: str | None = None

    @property
    def form(self) -> float:
        if not self.recent_deltas:
            return 0.0
        return sum(self.recent_deltas) / len(self.recent_deltas)

    def add_delta(self, delta: float) -> None:
        self.recent_deltas.append(float(delta))
        if len(self.recent_deltas) > FORM_WINDOW:
            self.recent_deltas = self.recent_deltas[-FORM_WINDOW:]


def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + (10.0 ** ((rating_b - rating_a) / 400.0)))


def _k_factor(matches_a: int, matches_b: int) -> float:
    least = min(matches_a, matches_b)
    if least < 10:
        return BASE_K_FACTOR * 1.25
    if least < 25:
        return BASE_K_FACTOR * 1.10
    return BASE_K_FACTOR


def _sorted_match_rows(frame: pl.DataFrame) -> list[dict[str, Any]]:
    sort_columns = [column for column in ("match_date", "match_id", "team_a", "team_b") if column in frame.columns]
    working = frame.with_row_index("_row_nr")
    if sort_columns:
        working = working.sort(sort_columns + ["_row_nr"])
    return working.to_dicts()


def _build_rating_states(
    frame: pl.DataFrame,
) -> tuple[list[int], list[float], list[float], dict[str, TeamRatingState]]:
    row_ids: list[int] = []
    elo_diffs: list[float] = []
    form_diffs: list[float] = []
    states: dict[str, TeamRatingState] = {}

    for row in _sorted_match_rows(frame):
        row_ids.append(int(row["_row_nr"]))
        team_a_name = str(row.get("team_a") or "")
        team_b_name = str(row.get("team_b") or "")
        team_a_key = normalize_team_name(team_a_name)
        team_b_key = normalize_team_name(team_b_name)

        if not team_a_key or not team_b_key or team_a_key == team_b_key:
            elo_diffs.append(0.0)
            form_diffs.append(0.0)
            continue

        state_a = states.setdefault(team_a_key, TeamRatingState(name=team_a_name))
        state_b = states.setdefault(team_b_key, TeamRatingState(name=team_b_name))
        if team_a_name and not state_a.name:
            state_a.name = team_a_name
        if team_b_name and not state_b.name:
            state_b.name = team_b_name

        elo_diffs.append(round(state_a.rating - state_b.rating, 4))
        form_diffs.append(round(state_a.form - state_b.form, 4))

        try:
            label = int(row.get("label"))
        except (TypeError, ValueError):
            label = 0
        label = 1 if label == 1 else 0

        expected_a = _expected_score(state_a.rating, state_b.rating)
        k = _k_factor(state_a.matches, state_b.matches)
        delta_a = k * (label - expected_a)
        delta_b = -delta_a

        state_a.rating += delta_a
        state_b.rating += delta_b
        state_a.matches += 1
        state_b.matches += 1
        state_a.wins += 1 if label == 1 else 0
        state_a.losses += 0 if label == 1 else 1
        state_b.wins += 0 if label == 1 else 1
        state_b.losses += 1 if label == 1 else 0
        state_a.add_delta(delta_a)
        state_b.add_delta(delta_b)
        match_date = str(row.get("match_date") or "") or None
        state_a.last_match_date = match_date
        state_b.last_match_date = match_date

    return row_ids, elo_diffs, form_diffs, states


def augment_frame_with_team_ratings(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return frame
    required = {"team_a", "team_b", "label"}
    if not required.issubset(frame.columns):
        return frame.with_columns(
            pl.lit(0.0).alias("team_elo_diff"),
            pl.lit(0.0).alias("team_elo_form_diff"),
        )
    if {"team_elo_diff", "team_elo_form_diff"}.issubset(frame.columns):
        return frame

    row_ids, elo_diffs, form_diffs, _ = _build_rating_states(frame)
    rating_frame = pl.DataFrame(
        {
            "_row_nr": row_ids,
            "team_elo_diff": elo_diffs,
            "team_elo_form_diff": form_diffs,
        }
    )
    return (
        frame.with_row_index("_row_nr")
        .join(rating_frame, on="_row_nr", how="left")
        .drop("_row_nr")
        .with_columns(
            pl.col("team_elo_diff").cast(pl.Float64, strict=False).fill_null(0.0),
            pl.col("team_elo_form_diff").cast(pl.Float64, strict=False).fill_null(0.0),
        )
    )


def augment_frame_with_map_ratings(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return frame

    row_ids: list[int] = []
    dynamic_columns: dict[str, list[float]] = {}
    states: dict[str, dict[str, TeamMapRatingState]] = {}

    for map_name in CS2_MAPS:
        dynamic_columns[f"team1_{map_name}_elo_dynamic"] = []
        dynamic_columns[f"team2_{map_name}_elo_dynamic"] = []
        dynamic_columns[f"team1_{map_name}_form_dynamic"] = []
        dynamic_columns[f"team2_{map_name}_form_dynamic"] = []

    for row in _sorted_match_rows(frame):
        row_ids.append(int(row["_row_nr"]))
        team_a_key = normalize_team_name(row.get("team_a"))
        team_b_key = normalize_team_name(row.get("team_b"))
        team_a_states = states.setdefault(team_a_key, {}) if team_a_key else {}
        team_b_states = states.setdefault(team_b_key, {}) if team_b_key else {}

        for map_name in CS2_MAPS:
            state_a = team_a_states.setdefault(map_name, TeamMapRatingState())
            state_b = team_b_states.setdefault(map_name, TeamMapRatingState())
            dynamic_columns[f"team1_{map_name}_elo_dynamic"].append(
                round(state_a.rating, 4)
            )
            dynamic_columns[f"team2_{map_name}_elo_dynamic"].append(
                round(state_b.rating, 4)
            )
            dynamic_columns[f"team1_{map_name}_form_dynamic"].append(
                round(state_a.form, 4)
            )
            dynamic_columns[f"team2_{map_name}_form_dynamic"].append(
                round(state_b.form, 4)
            )

            a_col = f"team1_{map_name}"
            b_col = f"team2_{map_name}"
            a_played_col = f"team1_{map_name}_played"
            b_played_col = f"team2_{map_name}_played"

            a_has_observation = _has_map_observation(
                row.get(a_col), row.get(a_played_col)
            )
            b_has_observation = _has_map_observation(
                row.get(b_col), row.get(b_played_col)
            )

            if a_has_observation:
                observed_a = _map_win_pct_to_elo(row.get(a_col))
                delta_a = _map_update_alpha(row.get(a_played_col)) * (
                    observed_a - state_a.rating
                )
                state_a.rating += delta_a
                state_a.observations += 1
                state_a.add_delta(delta_a)
                state_a.last_match_date = str(row.get("match_date") or "") or None

            if b_has_observation:
                observed_b = _map_win_pct_to_elo(row.get(b_col))
                delta_b = _map_update_alpha(row.get(b_played_col)) * (
                    observed_b - state_b.rating
                )
                state_b.rating += delta_b
                state_b.observations += 1
                state_b.add_delta(delta_b)
                state_b.last_match_date = str(row.get("match_date") or "") or None

    rating_frame = pl.DataFrame({"_row_nr": row_ids, **dynamic_columns})
    return (
        frame.with_row_index("_row_nr")
        .join(rating_frame, on="_row_nr", how="left")
        .drop("_row_nr")
        .with_columns(
            [
                pl.col(column).cast(pl.Float64, strict=False).fill_null(0.0)
                for column in dynamic_columns
            ]
        )
    )


def build_team_rating_snapshot(frame: pl.DataFrame) -> dict[str, dict[str, Any]]:
    if frame.is_empty() or not {"team_a", "team_b", "label"}.issubset(frame.columns):
        return {}
    _, _, _, states = _build_rating_states(frame)
    snapshot: dict[str, dict[str, Any]] = {}
    for team_key, state in states.items():
        snapshot[team_key] = {
            "team_name": state.name,
            "rating": round(state.rating, 4),
            "form": round(state.form, 4),
            "matches": state.matches,
            "wins": state.wins,
            "losses": state.losses,
            "last_match_date": state.last_match_date,
        }
    return snapshot


def build_team_map_rating_snapshot(frame: pl.DataFrame) -> dict[str, dict[str, Any]]:
    if frame.is_empty() or not {"team_a", "team_b"}.issubset(frame.columns):
        return {}

    states: dict[str, dict[str, TeamMapRatingState]] = {}
    seen_match_ids: set[str] = set()
    for row in _sorted_match_rows(frame):
        match_id = str(row.get("match_id") or "")
        if match_id and match_id in seen_match_ids:
            continue
        if match_id:
            seen_match_ids.add(match_id)
        team_a_key = normalize_team_name(row.get("team_a"))
        team_b_key = normalize_team_name(row.get("team_b"))
        team_a_states = states.setdefault(team_a_key, {}) if team_a_key else {}
        team_b_states = states.setdefault(team_b_key, {}) if team_b_key else {}

        for map_name in CS2_MAPS:
            state_a = team_a_states.setdefault(map_name, TeamMapRatingState())
            state_b = team_b_states.setdefault(map_name, TeamMapRatingState())
            a_col = f"team1_{map_name}"
            b_col = f"team2_{map_name}"
            a_played_col = f"team1_{map_name}_played"
            b_played_col = f"team2_{map_name}_played"

            if _has_map_observation(row.get(a_col), row.get(a_played_col)):
                observed_a = _map_win_pct_to_elo(row.get(a_col))
                delta_a = _map_update_alpha(row.get(a_played_col)) * (
                    observed_a - state_a.rating
                )
                state_a.rating += delta_a
                state_a.observations += 1
                state_a.add_delta(delta_a)
                state_a.last_match_date = str(row.get("match_date") or "") or None

            if _has_map_observation(row.get(b_col), row.get(b_played_col)):
                observed_b = _map_win_pct_to_elo(row.get(b_col))
                delta_b = _map_update_alpha(row.get(b_played_col)) * (
                    observed_b - state_b.rating
                )
                state_b.rating += delta_b
                state_b.observations += 1
                state_b.add_delta(delta_b)
                state_b.last_match_date = str(row.get("match_date") or "") or None

    snapshot: dict[str, dict[str, Any]] = {}
    for team_key, map_states in states.items():
        payload: dict[str, Any] = {}
        for map_name, state in map_states.items():
            payload[map_name] = {
                "rating": round(state.rating, 4),
                "form": round(state.form, 4),
                "observations": state.observations,
                "last_match_date": state.last_match_date,
            }
        snapshot[team_key] = payload
    return snapshot


def save_team_rating_snapshot(
    snapshot: dict[str, dict[str, Any]],
    path: Path = TEAM_RATING_SNAPSHOT_PATH,
) -> None:
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")


def save_team_map_rating_snapshot(
    snapshot: dict[str, dict[str, Any]],
    path: Path = TEAM_MAP_RATING_SNAPSHOT_PATH,
) -> None:
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")


def load_team_rating_snapshot(
    path: Path = TEAM_RATING_SNAPSHOT_PATH,
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def load_team_map_rating_snapshot(
    path: Path = TEAM_MAP_RATING_SNAPSHOT_PATH,
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def get_team_rating_features(
    team_name: str | None,
    snapshot: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    key = normalize_team_name(team_name)
    payload = (snapshot or {}).get(key) or {}
    return {
        "rating": float(payload.get("rating") or INITIAL_ELO),
        "form": float(payload.get("form") or 0.0),
        "matches": float(payload.get("matches") or 0.0),
    }


def get_team_map_rating_features(
    team_name: str | None,
    map_name: str | None,
    snapshot: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    team_key = normalize_team_name(team_name)
    normalized_map = str(map_name or "").strip().lower()
    payload = ((snapshot or {}).get(team_key) or {}).get(normalized_map) or {}
    return {
        "rating": float(payload.get("rating") or INITIAL_MAP_ELO),
        "form": float(payload.get("form") or 0.0),
        "observations": float(payload.get("observations") or 0.0),
    }


def blend_map_elo(
    map_win_pct: Any,
    *,
    dynamic_rating: Any = 0.0,
    dynamic_form: Any = 0.0,
    games_played: Any = 0.0,
) -> float:
    try:
        dynamic_rating_value = float(dynamic_rating)
    except (TypeError, ValueError):
        dynamic_rating_value = INITIAL_MAP_ELO
    try:
        dynamic_form_value = float(dynamic_form)
    except (TypeError, ValueError):
        dynamic_form_value = 0.0
    try:
        games_played_value = max(float(games_played), 0.0)
    except (TypeError, ValueError):
        games_played_value = 0.0

    live_available = _has_map_observation(map_win_pct, games_played_value)
    if not live_available:
        return round(dynamic_rating_value + (dynamic_form_value * MAP_FORM_WEIGHT), 4)

    live_rating = _map_win_pct_to_elo(map_win_pct)
    live_weight = 0.45 + min(games_played_value, 20.0) / 20.0 * 0.25
    dynamic_weight = 1.0 - live_weight
    blended = (
        (live_rating * live_weight)
        + (dynamic_rating_value * dynamic_weight)
        + (dynamic_form_value * MAP_FORM_WEIGHT)
    )
    return round(blended, 4)
