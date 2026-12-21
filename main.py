from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sqlite3
import threading
from dataclasses import asdict
from datetime import date, datetime, timedelta
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

import polars as pl
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from config import (
    CLOSE_ODDS_ENABLED,
    CLOSE_ODDS_INTERVAL_MINUTES,
    CONFIDENCE_THRESHOLD,
    LATE_ODDS_ENABLED,
    PAPER_MIN_CONFIDENCE,
    PAPER_MIN_EDGE,
    PAPER_UNIT_STAKE,
    FEATURE_COLUMNS,
    MAX_EVENT_TIER,
    MAX_TEAM_WORLD_RANK,
    MAX_PIPELINE_MINUTES,
    MATCH_CONTEXT_TIMEOUT_SECONDS,
    MIN_EVENT_STAR_RATING,
    PREDICTION_DAYS_AHEAD,
    PREDICTION_EVENING_ENABLED,
    PREDICTION_EVENING_HOUR,
    PREDICTION_EVENING_MINUTE,
    PREDICTION_RUN_HOUR,
    PREDICTION_RUN_MINUTE,
    PREDICTION_TIMEZONE,
    SQLITE_DB,
    TELEGRAM_REPORT_HOUR,
    TELEGRAM_REPORT_MINUTE,
    TELEGRAM_REPORTS_ENABLED,
    TEAM_STATS_WINDOW_LONG_DAYS,
    TEAM_STATS_WINDOW_SHORT_DAYS,
    TRAINING_LOOKBACK_DAYS,
    UNDERDOG_CONFIDENCE_THRESHOLD,
)
from data_fetcher import (
    build_team_bundle,
    get_match_detail,
    get_match_result,
    get_h2h,
    get_recent_results,
    get_upcoming_matches,
)
from feature_engineering import build_feature_frame, build_map_feature_frame
from model import predict_matches, predict_series, train_map_model, train_model
from odds_provider import lookup_market_snapshot
from telegram_notifier import send_telegram_message, telegram_is_configured
from tracker import (
    PredictionTracker,
    evaluate_paper_bet,
    get_accuracy,
    log_prediction,
    mark_prediction_run_finished,
    mark_prediction_run_started,
    print_dashboard,
    prediction_run_completed,
    update_result,
)
from valve_rankings_provider import enrich_match_with_valve_rankings

try:
    from apscheduler.schedulers.asyncio import AsyncIOScheduler
except ImportError:
    AsyncIOScheduler = None

LOGGER = logging.getLogger(__name__)
PREDICTION_TZ = ZoneInfo(PREDICTION_TIMEZONE)
console = Console()
SCHEDULED_PREDICTION_RUN_KEY = "scheduled_prediction"
SCHEDULED_EVENING_PREDICTION_RUN_KEY = "scheduled_prediction_evening"
DAILY_ACCURACY_REPORT_RUN_KEY = "daily_accuracy_report"
WEEKLY_ACCURACY_REPORT_RUN_KEY = "weekly_accuracy_report"
MONTHLY_ACCURACY_REPORT_RUN_KEY = "monthly_accuracy_report"
SCHEDULER_MISFIRE_GRACE_SECONDS = 5 * 60


# ── Helpers ───────────────────────────────────────────────────────────────────


def _rolling_window(days: int) -> str:
    return (date.today() - timedelta(days=days)).isoformat()


def _today_local_date() -> date:
    return datetime.now(PREDICTION_TZ).date()


def _parse_target_date(raw_value: str | None) -> date | None:
    if not raw_value:
        return None
    try:
        return date.fromisoformat(str(raw_value).strip())
    except ValueError:
        return None


def _clock_time(hour: int, minute: int, offset_minutes: int = 0) -> tuple[int, int]:
    total_minutes = (int(hour) * 60) + int(minute) + int(offset_minutes)
    total_minutes %= 24 * 60
    return total_minutes // 60, total_minutes % 60


def _clock_time_reached(
    hour: int,
    minute: int,
    now: datetime | None = None,
) -> bool:
    current = now or datetime.now(PREDICTION_TZ)
    scheduled = current.replace(
        hour=int(hour),
        minute=int(minute),
        second=0,
        microsecond=0,
    )
    return current >= scheduled


def _scheduled_run_time_reached(now: datetime | None = None) -> bool:
    return _clock_time_reached(
        hour=int(PREDICTION_RUN_HOUR),
        minute=int(PREDICTION_RUN_MINUTE),
        now=now,
    )


def _evening_run_time_reached(now: datetime | None = None) -> bool:
    return _clock_time_reached(
        hour=int(PREDICTION_EVENING_HOUR),
        minute=int(PREDICTION_EVENING_MINUTE),
        now=now,
    )


def _evening_cycle_configured() -> bool:
    if not PREDICTION_EVENING_ENABLED:
        return False
    return (
        int(PREDICTION_EVENING_HOUR),
        int(PREDICTION_EVENING_MINUTE),
    ) != (
        int(PREDICTION_RUN_HOUR),
        int(PREDICTION_RUN_MINUTE),
    )


def _evening_schedule_line() -> str:
    if not _evening_cycle_configured():
        return "  Evening predictions: [dim]off[/]"
    return (
        "  Evening predictions at [bold]"
        f"{int(PREDICTION_EVENING_HOUR):02d}:{int(PREDICTION_EVENING_MINUTE):02d}[/] "
        f"{PREDICTION_TIMEZONE}"
    )


def _prediction_cycle_timeout_seconds() -> float:
    return max(float(MAX_PIPELINE_MINUTES or 1), 1.0) * 60.0


def _match_context_timeout_seconds() -> float:
    return max(float(MATCH_CONTEXT_TIMEOUT_SECONDS or 1), 1.0)


def _telegram_reports_enabled() -> bool:
    return bool(TELEGRAM_REPORTS_ENABLED and telegram_is_configured())


def _match_local_date(match: dict[str, Any]) -> str | None:
    date_value = str(match.get("match_date_local") or "").strip()
    if date_value:
        return date_value
    ts_value = str(match.get("match_start_ts_utc") or "").strip()
    if not ts_value:
        return None
    try:
        parsed = datetime.fromisoformat(ts_value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(PREDICTION_TZ).date().isoformat()


def _parse_match_start(match: dict[str, Any]) -> datetime | None:
    ts_value = str(match.get("match_start_ts_utc") or "").strip()
    if not ts_value:
        return None
    try:
        parsed = datetime.fromisoformat(ts_value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=ZoneInfo("UTC"))
    return parsed.astimezone(ZoneInfo("UTC"))


def _normalize_team_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _classify_event_tier(event_name: str | None) -> int:
    from config import EVENT_TIER_KEYWORDS

    lowered = (event_name or "").strip().lower()
    for tier, keywords in sorted(EVENT_TIER_KEYWORDS.items()):
        if any(kw in lowered for kw in keywords):
            return tier
    return 3


def _classify_match_event_tier(match: dict[str, Any]) -> int:
    """Classify event tier for filtering / bookkeeping.

    PandaScore tournament tiers are preferred when present, but name-based
    Tier-1 keywords (Majors, Esports World Cup, etc.) always win so a low
    API label cannot demote or drop a known premier event.
    """
    name_tier = _classify_event_tier(match.get("event_name"))
    if str(match.get("source") or "").lower() == "pandascore":
        tier = str(match.get("pandascore_tournament_tier") or "").strip().lower()
        if tier in {"s", "a"}:
            api_tier = 1
        elif tier == "b":
            api_tier = 2
        elif tier:
            api_tier = 3
        else:
            return name_tier
        if name_tier == 1:
            return 1
        return api_tier
    return name_tier


def _make_progress(*extra_columns: Any) -> Progress:
    """Return a Rich Progress instance with our standard column layout."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=32),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        *extra_columns,
        console=console,
        transient=False,
    )


def _tier_badge(tier: int) -> Text:
    colours = {1: "bold magenta", 2: "bold cyan", 3: "dim white"}
    return Text(f"T{tier}", style=colours.get(tier, "white"))


def _bet_badge(should_bet: bool) -> Text:
    return (
        Text("BET ✓", style="bold green") if should_bet else Text("skip", style="dim")
    )


# ── Engine ────────────────────────────────────────────────────────────────────


def _safe_odds_value(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 1.0 else None


def _format_telegram_summary(
    *,
    results: list[dict[str, Any]],
    target_date: date,
) -> str:
    bets = [
        row for row in results if row.get("paper_ok", row.get("should_bet"))
    ]
    header = (
        f"CS2 Daily Bets ({target_date.isoformat()}, {PREDICTION_TIMEZONE})\n"
        f"Eligible matches: {len(results)}"
    )
    if not bets:
        return f"{header}\nNo recommended bets today."

    lines = [header, f"Recommended bets: {len(bets)}", ""]
    for row in bets:
        pick = str(row.get("predicted_winner") or "?")
        team_a = str(row.get("team_a") or "?")
        team_b = str(row.get("team_b") or "?")
        display_prob = float(row.get("display_probability") or 0.0)
        edge = row.get("edge")
        edge_text = ""
        if edge is not None:
            edge_text = f" edge={float(edge):+.1%}"
        odds = _safe_odds_value(row.get("winner_decimal_odds"))
        odds_text = f" odds={odds:.2f}" if odds is not None else ""
        scoreline = str(row.get("predicted_scoreline") or "").strip()
        scoreline_text = f" score={scoreline}" if scoreline else ""
        lines.append(
            f"- {team_a} vs {team_b}: {pick} {display_prob:.0%}"
            f"{edge_text}{odds_text}{scoreline_text}"
        )
    return "\n".join(lines)


def _format_accuracy_rate(value: float, count: int) -> str:
    if int(count or 0) <= 0:
        return "n/a (n=0)"
    return f"{float(value):.1%} (n={int(count)})"


def _format_accuracy_report(
    *,
    label: str,
    rolling_days: int,
    stats: dict[str, Any],
    as_of: date,
) -> str:
    resolved = int(stats.get("resolved_predictions") or 0)
    lines = [
        f"CS2 Accuracy Report - {label}",
        f"As of: {as_of.isoformat()} ({PREDICTION_TIMEZONE})",
        f"Window: last {rolling_days} day{'s' if rolling_days != 1 else ''}",
        f"Resolved predictions: {resolved}",
        f"Accuracy: {_format_accuracy_rate(stats.get('accuracy') or 0.0, resolved)}",
        (
            "High-confidence accuracy: "
            f"{_format_accuracy_rate(stats.get('high_confidence_accuracy') or 0.0, int(stats.get('high_confidence_count') or 0))}"
        ),
        (
            "Scoreline accuracy: "
            f"{_format_accuracy_rate(stats.get('scoreline_accuracy') or 0.0, int(stats.get('scoreline_count') or 0))}"
        ),
    ]
    return "\n".join(lines)


def _clamp_probability(
    value: float, *, floor: float = 0.01, ceiling: float = 0.99
) -> float:
    return min(max(float(value), floor), ceiling)


def _probability_for_winner(
    team_a_probability: float | None,
    team_a: str | None,
    predicted_winner: str | None,
) -> float | None:
    if team_a_probability is None:
        return None
    if predicted_winner is None or predicted_winner == team_a:
        return float(team_a_probability)
    return 1.0 - float(team_a_probability)


def _stabilize_series_probability(
    match_probability: float,
    series_probability: float | None,
    map_predictions: list[dict[str, Any]] | None = None,
) -> float | None:
    if series_probability is None:
        return None

    raw_map_probs: list[float] = []
    for prediction in map_predictions or []:
        probability = prediction.get("probability")
        if probability is None:
            continue
        raw_map_probs.append(float(probability))

    map_weight = 0.35
    if len(raw_map_probs) <= 1:
        map_weight -= 0.15
    elif len(raw_map_probs) >= 5:
        map_weight += 0.05

    if raw_map_probs:
        spread = max(raw_map_probs) - min(raw_map_probs)
        if spread < 0.03:
            map_weight -= 0.10
        elif spread > 0.12:
            map_weight += 0.05

    if (match_probability - 0.5) * (series_probability - 0.5) < 0:
        map_weight -= 0.15

    map_weight = min(max(map_weight, 0.15), 0.45)
    blended = ((1.0 - map_weight) * float(match_probability)) + (
        map_weight * float(series_probability)
    )

    if (match_probability - 0.5) * (blended - 0.5) >= 0:
        if match_probability >= 0.5:
            blended = min(blended, float(match_probability) + 0.18)
        else:
            blended = max(blended, float(match_probability) - 0.18)

    return round(_clamp_probability(blended), 4)


def _rank_value(value: Any) -> int | None:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _is_top_rank_match(
    rank_a: Any,
    rank_b: Any,
    *,
    max_rank: int,
    strict_missing: bool = True,
) -> bool:
    parsed_a = _rank_value(rank_a)
    parsed_b = _rank_value(rank_b)
    if strict_missing and (parsed_a is None or parsed_b is None):
        return False
    if parsed_a is not None and parsed_a > max_rank:
        return False
    if parsed_b is not None and parsed_b > max_rank:
        return False
    return True


def _filter_top_rank_matches(
    matches: list[dict[str, Any]], max_rank: int
) -> list[dict[str, Any]]:
    if max_rank <= 0:
        return matches
    return [
        match
        for match in matches
        if _is_top_rank_match(
            match.get("team1_rank"),
            match.get("team2_rank"),
            max_rank=max_rank,
            strict_missing=False,
        )
    ]


def _minimal_team_bundle(
    *,
    team_id: Any,
    team_name: Any,
    rank: Any = None,
    lineup: list[dict[str, Any]] | None = None,
    valve_roster: list[str] | None = None,
) -> dict[str, Any]:
    name = str(team_name or "").strip()
    rank = _rank_value(rank)
    roster_lineup = [
        {"id": None, "name": player}
        for player in valve_roster or []
        if str(player or "").strip()
    ]
    lineup_players = [
        {"id": player.get("id"), "name": player.get("name")}
        for player in lineup or []
        if isinstance(player, dict) and player.get("name")
    ] or roster_lineup
    return {
        "id": int(team_id or 0),
        "name": name,
        "world_rank": rank,
        "ranking_tier": 4 if rank is None else 1 if rank <= 5 else 2 if rank <= 10 else 3 if rank <= 20 else 4,
        "coach": None,
        "roster_stability_days": 0,
        "stats_3m": {},
        "stats_6m": {},
        "confirmed_lineup": len(lineup_players) >= 5,
        "lineup_detected": bool(lineup_players),
        "lineup_players": lineup_players,
        "standins": [],
        "standin_count": 0,
        "coach_standin_count": 0,
        "lineup_overlap_count": len(lineup_players),
        "players_3m": [],
        "players_6m": [],
        "recent_maps": [],
        "map_stats": {},
    }


def _empty_h2h() -> dict[str, Any]:
    return {
        "team1_wins": 0,
        "team2_wins": 0,
        "team1_win_pct": 0.0,
        "team2_win_pct": 0.0,
        "recent_matches": [],
    }


def _lineup_signal_penalty(team_bundle: dict[str, Any]) -> float:
    if not isinstance(team_bundle, dict):
        return 0.0
    penalty = 0.0
    standin_count = int(team_bundle.get("standin_count") or 0)
    coach_standin_count = int(team_bundle.get("coach_standin_count") or 0)
    lineup_detected = bool(team_bundle.get("lineup_detected"))
    confirmed_lineup = bool(team_bundle.get("confirmed_lineup"))
    lineup_overlap = int(team_bundle.get("lineup_overlap_count") or 0)
    lineup_players = team_bundle.get("lineup_players") or []

    penalty += standin_count * 0.045
    penalty += coach_standin_count * 0.02
    if lineup_detected and not confirmed_lineup:
        penalty += 0.015
    if lineup_detected and lineup_overlap < 4:
        penalty += 0.015
    if lineup_detected and isinstance(lineup_players, list) and len(lineup_players) < 5:
        penalty += (5 - len(lineup_players)) * 0.01
    return penalty


def _apply_lineup_adjustment(
    team_a_probability: float,
    team_a_bundle: dict[str, Any],
    team_b_bundle: dict[str, Any],
) -> float:
    penalty_a = _lineup_signal_penalty(team_a_bundle)
    penalty_b = _lineup_signal_penalty(team_b_bundle)
    adjusted = float(team_a_probability) + (penalty_b - penalty_a)

    team_a_confirmed = bool(team_a_bundle.get("confirmed_lineup"))
    team_b_confirmed = bool(team_b_bundle.get("confirmed_lineup"))
    if team_a_confirmed and not team_b_confirmed:
        adjusted += 0.01
    elif team_b_confirmed and not team_a_confirmed:
        adjusted -= 0.01

    return round(_clamp_probability(adjusted), 4)


def _refresh_prediction_payload(
    prediction_payload: dict[str, Any],
    *,
    adjusted_probability: float,
    market_implied_prob: float | None,
) -> dict[str, Any]:
    payload = dict(prediction_payload)
    team_a = payload.get("team_a")
    team_b = payload.get("team_b")
    predicted_winner = team_a if adjusted_probability >= 0.5 else team_b
    winner_probability = (
        adjusted_probability if adjusted_probability >= 0.5 else 1.0 - adjusted_probability
    )
    winner_implied_prob = None
    if market_implied_prob is not None:
        winner_implied_prob = (
            float(market_implied_prob)
            if adjusted_probability >= 0.5
            else 1.0 - float(market_implied_prob)
        )
    edge = (
        round(float(winner_probability - winner_implied_prob), 4)
        if winner_implied_prob is not None
        else None
    )
    is_big_underdog = (
        winner_implied_prob is not None and winner_implied_prob <= 0.45
    )
    should_bet = bool(
        winner_probability >= CONFIDENCE_THRESHOLD
        or (is_big_underdog and winner_probability >= UNDERDOG_CONFIDENCE_THRESHOLD)
        or (edge is not None and edge >= 0.07)
    )
    payload.update(
        {
            "probability": round(float(adjusted_probability), 4),
            "predicted_winner": predicted_winner,
            "should_bet": should_bet,
            "edge": edge,
        }
    )
    return payload


class PredictionEngine:
    def __init__(
        self,
        fetch_upcoming_matches_fn: Callable[
            ..., Awaitable[list[dict[str, Any]]]
        ] = get_upcoming_matches,
        build_team_bundle_fn: Callable[
            ..., Awaitable[dict[str, Any]]
        ] = build_team_bundle,
        get_match_detail_fn: Callable[
            ..., Awaitable[dict[str, Any]]
        ] = get_match_detail,
        get_h2h_fn: Callable[..., Awaitable[dict[str, Any]]] = get_h2h,
        get_recent_results_fn: Callable[
            ..., Awaitable[list[dict[str, Any]]]
        ] = get_recent_results,
        get_match_result_fn: Callable[..., Awaitable[dict[str, Any] | None]] = get_match_result,
        predict_matches_fn: Callable[..., list[Any]] = predict_matches,
        predict_series_fn: Callable[..., dict[str, Any]] = predict_series,
        train_model_fn: Callable[..., dict[str, Any]] = train_model,
        train_map_model_fn: Callable[..., dict[str, Any]] = train_map_model,
        log_prediction_fn: Callable[..., int] = log_prediction,
        update_result_fn: Callable[..., int] = update_result,
        print_dashboard_fn: Callable[[], None] = print_dashboard,
        prediction_run_completed_fn: Callable[..., bool] = prediction_run_completed,
        mark_prediction_run_started_fn: Callable[..., None] = mark_prediction_run_started,
        mark_prediction_run_finished_fn: Callable[..., None] = mark_prediction_run_finished,
    ) -> None:
        self.fetch_upcoming_matches_fn = fetch_upcoming_matches_fn
        self.build_team_bundle_fn = build_team_bundle_fn
        self.get_match_detail_fn = get_match_detail_fn
        self.get_h2h_fn = get_h2h_fn
        self.get_recent_results_fn = get_recent_results_fn
        self.get_match_result_fn = get_match_result_fn
        self.predict_matches_fn = predict_matches_fn
        self.predict_series_fn = predict_series_fn
        self.train_model_fn = train_model_fn
        self.train_map_model_fn = train_map_model_fn
        self.log_prediction_fn = log_prediction_fn
        self.update_result_fn = update_result_fn
        self.print_dashboard_fn = print_dashboard_fn
        self.prediction_run_completed_fn = prediction_run_completed_fn
        self.mark_prediction_run_started_fn = mark_prediction_run_started_fn
        self.mark_prediction_run_finished_fn = mark_prediction_run_finished_fn
        # Thread-safe counter for the live progress bar used in --predict mode
        self._progress_lock = threading.Lock()
        self._progress: Progress | None = None
        self._predict_task: TaskID | None = None

    # ── Prediction cycle ───────────────────────────────────────────────────────

    async def run_prediction_cycle(
        self,
        limit: int | None = None,
        use_cache: bool = True,
        show_progress: bool = False,
        target_date: date | None = None,
        prediction_run_type: str = "manual",
        skip_logged_matches: bool = False,
    ) -> list[dict[str, Any]]:
        target_day = target_date or _today_local_date()
        target_day_iso = target_day.isoformat()
        days_to_target = (target_day - _today_local_date()).days
        fetch_days = max(int(PREDICTION_DAYS_AHEAD or 1), days_to_target + 2, 1)
        model_ready = await self._ensure_model_ready(show_progress=show_progress)
        if not model_ready:
            console.print(
                "[bold red]✗[/] No trained model found. Run [bold]--retrain[/] first."
            )
            return []

        if show_progress:
            console.print()
            with _make_progress() as prog:
                task = prog.add_task(
                    "[cyan]Fetching upcoming matches from HLTV…", total=None
                )
                matches = await self.fetch_upcoming_matches_fn(
                    days=fetch_days,
                    min_star_rating=MIN_EVENT_STAR_RATING,
                    use_cache=use_cache,
                )
                # Filter by MAX_EVENT_TIER (default: all tiers)
                matches = [
                    m
                    for m in matches
                    if _classify_match_event_tier(m) <= MAX_EVENT_TIER
                ]
                date_task = prog.add_task(
                    f"[cyan]Filtering matches for {target_day_iso} ({PREDICTION_TIMEZONE})...",
                    total=len(matches) if matches else 1,
                )
                matches = await self._filter_matches_for_target_date(
                    matches=matches,
                    target_date=target_day,
                    use_cache=use_cache,
                    progress=prog,
                    task_id=date_task,
                )
                max_rank = int(MAX_TEAM_WORLD_RANK or 0)
                matches = _filter_top_rank_matches(matches, max_rank=max_rank)
                if max_rank > 0:
                    rank_task = prog.add_task(
                        f"[cyan]Validating top-{max_rank} ranks…",
                        total=len(matches) if matches else 1,
                    )
                    matches = await self._validate_top_rank_candidates(
                        matches=matches,
                        max_rank=max_rank,
                        use_cache=use_cache,
                        progress=prog,
                        task_id=rank_task,
                    )
                prog.update(
                    task,
                    description=(
                        f"[green]✓[/] Found [bold]{len(matches)}[/] eligible "
                        f"top-{max_rank} matches"
                        if max_rank > 0
                        else f"[green]✓[/] Found [bold]{len(matches)}[/] eligible matches"
                    ),
                    total=1,
                    completed=1,
                )
        else:
            matches = await self.fetch_upcoming_matches_fn(
                days=fetch_days,
                min_star_rating=MIN_EVENT_STAR_RATING,
                use_cache=use_cache,
            )
            matches = [
                m
                for m in matches
                if _classify_match_event_tier(m) <= MAX_EVENT_TIER
            ]
            matches = await self._filter_matches_for_target_date(
                matches=matches,
                target_date=target_day,
                use_cache=use_cache,
            )
            max_rank = int(MAX_TEAM_WORLD_RANK or 0)
            matches = _filter_top_rank_matches(matches, max_rank=max_rank)
            if max_rank > 0:
                matches = await self._validate_top_rank_candidates(
                    matches=matches,
                    max_rank=max_rank,
                    use_cache=use_cache,
                )

        if skip_logged_matches and matches:
            known = self._already_logged_match_ids(
                [str(match.get("match_id") or "") for match in matches]
            )
            if known:
                before = len(matches)
                matches = [
                    match
                    for match in matches
                    if str(match.get("match_id") or "") not in known
                ]
                LOGGER.info(
                    "Skipping %s already-logged match(es); %s new remain.",
                    before - len(matches),
                    len(matches),
                )
        if limit is not None:
            matches = matches[:limit]
        if not matches:
            console.print(
                f"[yellow]No eligible upcoming matches for {target_day_iso}.[/]"
            )
            return []

        successful: list[dict[str, Any]] = []

        if show_progress:
            with _make_progress(TextColumn("{task.fields[status]}")) as prog:
                self._progress = prog
                self._predict_task = prog.add_task(
                    "[cyan]Predicting matches…",
                    total=len(matches),
                    status="",
                )
                semaphore = asyncio.Semaphore(8)
                tasks = [
                    self._predict_and_log_match(
                        match=match,
                        semaphore=semaphore,
                        use_cache=use_cache,
                        prediction_day_local=target_day_iso,
                        prediction_run_type=prediction_run_type,
                        show_progress=True,
                    )
                    for match in matches
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                self._progress = None
                self._predict_task = None
        else:
            semaphore = asyncio.Semaphore(8)
            tasks = [
                self._predict_and_log_match(
                    match=match,
                    semaphore=semaphore,
                    use_cache=use_cache,
                    prediction_day_local=target_day_iso,
                    prediction_run_type=prediction_run_type,
                )
                for match in matches
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, BaseException):
                LOGGER.error(
                    "Prediction task failed: %s",
                    result,
                    exc_info=(type(result), result, result.__traceback__),
                )
                continue
            if result is not None:
                successful.append(result)

        return successful

    def _already_logged_match_ids(self, match_ids: list[str]) -> set[str]:
        ids = [mid for mid in match_ids if mid]
        if not ids:
            return set()
        return PredictionTracker(SQLITE_DB).existing_match_ids(ids)

    async def _filter_matches_for_target_date(
        self,
        *,
        matches: list[dict[str, Any]],
        target_date: date,
        use_cache: bool,
        progress: Progress | None = None,
        task_id: TaskID | None = None,
    ) -> list[dict[str, Any]]:
        if not matches:
            return matches

        target_day_iso = target_date.isoformat()
        semaphore = asyncio.Semaphore(8)

        async def resolve_one(candidate: dict[str, Any]) -> dict[str, Any] | None:
            async with semaphore:
                match = dict(candidate)
                resolved_day = _match_local_date(match)
                if resolved_day == target_day_iso:
                    if progress is not None and task_id is not None:
                        progress.advance(task_id)
                    return match
                if resolved_day and resolved_day != target_day_iso:
                    if progress is not None and task_id is not None:
                        progress.advance(task_id)
                    return None

                match_id = match.get("match_id")
                if match_id:
                    try:
                        detail = await self.get_match_detail_fn(
                            match_id=int(match_id),
                            candidate=match,
                            use_cache=use_cache,
                        )
                        match = {**match, **detail}
                        match["_detail_enriched"] = True
                    except Exception as exc:
                        LOGGER.debug(
                            "Target-date detail fetch failed for %s: %s",
                            match_id,
                            exc,
                        )

                resolved_day = _match_local_date(match)
                if progress is not None and task_id is not None:
                    progress.advance(task_id)
                if resolved_day != target_day_iso:
                    return None
                return match

        results = await asyncio.gather(
            *[resolve_one(match) for match in matches], return_exceptions=True
        )
        filtered: list[dict[str, Any]] = []
        for result in results:
            if isinstance(result, Exception):
                LOGGER.debug("Target-date filter task failed: %s", result)
                continue
            if result is not None:
                filtered.append(result)
        return filtered

    async def _validate_top_rank_candidates(
        self,
        matches: list[dict[str, Any]],
        *,
        max_rank: int,
        use_cache: bool,
        progress: Progress | None = None,
        task_id: TaskID | None = None,
    ) -> list[dict[str, Any]]:
        if max_rank <= 0 or not matches:
            return matches

        semaphore = asyncio.Semaphore(8)

        async def validate_one(candidate: dict[str, Any]) -> dict[str, Any] | None:
            async with semaphore:
                match = dict(candidate)
                is_pandascore = str(match.get("source") or "").lower() == "pandascore"
                if is_pandascore:
                    if match.get("team1_rank") is None or match.get("team2_rank") is None:
                        try:
                            match = await asyncio.to_thread(
                                enrich_match_with_valve_rankings,
                                match,
                                use_cache=use_cache,
                            )
                        except Exception as exc:
                            LOGGER.warning("Valve rankings enrichment failed: %s", exc)
                    rank1 = _rank_value(match.get("team1_rank"))
                    rank2 = _rank_value(match.get("team2_rank"))
                    match["team1_rank"] = rank1
                    match["team2_rank"] = rank2
                    if _is_top_rank_match(
                        rank1,
                        rank2,
                        max_rank=max_rank,
                        strict_missing=True,
                    ):
                        match["_detail_enriched"] = True
                        if progress is not None and task_id is not None:
                            progress.advance(task_id)
                        return match
                    if progress is not None and task_id is not None:
                        progress.advance(task_id)
                    return None

                if _is_top_rank_match(
                    match.get("team1_rank"),
                    match.get("team2_rank"),
                    max_rank=max_rank,
                    strict_missing=True,
                ):
                    match["_detail_enriched"] = True
                    if progress is not None and task_id is not None:
                        progress.advance(task_id)
                    return match

                match_id = match.get("match_id")
                if not match_id:
                    if progress is not None and task_id is not None:
                        progress.advance(task_id)
                    return None

                try:
                    detail = await self.get_match_detail_fn(
                        match_id=int(match_id),
                        candidate=match,
                        use_cache=use_cache,
                    )
                    match = {**match, **detail}
                except Exception as exc:
                    LOGGER.debug(
                        "Rank pre-validation detail fetch failed for %s: %s",
                        match_id,
                        exc,
                    )

                is_top_rank = _is_top_rank_match(
                    match.get("team1_rank"),
                    match.get("team2_rank"),
                    max_rank=max_rank,
                    strict_missing=True,
                )
                if progress is not None and task_id is not None:
                    progress.advance(task_id)
                if not is_top_rank:
                    return None
                match["_detail_enriched"] = True
                return match

        results = await asyncio.gather(
            *[validate_one(match) for match in matches], return_exceptions=True
        )
        filtered: list[dict[str, Any]] = []
        for result in results:
            if isinstance(result, Exception):
                LOGGER.debug("Rank pre-validation task failed: %s", result)
                continue
            if result is not None:
                filtered.append(result)
        return filtered

    # ── Nightly maintenance ────────────────────────────────────────────────────

    async def nightly_maintenance(
        self, show_progress: bool = False, *, skip_results_refresh: bool = False
    ) -> dict[str, Any]:
        if skip_results_refresh:
            updated_rows = 0
        else:
            updated_rows = await self.refresh_results(show_progress=show_progress)
        retrain_meta = await asyncio.to_thread(
            self._safe_retrain, TRAINING_LOOKBACK_DAYS, show_progress
        )
        return {"updated_rows": updated_rows, "retrain": retrain_meta}

    async def refresh_results(
        self, days: int = 2, max_results: int = 200, show_progress: bool = False
    ) -> int:
        recent: list[dict[str, Any]]
        if show_progress:
            with _make_progress() as prog:
                task = prog.add_task(
                    "[cyan]Fetching recent results from HLTV…", total=None
                )
                try:
                    recent = await self.get_recent_results_fn(
                        days=days, max_results=max_results, use_cache=False
                    )
                except Exception as exc:
                    LOGGER.warning(
                        "HLTV recent results refresh failed; falling back to pending match lookup: %s",
                        exc,
                    )
                    recent = await self._fetch_pending_match_results_fallback()
                prog.update(
                    task,
                    description=f"[green]✓[/] Fetched [bold]{len(recent)}[/] recent results",
                    total=1,
                    completed=1,
                )
        else:
            try:
                recent = await self.get_recent_results_fn(
                    days=days, max_results=max_results, use_cache=False
                )
            except Exception as exc:
                LOGGER.warning(
                    "HLTV recent results refresh failed; falling back to pending match lookup: %s",
                    exc,
                )
                recent = await self._fetch_pending_match_results_fallback()

        updated = 0
        for result in recent:
            s1 = result.get("score1")
            s2 = result.get("score2")
            if s1 is None or s2 is None:
                continue
            try:
                score1 = int(float(s1))
                score2 = int(float(s2))
            except (TypeError, ValueError):
                continue
            if score1 == score2:
                continue
            winner = result.get("team1") if score1 > score2 else result.get("team2")
            if not winner:
                continue
            actual_scoreline = self._scoreline_for_prediction_order(
                match_id=result["match_id"],
                result_team1=result.get("team1"),
                result_team2=result.get("team2"),
                score1=score1,
                score2=score2,
            )
            updated += self.update_result_fn(
                match_id=result["match_id"],
                winner=winner,
                actual_scoreline=actual_scoreline,
            )

        if show_progress:
            console.print(
                f"  [green]✓[/] Updated [bold]{updated}[/] prediction rows in database"
            )
        LOGGER.info("Results refresh updated %s prediction rows.", updated)
        return updated

    def _pending_match_ids_for_result_refresh(self, limit: int = 100) -> list[str]:
        with sqlite3.connect(SQLITE_DB) as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT match_id
                FROM predictions
                WHERE actual_winner IS NULL
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [str(row[0]) for row in rows if row and row[0] is not None]

    def _scoreline_for_prediction_order(
        self,
        *,
        match_id: Any,
        result_team1: Any,
        result_team2: Any,
        score1: int,
        score2: int,
    ) -> str:
        with sqlite3.connect(SQLITE_DB) as conn:
            row = conn.execute(
                """
                SELECT team_a, team_b
                FROM predictions
                WHERE match_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (str(match_id),),
            ).fetchone()
        if not row:
            return f"{score1}-{score2}"

        pred_team_a, pred_team_b = row
        result_a = _normalize_team_key(result_team1)
        result_b = _normalize_team_key(result_team2)
        pred_a = _normalize_team_key(pred_team_a)
        pred_b = _normalize_team_key(pred_team_b)
        if result_a == pred_a and result_b == pred_b:
            return f"{score1}-{score2}"
        if result_a == pred_b and result_b == pred_a:
            return f"{score2}-{score1}"
        return f"{score1}-{score2}"

    async def _fetch_pending_match_results_fallback(self) -> list[dict[str, Any]]:
        match_ids = self._pending_match_ids_for_result_refresh()
        if not match_ids:
            return []

        semaphore = asyncio.Semaphore(6)

        async def fetch_one(match_id: str) -> dict[str, Any] | None:
            async with semaphore:
                return await self.get_match_result_fn(match_id)

        results = await asyncio.gather(
            *[fetch_one(match_id) for match_id in match_ids],
            return_exceptions=True,
        )
        normalized: list[dict[str, Any]] = []
        for result in results:
            if isinstance(result, Exception):
                LOGGER.debug("Pending match fallback lookup failed: %s", result)
                continue
            if result is not None:
                normalized.append(result)
        return normalized

    # ── Scheduler ─────────────────────────────────────────────────────────────

    async def start_scheduler(self) -> None:
        if AsyncIOScheduler is None:
            raise RuntimeError(
                "APScheduler is not installed. Run: pip install apscheduler"
            )

        daily_report_hour, daily_report_minute = _clock_time(
            TELEGRAM_REPORT_HOUR,
            TELEGRAM_REPORT_MINUTE,
            0,
        )
        weekly_report_hour, weekly_report_minute = _clock_time(
            TELEGRAM_REPORT_HOUR,
            TELEGRAM_REPORT_MINUTE,
            5,
        )
        monthly_report_hour, monthly_report_minute = _clock_time(
            TELEGRAM_REPORT_HOUR,
            TELEGRAM_REPORT_MINUTE,
            10,
        )
        scheduler = AsyncIOScheduler(timezone=PREDICTION_TZ)
        scheduler.add_job(
            self._scheduled_predict_cycle,
            trigger="cron",
            hour=int(PREDICTION_RUN_HOUR),
            minute=int(PREDICTION_RUN_MINUTE),
            max_instances=1,
            coalesce=True,
            misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
        )
        if _evening_cycle_configured():
            scheduler.add_job(
                self._scheduled_evening_predict_cycle,
                trigger="cron",
                hour=int(PREDICTION_EVENING_HOUR),
                minute=int(PREDICTION_EVENING_MINUTE),
                max_instances=1,
                coalesce=True,
                misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
            )
        scheduler.add_job(
            self._scheduled_maintenance,
            trigger="cron",
            hour=2,
            minute=0,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
        )
        if CLOSE_ODDS_ENABLED or LATE_ODDS_ENABLED:
            interval = max(int(CLOSE_ODDS_INTERVAL_MINUTES or 15), 5)
            scheduler.add_job(
                self._scheduled_close_odds,
                trigger="interval",
                minutes=interval,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=interval * 60,
                next_run_time=datetime.now(PREDICTION_TZ),
            )
        if TELEGRAM_REPORTS_ENABLED:
            scheduler.add_job(
                self._scheduled_daily_accuracy_report,
                trigger="cron",
                hour=daily_report_hour,
                minute=daily_report_minute,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
            )
            scheduler.add_job(
                self._scheduled_weekly_accuracy_report,
                trigger="cron",
                day_of_week="mon",
                hour=weekly_report_hour,
                minute=weekly_report_minute,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
            )
            scheduler.add_job(
                self._scheduled_monthly_accuracy_report,
                trigger="cron",
                day=1,
                hour=monthly_report_hour,
                minute=monthly_report_minute,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
            )
        scheduler.start()

        acc = get_accuracy(30)
        telegram_line = (
            "  Telegram summary: [bold green]enabled[/]"
            if telegram_is_configured()
            else "  Telegram summary: [dim]disabled[/]"
        )
        accuracy_report_line = (
            "  Accuracy reports: [bold green]enabled[/]"
            if _telegram_reports_enabled()
            else (
                "  Accuracy reports: [dim]disabled[/]"
                if TELEGRAM_REPORTS_ENABLED
                else "  Accuracy reports: [dim]off[/]"
            )
        )
        console.print(
            Panel(
                f"[bold green]Scheduler running[/]\n"
                f"  Daily predictions at [bold]{int(PREDICTION_RUN_HOUR):02d}:{int(PREDICTION_RUN_MINUTE):02d}[/] {PREDICTION_TIMEZONE}\n"
                f"{_evening_schedule_line()}\n"
                f"  Nightly maintenance at [bold]02:00[/] {PREDICTION_TIMEZONE}\n"
                f"{telegram_line}\n"
                f"{accuracy_report_line}\n"
                f"  30-day accuracy: [bold]{acc['accuracy']:.1%}[/]  "
                f"brier: [bold]{acc['brier_score']:.4f}[/]\n\n"
                f"  Press [bold]Ctrl+C[/] to stop",
                title="[bold cyan]CS2 Prediction Engine[/]",
                border_style="cyan",
            )
        )
        await self._startup_prediction_catchup()
        await self._startup_accuracy_report_catchup()

        stop_event = asyncio.Event()
        try:
            await stop_event.wait()
        finally:
            scheduler.shutdown(wait=False)

    async def _scheduled_maintenance(self) -> None:
        console.rule("[yellow]Nightly maintenance[/]")
        try:
            await asyncio.wait_for(
                self.nightly_maintenance(show_progress=True),
                timeout=_prediction_cycle_timeout_seconds(),
            )
        except TimeoutError as exc:
            timeout_minutes = float(MAX_PIPELINE_MINUTES or 1)
            raise RuntimeError(
                f"Nightly maintenance timed out after {timeout_minutes:g} minutes"
            ) from exc

    async def _send_daily_telegram_summary(
        self, *, results: list[dict[str, Any]], target_date: date
    ) -> None:
        if not telegram_is_configured():
            LOGGER.info("Telegram summary skipped: bot is not configured.")
            return
        message = _format_telegram_summary(results=results, target_date=target_date)
        ok, details = await asyncio.to_thread(send_telegram_message, message)
        if ok:
            console.print(
                f"[green]Telegram summary sent[/] for {target_date.isoformat()}."
            )
            return
        console.print(
            f"[yellow]Telegram summary failed[/] for {target_date.isoformat()}: {details}"
        )

    async def _send_accuracy_report(
        self,
        *,
        run_key: str,
        label: str,
        rolling_days: int,
        target_date: date,
    ) -> None:
        if not _telegram_reports_enabled():
            LOGGER.info("Accuracy report skipped: Telegram reports are disabled.")
            return

        target_date_iso = target_date.isoformat()
        if self.prediction_run_completed_fn(run_key, target_date_iso):
            LOGGER.info(
                "Accuracy report already completed for %s on %s.",
                run_key,
                target_date_iso,
            )
            return

        self.mark_prediction_run_started_fn(run_key, target_date_iso)
        try:
            stats = get_accuracy(rolling_days)
            message = _format_accuracy_report(
                label=label,
                rolling_days=rolling_days,
                stats=stats,
                as_of=target_date,
            )
            ok, details = await asyncio.to_thread(send_telegram_message, message)
        except Exception as exc:
            self.mark_prediction_run_finished_fn(
                run_key,
                target_date_iso,
                status="failed",
                error_message=str(exc),
            )
            raise
        if ok:
            self.mark_prediction_run_finished_fn(
                run_key,
                target_date_iso,
                status="completed",
                result_count=int(stats.get("resolved_predictions") or 0),
            )
            console.print(
                f"[green]{label} accuracy report sent[/] for {target_date_iso}."
            )
            return
        self.mark_prediction_run_finished_fn(
            run_key,
            target_date_iso,
            status="failed",
            error_message=details,
            result_count=int(stats.get("resolved_predictions") or 0),
        )
        console.print(
            f"[yellow]{label} accuracy report failed[/] for {target_date_iso}: {details}"
        )

    async def _scheduled_predict_cycle(self) -> None:
        await self._run_scheduled_prediction_for_date(_today_local_date())

    async def _scheduled_evening_predict_cycle(self) -> None:
        await self._run_scheduled_prediction_for_date(
            _today_local_date(),
            run_key=SCHEDULED_EVENING_PREDICTION_RUN_KEY,
            prediction_run_type="scheduled_evening",
            skip_logged_matches=True,
        )

    async def _scheduled_daily_accuracy_report(self) -> None:
        await self._send_accuracy_report(
            run_key=DAILY_ACCURACY_REPORT_RUN_KEY,
            label="Daily",
            rolling_days=1,
            target_date=_today_local_date(),
        )

    async def _scheduled_weekly_accuracy_report(self) -> None:
        await self._send_accuracy_report(
            run_key=WEEKLY_ACCURACY_REPORT_RUN_KEY,
            label="Weekly",
            rolling_days=7,
            target_date=_today_local_date(),
        )

    async def _scheduled_monthly_accuracy_report(self) -> None:
        await self._send_accuracy_report(
            run_key=MONTHLY_ACCURACY_REPORT_RUN_KEY,
            label="Monthly",
            rolling_days=30,
            target_date=_today_local_date(),
        )

    async def _scheduled_close_odds(self) -> None:
        close_stats = {"attempted": 0, "updated": 0}
        late_stats = {"attempted": 0, "attached": 0, "paper": 0}
        if CLOSE_ODDS_ENABLED:
            close_stats = await asyncio.to_thread(self._snapshot_close_odds)
        if LATE_ODDS_ENABLED:
            late_stats = await asyncio.to_thread(self._snapshot_late_opening_odds)
        console.print(
            f"[dim]Close-odds snapshot attempted={close_stats.get('attempted')} "
            f"updated={close_stats.get('updated')}  "
            f"late-odds attempted={late_stats.get('attempted')} "
            f"attached={late_stats.get('attached')} "
            f"paper={late_stats.get('paper')}[/]"
        )

    def _snapshot_close_odds(self) -> dict[str, int]:
        tracker = PredictionTracker(SQLITE_DB)
        return tracker.snapshot_pending_closing_odds(lookup_market_snapshot)

    def _snapshot_late_opening_odds(self) -> dict[str, int]:
        tracker = PredictionTracker(SQLITE_DB)
        return tracker.snapshot_unpriced_opening_odds(lookup_market_snapshot)

    async def _startup_prediction_catchup(self) -> None:
        now = datetime.now(PREDICTION_TZ)
        target_day = now.date()
        target_day_iso = target_day.isoformat()
        if _scheduled_run_time_reached(now) and not self.prediction_run_completed_fn(
            SCHEDULED_PREDICTION_RUN_KEY,
            target_day_iso,
        ):
            console.rule(
                f"[cyan]Startup catch-up - {target_day_iso} {PREDICTION_TIMEZONE}[/]"
            )
            await self._run_scheduled_prediction_for_date(
                target_day,
                trigger_reason="startup_catchup",
            )
        elif not _scheduled_run_time_reached(now):
            LOGGER.info(
                "Startup catch-up skipped before scheduled time for %s.",
                target_day_iso,
            )
        else:
            LOGGER.info(
                "Startup catch-up skipped; scheduled prediction already completed for %s.",
                target_day_iso,
            )

        if not _evening_cycle_configured():
            return
        if not _evening_run_time_reached(now):
            LOGGER.info(
                "Evening catch-up skipped before scheduled time for %s.",
                target_day_iso,
            )
            return
        if self.prediction_run_completed_fn(
            SCHEDULED_EVENING_PREDICTION_RUN_KEY,
            target_day_iso,
        ):
            LOGGER.info(
                "Evening catch-up skipped; already completed for %s.",
                target_day_iso,
            )
            return
        console.rule(
            f"[cyan]Evening catch-up - {target_day_iso} {PREDICTION_TIMEZONE}[/]"
        )
        await self._run_scheduled_prediction_for_date(
            target_day,
            trigger_reason="startup_catchup",
            run_key=SCHEDULED_EVENING_PREDICTION_RUN_KEY,
            prediction_run_type="scheduled_evening",
            skip_logged_matches=True,
        )

    async def _startup_accuracy_report_catchup(self) -> None:
        if not _telegram_reports_enabled():
            return

        now = datetime.now(PREDICTION_TZ)
        target_day = now.date()

        daily_hour, daily_minute = _clock_time(
            TELEGRAM_REPORT_HOUR,
            TELEGRAM_REPORT_MINUTE,
            0,
        )
        if _clock_time_reached(daily_hour, daily_minute, now) and not self.prediction_run_completed_fn(
            DAILY_ACCURACY_REPORT_RUN_KEY,
            target_day.isoformat(),
        ):
            await self._send_accuracy_report(
                run_key=DAILY_ACCURACY_REPORT_RUN_KEY,
                label="Daily",
                rolling_days=1,
                target_date=target_day,
            )

        weekly_hour, weekly_minute = _clock_time(
            TELEGRAM_REPORT_HOUR,
            TELEGRAM_REPORT_MINUTE,
            5,
        )
        if (
            target_day.weekday() == 0
            and _clock_time_reached(weekly_hour, weekly_minute, now)
            and not self.prediction_run_completed_fn(
                WEEKLY_ACCURACY_REPORT_RUN_KEY,
                target_day.isoformat(),
            )
        ):
            await self._send_accuracy_report(
                run_key=WEEKLY_ACCURACY_REPORT_RUN_KEY,
                label="Weekly",
                rolling_days=7,
                target_date=target_day,
            )

        monthly_hour, monthly_minute = _clock_time(
            TELEGRAM_REPORT_HOUR,
            TELEGRAM_REPORT_MINUTE,
            10,
        )
        if (
            target_day.day == 1
            and _clock_time_reached(monthly_hour, monthly_minute, now)
            and not self.prediction_run_completed_fn(
                MONTHLY_ACCURACY_REPORT_RUN_KEY,
                target_day.isoformat(),
            )
        ):
            await self._send_accuracy_report(
                run_key=MONTHLY_ACCURACY_REPORT_RUN_KEY,
                label="Monthly",
                rolling_days=30,
                target_date=target_day,
            )

    async def _run_scheduled_prediction_for_date(
        self,
        target_day: date,
        *,
        trigger_reason: str = "cron",
        run_key: str = SCHEDULED_PREDICTION_RUN_KEY,
        prediction_run_type: str = "scheduled",
        skip_logged_matches: bool = False,
    ) -> None:
        target_day_iso = target_day.isoformat()
        if self.prediction_run_completed_fn(
            run_key,
            target_day_iso,
        ):
            LOGGER.info(
                "Scheduled prediction already completed for %s (%s); skipping (%s).",
                target_day_iso,
                run_key,
                trigger_reason,
            )
            return

        now = datetime.now(PREDICTION_TZ).strftime("%H:%M")
        console.rule(
            f"[cyan]Prediction cycle - {target_day_iso} {now} {PREDICTION_TIMEZONE}[/]"
        )
        self.mark_prediction_run_started_fn(
            run_key,
            target_day_iso,
        )
        try:
            results = await asyncio.wait_for(
                self.run_prediction_cycle(
                    use_cache=True,
                    show_progress=True,
                    target_date=target_day,
                    prediction_run_type=prediction_run_type,
                    skip_logged_matches=skip_logged_matches,
                ),
                timeout=_prediction_cycle_timeout_seconds(),
            )
        except TimeoutError as exc:
            timeout_minutes = float(MAX_PIPELINE_MINUTES or 1)
            error_message = (
                f"Scheduled prediction timed out after {timeout_minutes:g} minutes"
            )
            self.mark_prediction_run_finished_fn(
                run_key,
                target_day_iso,
                status="failed",
                error_message=error_message,
            )
            LOGGER.error("%s for %s.", error_message, target_day_iso)
            raise RuntimeError(error_message) from exc
        except Exception as exc:
            self.mark_prediction_run_finished_fn(
                run_key,
                target_day_iso,
                status="failed",
                error_message=str(exc),
            )
            raise

        self.mark_prediction_run_finished_fn(
            run_key,
            target_day_iso,
            status="completed",
            result_count=len(results),
        )
        if results:
            _print_results_table(results)
            self.print_dashboard_fn()
        if results or run_key == SCHEDULED_PREDICTION_RUN_KEY:
            await self._send_daily_telegram_summary(
                results=results, target_date=target_day
            )

    # ── Per-match prediction + logging ─────────────────────────────────────────

    async def _predict_and_log_match(
        self,
        match: dict[str, Any],
        semaphore: asyncio.Semaphore,
        use_cache: bool,
        prediction_day_local: str,
        prediction_run_type: str,
        show_progress: bool = False,
    ) -> dict[str, Any] | None:
        team1 = match.get("team1", "?")
        team2 = match.get("team2", "?")

        async with semaphore:
            if show_progress and self._progress and self._predict_task is not None:
                self._progress.update(
                    self._predict_task,
                    status=f"[dim]{team1} vs {team2}[/]",
                )

            try:
                context = await asyncio.wait_for(
                    self._build_match_context(match=match, use_cache=use_cache),
                    timeout=_match_context_timeout_seconds(),
                )
            except TimeoutError:
                LOGGER.warning(
                    "Skipping %s vs %s after match context timed out after %.0f seconds",
                    team1,
                    team2,
                    _match_context_timeout_seconds(),
                )
                if show_progress and self._progress and self._predict_task is not None:
                    self._progress.advance(self._predict_task)
                    self._progress.update(
                        self._predict_task,
                        status=f"[dim]skipped timeout: {team1} vs {team2}[/]",
                    )
                return None
            if context is None:
                if show_progress and self._progress and self._predict_task is not None:
                    self._progress.advance(self._predict_task)
                return None

            match_start = _parse_match_start(context) or _parse_match_start(match)
            feature_frame = build_feature_frame([context])
            market_snapshot = lookup_market_snapshot(
                context["team_a"]["name"],
                context["team_b"]["name"],
                start_time=match_start,
            )
            market_implied_prob = (
                float(market_snapshot["team_a_implied_prob"])
                if market_snapshot
                and market_snapshot.get("team_a_implied_prob") is not None
                else None
            )
            if market_implied_prob is not None:
                feature_frame = feature_frame.with_columns(
                    pl.lit(float(market_implied_prob)).alias("market_implied_prob")
                )
            prediction = self.predict_matches_fn(feature_frame)[0]
            prediction_payload = (
                asdict(prediction)
                if hasattr(prediction, "__dataclass_fields__")
                else dict(prediction)
            )
            feature_payload = feature_frame.to_dicts()[0]
            adjusted_probability = _apply_lineup_adjustment(
                prediction_payload["probability"],
                context["team_a"],
                context["team_b"],
            )
            prediction_payload = _refresh_prediction_payload(
                prediction_payload,
                adjusted_probability=adjusted_probability,
                market_implied_prob=market_implied_prob,
            )
            feature_payload.update(
                {
                    "team_a_confirmed_lineup": int(
                        bool(context["team_a"].get("confirmed_lineup"))
                    ),
                    "team_b_confirmed_lineup": int(
                        bool(context["team_b"].get("confirmed_lineup"))
                    ),
                    "team_a_standin_count": int(
                        context["team_a"].get("standin_count") or 0
                    ),
                    "team_b_standin_count": int(
                        context["team_b"].get("standin_count") or 0
                    ),
                    "team_a_lineup_overlap_count": int(
                        context["team_a"].get("lineup_overlap_count") or 0
                    ),
                    "team_b_lineup_overlap_count": int(
                        context["team_b"].get("lineup_overlap_count") or 0
                    ),
                }
            )

            best_of = int(context.get("best_of") or 3)
            veto_maps: list[str] = context.get("veto_maps") or []
            series_result: dict[str, Any] = {
                "map_predictions": [],
                "series_probability": None,
                "scoreline_distribution": {},
                "predicted_scoreline": None,
                "predicted_scoreline_probability": None,
            }
            if veto_maps:
                map_frame = build_map_feature_frame([context])
                if not map_frame.is_empty():
                    series_result = self.predict_series_fn(
                        map_feature_frame=map_frame,
                        best_of=best_of,
                        market_implied_prob=market_implied_prob,
                    )

            map_preds: list[dict[str, Any]] = series_result.get("map_predictions") or []
            raw_series_prob: float | None = series_result.get("series_probability")
            scoreline_distribution: dict[str, float] = (
                series_result.get("scoreline_distribution") or {}
            )
            predicted_scoreline: str | None = series_result.get("predicted_scoreline")
            predicted_scoreline_prob: float | None = series_result.get(
                "predicted_scoreline_probability"
            )
            series_prob = _stabilize_series_probability(
                prediction_payload["probability"],
                raw_series_prob,
                map_preds,
            )
            predicted_winner = prediction_payload["predicted_winner"]
            team_a_name = context["team_a"]["name"]
            match_display_prob = _probability_for_winner(
                prediction_payload["probability"],
                team_a_name,
                predicted_winner,
            )
            series_display_prob = _probability_for_winner(
                series_prob,
                team_a_name,
                predicted_winner,
            )
            display_prob = (
                series_display_prob
                if series_display_prob is not None
                else match_display_prob
            )

            odds_a = (
                market_snapshot.get("team_a_decimal_odds") if market_snapshot else None
            )
            odds_b = (
                market_snapshot.get("team_b_decimal_odds") if market_snapshot else None
            )
            if predicted_winner == team_a_name:
                winner_odds = odds_a
                market_imp = (
                    market_snapshot.get("team_a_implied_prob")
                    if market_snapshot
                    else None
                )
            elif predicted_winner == context["team_b"]["name"]:
                winner_odds = odds_b
                market_imp = (
                    market_snapshot.get("team_b_implied_prob")
                    if market_snapshot
                    else None
                )
            else:
                winner_odds = None
                market_imp = None
            conf_for_paper = float(
                display_prob
                if display_prob is not None
                else (match_display_prob or 0.0)
            )
            event_tier_for_paper = _classify_event_tier(context.get("event_name"))
            paper_ok, paper_reason = evaluate_paper_bet(
                confidence=conf_for_paper,
                event_tier=event_tier_for_paper,
                edge=(
                    float(prediction_payload["edge"])
                    if prediction_payload.get("edge") is not None
                    else None
                ),
                winner_decimal_odds=(
                    float(winner_odds) if winner_odds is not None else None
                ),
            )
            if not paper_ok:
                LOGGER.debug(
                    "Paper bet skipped match_id=%s reason=%s",
                    context.get("match_id"),
                    paper_reason,
                )
            self.log_prediction_fn(
                match_id=context["match_id"],
                team_a=context["team_a"]["name"],
                team_b=context["team_b"]["name"],
                pred_prob=prediction_payload["probability"],
                features=feature_payload,
                shap_values=prediction_payload["shap_values"],
                event_name=context.get("event_name"),
                series_prob=series_prob,
                map_predictions=map_preds,
                prediction_day_local=prediction_day_local,
                prediction_run_type=prediction_run_type,
                match_date_local=_match_local_date(context),
                predicted_scoreline=predicted_scoreline,
                predicted_scoreline_probability=predicted_scoreline_prob,
                scoreline_distribution=scoreline_distribution,
                team_a_decimal_odds=odds_a,
                team_b_decimal_odds=odds_b,
                winner_decimal_odds=winner_odds,
                market_implied_winner=market_imp,
                edge=prediction_payload.get("edge"),
                should_bet=paper_ok,
                paper_stake_units=PAPER_UNIT_STAKE if paper_ok else None,
                match_start_ts_utc=(
                    match_start.isoformat() if match_start is not None else None
                ),
            )

            if show_progress and self._progress and self._predict_task is not None:
                winner = predicted_winner or "?"
                self._progress.advance(self._predict_task)
                self._progress.update(
                    self._predict_task,
                    status=f"[dim]last: {team1} vs {team2} → [bold]{winner}[/] {display_prob:.0%}[/]",
                )

            summary = {
                "match_id": context["match_id"],
                "team_a": context["team_a"]["name"],
                "team_b": context["team_b"]["name"],
                "match_date_local": _match_local_date(context),
                "event_name": context.get("event_name"),
                "event_tier": _classify_event_tier(context.get("event_name")),
                "best_of": best_of,
                "predicted_winner": predicted_winner,
                "probability": prediction_payload["probability"],
                "series_probability": series_prob,
                "raw_series_probability": raw_series_prob,
                "match_display_probability": match_display_prob,
                "series_display_probability": series_display_prob,
                "display_probability": display_prob,
                "should_bet": prediction_payload["should_bet"],
                "paper_ok": paper_ok,
                "edge": prediction_payload.get("edge"),
                "map_predictions": map_preds,
                "scoreline_distribution": scoreline_distribution,
                "predicted_scoreline": predicted_scoreline,
                "predicted_scoreline_probability": predicted_scoreline_prob,
                "market_implied_prob_team_a": (
                    market_snapshot.get("team_a_implied_prob")
                    if market_snapshot
                    else None
                ),
                "market_implied_prob_team_b": (
                    market_snapshot.get("team_b_implied_prob")
                    if market_snapshot
                    else None
                ),
                "team_a_decimal_odds": (
                    market_snapshot.get("team_a_decimal_odds")
                    if market_snapshot
                    else None
                ),
                "team_b_decimal_odds": (
                    market_snapshot.get("team_b_decimal_odds")
                    if market_snapshot
                    else None
                ),
            }
            if predicted_winner == summary["team_a"]:
                summary["winner_decimal_odds"] = summary["team_a_decimal_odds"]
            elif predicted_winner == summary["team_b"]:
                summary["winner_decimal_odds"] = summary["team_b_decimal_odds"]
            else:
                summary["winner_decimal_odds"] = None
            LOGGER.info(
                "Predicted %s vs %s → %s  match=%.2f%%  series=%s  bet=%s",
                summary["team_a"],
                summary["team_b"],
                summary["predicted_winner"],
                (match_display_prob or prediction_payload["probability"]) * 100,
                (
                    f"{series_display_prob:.2%}"
                    if series_display_prob is not None
                    else "n/a"
                ),
                summary["should_bet"],
            )
            return summary

    # ── Context builder ────────────────────────────────────────────────────────

    async def _build_match_context(
        self, match: dict[str, Any], use_cache: bool
    ) -> dict[str, Any] | None:
        max_rank = int(MAX_TEAM_WORLD_RANK or 0)
        is_pandascore = str(match.get("source") or "").lower() == "pandascore"
        if max_rank > 0 and not _is_top_rank_match(
            match.get("team1_rank"),
            match.get("team2_rank"),
            max_rank=max_rank,
            strict_missing=not is_pandascore,
        ):
            LOGGER.info(
                "Skipping match outside top %s ranking filter before enrichment: %s vs %s (ranks: %s, %s)",
                max_rank,
                match.get("team1"),
                match.get("team2"),
                match.get("team1_rank"),
                match.get("team2_rank"),
            )
            return None

        match_id = match.get("match_id")
        if match_id and not match.get("_detail_enriched") and not is_pandascore:
            try:
                match = await self.get_match_detail_fn(
                    match_id=int(match_id),
                    candidate=match,
                    use_cache=use_cache,
                )
            except Exception as exc:
                LOGGER.warning(
                    "Match detail fetch failed for %s, using listing data: %s",
                    match_id,
                    exc,
                )
        if is_pandascore and (match.get("team1_rank") is None or match.get("team2_rank") is None):
            try:
                match = await asyncio.to_thread(
                    enrich_match_with_valve_rankings,
                    match,
                    use_cache=use_cache,
                )
            except Exception as exc:
                LOGGER.warning("Valve rankings enrichment failed: %s", exc)
        if max_rank > 0 and not _is_top_rank_match(
            match.get("team1_rank"),
            match.get("team2_rank"),
            max_rank=max_rank,
            strict_missing=True,
        ):
            LOGGER.info(
                "Skipping match outside top %s ranking filter: %s vs %s (ranks: %s, %s)",
                max_rank,
                match.get("team1"),
                match.get("team2"),
                match.get("team1_rank"),
                match.get("team2_rank"),
            )
            return None

        team1_id = match.get("team1_id")
        team2_id = match.get("team2_id")
        team1_name = match.get("team1")
        team2_name = match.get("team2")
        if not team1_id or not team2_id or not team1_name or not team2_name:
            LOGGER.warning("Skipping match with incomplete team identifiers: %s", match)
            return None

        if is_pandascore:
            team_a = _minimal_team_bundle(
                team_id=team1_id,
                team_name=team1_name,
                rank=match.get("team1_rank"),
                lineup=match.get("team1_lineup"),
                valve_roster=match.get("team1_valve_roster"),
            )
            team_b = _minimal_team_bundle(
                team_id=team2_id,
                team_name=team2_name,
                rank=match.get("team2_rank"),
                lineup=match.get("team2_lineup"),
                valve_roster=match.get("team2_valve_roster"),
            )
            if max_rank > 0 and not _is_top_rank_match(
                team_a.get("world_rank"),
                team_b.get("world_rank"),
                max_rank=max_rank,
                strict_missing=True,
            ):
                LOGGER.info(
                    "Skipping PandaScore match outside top %s rating-rank filter: %s vs %s (ranks: %s, %s)",
                    max_rank,
                    team_a.get("name"),
                    team_b.get("name"),
                    team_a.get("world_rank"),
                    team_b.get("world_rank"),
                )
                return None
            return {
                "match_id": match.get("match_id"),
                "best_of": match.get("best_of"),
                "event_name": match.get("event_name"),
                "match_date_local": _match_local_date(match),
                "match_start_ts_utc": match.get("match_start_ts_utc"),
                "team_a": team_a,
                "team_b": team_b,
                "h2h": _empty_h2h(),
                "veto_maps": match.get("veto_maps") or [],
            }

        start_3m = _rolling_window(TEAM_STATS_WINDOW_SHORT_DAYS)
        start_6m = _rolling_window(TEAM_STATS_WINDOW_LONG_DAYS)
        end_date = (date.today() - timedelta(days=1)).isoformat()

        team_a, team_b, h2h = await asyncio.gather(
            self.build_team_bundle_fn(
                team_id=int(team1_id),
                team_name=team1_name,
                start_date_3m=start_3m,
                start_date_6m=start_6m,
                end_date=end_date,
                lineup_players=match.get("team1_lineup"),
                lineup_confirmed=bool(match.get("team1_lineup_confirmed")),
                use_cache=use_cache,
            ),
            self.build_team_bundle_fn(
                team_id=int(team2_id),
                team_name=team2_name,
                start_date_3m=start_3m,
                start_date_6m=start_6m,
                end_date=end_date,
                lineup_players=match.get("team2_lineup"),
                lineup_confirmed=bool(match.get("team2_lineup_confirmed")),
                use_cache=use_cache,
            ),
            self.get_h2h_fn(
                team1_name,
                team2_name,
                days=TEAM_STATS_WINDOW_LONG_DAYS,
                use_cache=use_cache,
            ),
        )
        if max_rank > 0 and not _is_top_rank_match(
            team_a.get("world_rank"),
            team_b.get("world_rank"),
            max_rank=max_rank,
            strict_missing=True,
        ):
            LOGGER.info(
                "Skipping match outside top %s ranking filter after enrichment: %s vs %s (ranks: %s, %s)",
                max_rank,
                team_a.get("name"),
                team_b.get("name"),
                team_a.get("world_rank"),
                team_b.get("world_rank"),
            )
            return None
        return {
            "match_id": match.get("match_id"),
            "best_of": match.get("best_of"),
            "event_name": match.get("event_name"),
            "match_date_local": _match_local_date(match),
            "match_start_ts_utc": match.get("match_start_ts_utc"),
            "team_a": team_a,
            "team_b": team_b,
            "h2h": h2h,
            "veto_maps": match.get("veto_maps") or [],
        }

    # ── Model readiness ────────────────────────────────────────────────────────

    async def _ensure_model_ready(self, show_progress: bool = False) -> bool:
        warmup = pl.DataFrame(
            [
                {
                    "match_id": "warmup",
                    "team_a": "A",
                    "team_b": "B",
                    **{col: 0.0 for col in FEATURE_COLUMNS},
                }
            ],
            strict=False,
        )
        try:
            self.predict_matches_fn(warmup)
            return True
        except FileNotFoundError:
            pass
        except ValueError:
            return True

        if show_progress:
            console.print("[yellow]⚠[/]  No model found — running initial training…")
        await asyncio.to_thread(self._safe_retrain, None, show_progress)

        try:
            self.predict_matches_fn(warmup)
            return True
        except (ValueError, FileNotFoundError):
            return False

    def _safe_retrain(
        self, lookback_days: int | None, show_progress: bool = False
    ) -> dict[str, Any]:
        if show_progress:
            with _make_progress() as prog:
                t1 = prog.add_task("[cyan]Training match model…", total=None)
                try:
                    match_meta = self.train_model_fn(lookback_days=lookback_days)
                    rows = match_meta.get("training_rows", "?")
                    acc = match_meta.get("evaluation", {}).get("accuracy", "?")
                    wf_acc = (
                        (match_meta.get("walk_forward_evaluation") or {})
                        .get("summary", {})
                        .get("accuracy")
                    )
                    prog.update(
                        t1,
                        description=f"[green]✓[/] Match model trained  "
                        f"rows=[bold]{rows}[/]  acc=[bold]{acc}[/]"
                        f"{f'  wf=[bold]{wf_acc}[/]' if wf_acc is not None else ''}",
                        total=1,
                        completed=1,
                    )
                except (FileNotFoundError, ValueError) as exc:
                    prog.update(
                        t1,
                        description=f"[yellow]⚠[/]  Match model skipped: {exc}",
                        total=1,
                        completed=1,
                    )
                    match_meta = {"status": "skipped", "reason": str(exc)}

                t2 = prog.add_task("[cyan]Training map model…", total=None)
                try:
                    map_meta = self.train_map_model_fn(lookback_days=lookback_days)
                    if map_meta.get("status") == "skipped":
                        prog.update(
                            t2,
                            description=f"[yellow]⚠[/]  Map model skipped: {map_meta.get('reason', 'unknown reason')}",
                            total=1,
                            completed=1,
                        )
                    else:
                        rows = map_meta.get("training_rows", "?")
                        acc = map_meta.get("evaluation", {}).get("accuracy", "?")
                        wf_acc = (
                            (map_meta.get("walk_forward_evaluation") or {})
                            .get("summary", {})
                            .get("accuracy")
                        )
                        prog.update(
                            t2,
                            description=f"[green]✓[/] Map model trained    "
                            f"rows=[bold]{rows}[/]  acc=[bold]{acc}[/]"
                            f"{f'  wf=[bold]{wf_acc}[/]' if wf_acc is not None else ''}",
                            total=1,
                            completed=1,
                        )
                except Exception as exc:
                    prog.update(
                        t2,
                        description=f"[yellow]⚠[/]  Map model skipped: {exc}",
                        total=1,
                        completed=1,
                    )
                    map_meta = {"status": "skipped", "reason": str(exc)}
        else:
            try:
                match_meta = self.train_model_fn(lookback_days=lookback_days)
            except (FileNotFoundError, ValueError) as exc:
                LOGGER.warning("Match model retrain skipped: %s", exc)
                match_meta = {"status": "skipped", "reason": str(exc)}
            try:
                map_meta = self.train_map_model_fn(lookback_days=lookback_days)
            except Exception as exc:
                LOGGER.warning("Map model retrain skipped: %s", exc)
                map_meta = {"status": "skipped", "reason": str(exc)}

        return {"match_model": match_meta, "map_model": map_meta}


# ── Results table ─────────────────────────────────────────────────────────────


def _print_results_table(results: list[dict[str, Any]]) -> None:
    table = Table(
        show_header=True,
        header_style="bold",
        border_style="dim",
        expand=False,
        padding=(0, 1),
    )
    table.add_column("Tier", justify="center", no_wrap=True)
    table.add_column("Match", min_width=30)
    table.add_column("Pick", min_width=14)
    table.add_column("Match%", justify="right")
    table.add_column("Series%", justify="right")
    table.add_column("Score", justify="center")
    table.add_column("Bet", justify="center")

    for r in results:
        tier = r["event_tier"]
        team_a = r["team_a"]
        team_b = r["team_b"]
        winner = r["predicted_winner"] or "?"
        prob = r.get("match_display_probability", r["probability"])
        series = r.get("series_display_probability", r["series_probability"])
        bet = r["should_bet"]
        bo = r["best_of"]

        match_str = f"{team_a} vs {team_b}  [dim](Bo{bo})[/]"
        prob_style = (
            "bold green" if prob >= 0.70 else ("green" if prob >= 0.60 else "white")
        )
        series_str = (
            f"[{prob_style}]{series:.0%}[/]" if series is not None else "[dim]—[/]"
        )

        table.add_row(
            _tier_badge(tier),
            match_str,
            f"[bold]{winner}[/]",
            f"[{prob_style}]{prob:.0%}[/]",
            series_str,
            str(r.get("predicted_scoreline") or "-"),
            _bet_badge(bet),
        )

        if r.get("map_predictions"):
            map_parts = "  ".join(
                f"{mp['map_name']}=[bold]{(_probability_for_winner(mp.get('probability'), team_a, winner) or 0.0):.0%}[/]"
                for mp in r["map_predictions"]
            )
            table.add_row("", f"  [dim]{map_parts}[/]", "", "", "", "", "")

    console.print()
    console.print(table)


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS2 betting prediction engine")
    parser.add_argument(
        "--predict", action="store_true", help="Run a single prediction cycle and exit."
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain both models (+ refresh results) and exit.",
    )
    parser.add_argument(
        "--retrain-only",
        action="store_true",
        help="Retrain both models without HLTV results refresh (weekly job).",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Print the accuracy dashboard and exit.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit matches processed in --predict mode.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force fresh HLTV scrape, ignore cached data.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Target local match date (YYYY-MM-DD). Defaults to today in prediction timezone.",
    )
    parser.add_argument(
        "--send-telegram-now",
        action="store_true",
        help="Send Telegram notification immediately (test ping or prediction summary).",
    )
    parser.add_argument(
        "--check-hltv-results",
        action="store_true",
        help="Fetch recent HLTV results once and exit. Useful for diagnosing Cloudflare blocks.",
    )
    return parser.parse_args()


async def async_main() -> None:
    args = parse_args()

    # Suppress noisy third-party warnings that clutter the rich output.
    import warnings

    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

    # Suppress noisy library loggers — rich handles our own output.
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("cs2_predictor").setLevel(logging.INFO)

    engine = PredictionEngine()
    use_cache = not getattr(args, "no_cache", False)
    target_date = _parse_target_date(args.date) if args.date else _today_local_date()
    if args.date and target_date is None:
        raise SystemExit(f"Invalid --date value: {args.date!r}. Use YYYY-MM-DD.")

    if args.dashboard:
        print_dashboard()
        return

    if args.check_hltv_results:
        console.rule("[bold cyan]HLTV Results Check[/]")
        try:
            recent = await get_recent_results(days=2, max_results=10, use_cache=False)
        except Exception as exc:
            console.print(f"[red]HLTV results check failed:[/] {exc}")
            raise SystemExit(1) from exc
        console.print(f"[green]Fetched {len(recent)} recent result(s).[/]")
        for result in recent[:5]:
            console.print(
                f"- {result.get('team1')} {result.get('score1')} - "
                f"{result.get('score2')} {result.get('team2')} "
                f"(match_id={result.get('match_id')})"
            )
        return

    if args.retrain or args.retrain_only:
        mode = "Retrain only" if args.retrain_only else "Retrain"
        console.rule(f"[bold cyan]CS2 Prediction Engine — {mode}[/]")
        result = await engine.nightly_maintenance(
            show_progress=True,
            skip_results_refresh=bool(args.retrain_only),
        )
        mm = result["retrain"].get("match_model", {})
        if mm.get("evaluation"):
            ev = mm["evaluation"]
            wf = (mm.get("walk_forward_evaluation") or {}).get("summary", {})
            walk_forward_summary = ""
            if wf:
                walk_forward_summary = (
                    f"  walk_fwd_acc=[bold]{wf.get('accuracy', '?')}[/]"
                    f"  walk_fwd_brier=[bold]{wf.get('brier_score', '?')}[/]"
                )
            console.print(
                f"\n[bold green]✓ Done.[/]  "
                f"Match model: acc=[bold]{ev.get('accuracy','?')}[/]  "
                f"roc_auc=[bold]{ev.get('roc_auc','?')}[/]  "
                f"brier=[bold]{ev.get('brier_score','?')}[/]"
                f"{walk_forward_summary}"
            )
        return

    if args.send_telegram_now and not args.predict:
        if not telegram_is_configured():
            console.print(
                "[yellow]Telegram not configured.[/] Set TELEGRAM_ENABLED=1, TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."
            )
            return
        ping_text = (
            f"CS2 bot test ping ({datetime.now(PREDICTION_TZ).isoformat(timespec='minutes')})"
        )
        ok, details = await asyncio.to_thread(send_telegram_message, ping_text)
        if ok:
            console.print("[green]Telegram test message sent.[/]")
        else:
            console.print(f"[yellow]Telegram test failed:[/] {details}")
        return

    if args.predict:
        console.rule("[bold cyan]CS2 Prediction Engine — Predict[/]")
        results = await engine.run_prediction_cycle(
            limit=args.limit,
            use_cache=use_cache,
            show_progress=True,
            target_date=target_date,
            prediction_run_type="manual",
        )
        if results:
            _print_results_table(results)
            console.print()
            print_dashboard()
        else:
            console.print("[yellow]No predictions produced.[/]")
        if args.send_telegram_now:
            await engine._send_daily_telegram_summary(
                results=results,
                target_date=target_date,
            )
        return

    # Continuous mode
    await engine.start_scheduler()


if __name__ == "__main__":
    asyncio.run(async_main())
