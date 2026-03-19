from __future__ import annotations

import argparse
import asyncio
import logging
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
    CONFIDENCE_THRESHOLD,
    FEATURE_COLUMNS,
    MAX_EVENT_TIER,
    MAX_TEAM_WORLD_RANK,
    MIN_EVENT_STAR_RATING,
    PREDICTION_DAYS_AHEAD,
    PREDICTION_INTERVAL_HOURS,
    TEAM_STATS_WINDOW_LONG_DAYS,
    TEAM_STATS_WINDOW_SHORT_DAYS,
    TRAINING_LOOKBACK_DAYS,
    UNDERDOG_CONFIDENCE_THRESHOLD,
)
from data_fetcher import (
    build_team_bundle,
    get_match_detail,
    get_h2h,
    get_recent_results,
    get_upcoming_matches,
)
from feature_engineering import build_feature_frame, build_map_feature_frame
from model import predict_matches, predict_series, train_map_model, train_model
from odds_provider import lookup_market_implied_probability
from tracker import (
    get_accuracy,
    log_prediction,
    print_dashboard,
    update_result,
)

try:
    from apscheduler.schedulers.asyncio import AsyncIOScheduler
except ImportError:
    AsyncIOScheduler = None

LOGGER = logging.getLogger(__name__)
HELSINKI_TZ = ZoneInfo("Europe/Helsinki")
console = Console()


# ── Helpers ───────────────────────────────────────────────────────────────────


def _rolling_window(days: int) -> str:
    return (date.today() - timedelta(days=days)).isoformat()


def _classify_event_tier(event_name: str | None) -> int:
    from config import EVENT_TIER_KEYWORDS

    lowered = (event_name or "").strip().lower()
    for tier, keywords in sorted(EVENT_TIER_KEYWORDS.items()):
        if any(kw in lowered for kw in keywords):
            return tier
    return 3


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
        predict_matches_fn: Callable[..., list[Any]] = predict_matches,
        predict_series_fn: Callable[..., dict[str, Any]] = predict_series,
        train_model_fn: Callable[..., dict[str, Any]] = train_model,
        train_map_model_fn: Callable[..., dict[str, Any]] = train_map_model,
        log_prediction_fn: Callable[..., int] = log_prediction,
        update_result_fn: Callable[..., int] = update_result,
        print_dashboard_fn: Callable[[], None] = print_dashboard,
    ) -> None:
        self.fetch_upcoming_matches_fn = fetch_upcoming_matches_fn
        self.build_team_bundle_fn = build_team_bundle_fn
        self.get_match_detail_fn = get_match_detail_fn
        self.get_h2h_fn = get_h2h_fn
        self.get_recent_results_fn = get_recent_results_fn
        self.predict_matches_fn = predict_matches_fn
        self.predict_series_fn = predict_series_fn
        self.train_model_fn = train_model_fn
        self.train_map_model_fn = train_map_model_fn
        self.log_prediction_fn = log_prediction_fn
        self.update_result_fn = update_result_fn
        self.print_dashboard_fn = print_dashboard_fn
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
    ) -> list[dict[str, Any]]:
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
                    days=PREDICTION_DAYS_AHEAD,
                    min_star_rating=MIN_EVENT_STAR_RATING,
                    use_cache=use_cache,
                )
                # Filter to Tier 1/2 events only
                matches = [
                    m
                    for m in matches
                    if not m.get("event_name")
                    or _classify_event_tier(m.get("event_name")) <= MAX_EVENT_TIER
                ]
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
                        f"[green]✓[/] Found [bold]{len(matches)}[/] eligible Tier 1/2 "
                        f"top-{max_rank} matches"
                        if max_rank > 0
                        else f"[green]✓[/] Found [bold]{len(matches)}[/] eligible Tier 1/2 matches"
                    ),
                    total=1,
                    completed=1,
                )
        else:
            matches = await self.fetch_upcoming_matches_fn(
                days=PREDICTION_DAYS_AHEAD,
                min_star_rating=MIN_EVENT_STAR_RATING,
                use_cache=use_cache,
            )
            matches = [
                m
                for m in matches
                if not m.get("event_name")
                or _classify_event_tier(m.get("event_name")) <= MAX_EVENT_TIER
            ]
            max_rank = int(MAX_TEAM_WORLD_RANK or 0)
            matches = _filter_top_rank_matches(matches, max_rank=max_rank)
            if max_rank > 0:
                matches = await self._validate_top_rank_candidates(
                    matches=matches,
                    max_rank=max_rank,
                    use_cache=use_cache,
                )

        if limit is not None:
            matches = matches[:limit]
        if not matches:
            console.print("[yellow]No eligible upcoming matches.[/]")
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
                    match=match, semaphore=semaphore, use_cache=use_cache
                )
                for match in matches
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                LOGGER.error(
                    "Prediction task failed: %s",
                    result,
                    exc_info=(type(result), result, result.__traceback__),
                )
                continue
            if result is not None:
                successful.append(result)

        return successful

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

    async def nightly_maintenance(self, show_progress: bool = False) -> dict[str, Any]:
        updated_rows = await self.refresh_results(show_progress=show_progress)
        retrain_meta = await asyncio.to_thread(
            self._safe_retrain, TRAINING_LOOKBACK_DAYS, show_progress
        )
        return {"updated_rows": updated_rows, "retrain": retrain_meta}

    async def refresh_results(
        self, days: int = 2, max_results: int = 200, show_progress: bool = False
    ) -> int:
        if show_progress:
            with _make_progress() as prog:
                task = prog.add_task(
                    "[cyan]Fetching recent results from HLTV…", total=None
                )
                recent = await self.get_recent_results_fn(
                    days=days, max_results=max_results, use_cache=False
                )
                prog.update(
                    task,
                    description=f"[green]✓[/] Fetched [bold]{len(recent)}[/] recent results",
                    total=1,
                    completed=1,
                )
        else:
            recent = await self.get_recent_results_fn(
                days=days, max_results=max_results, use_cache=False
            )

        updated = 0
        for result in recent:
            s1 = result.get("score1")
            s2 = result.get("score2")
            if s1 is None or s2 is None:
                continue
            winner = (
                result.get("team1") if float(s1) > float(s2) else result.get("team2")
            )
            if not winner:
                continue
            updated += self.update_result_fn(match_id=result["match_id"], winner=winner)

        if show_progress:
            console.print(
                f"  [green]✓[/] Updated [bold]{updated}[/] prediction rows in database"
            )
        LOGGER.info("Results refresh updated %s prediction rows.", updated)
        return updated

    # ── Scheduler ─────────────────────────────────────────────────────────────

    async def start_scheduler(self) -> None:
        if AsyncIOScheduler is None:
            raise RuntimeError(
                "APScheduler is not installed. Run: pip install apscheduler"
            )

        scheduler = AsyncIOScheduler(timezone=HELSINKI_TZ)
        interval_hours = max(1, int(PREDICTION_INTERVAL_HOURS or 6))
        scheduler.add_job(
            self._scheduled_predict_cycle,
            trigger="interval",
            hours=interval_hours,
            max_instances=1,
            coalesce=True,
            next_run_time=datetime.now(HELSINKI_TZ),
        )
        scheduler.add_job(
            self._scheduled_maintenance,
            trigger="cron",
            hour=2,
            minute=0,
            max_instances=1,
            coalesce=True,
        )
        scheduler.start()

        acc = get_accuracy(30)
        interval_label = (
            f"{interval_hours} hour" if interval_hours == 1 else f"{interval_hours} hours"
        )
        console.print(
            Panel(
                f"[bold green]Scheduler running[/]\n"
                f"  Predictions every [bold]{interval_label}[/]\n"
                f"  Nightly maintenance at [bold]02:00 Helsinki[/]\n"
                f"  30-day accuracy: [bold]{acc['accuracy']:.1%}[/]  "
                f"brier: [bold]{acc['brier_score']:.4f}[/]\n\n"
                f"  Press [bold]Ctrl+C[/] to stop",
                title="[bold cyan]CS2 Prediction Engine[/]",
                border_style="cyan",
            )
        )

        stop_event = asyncio.Event()
        try:
            await stop_event.wait()
        finally:
            scheduler.shutdown(wait=False)

    async def _scheduled_predict_cycle(self) -> None:
        now = datetime.now(HELSINKI_TZ).strftime("%H:%M")
        console.rule(f"[cyan]Prediction cycle — {now} Helsinki[/]")
        results = await self.run_prediction_cycle(use_cache=True, show_progress=True)
        if results:
            _print_results_table(results)
            self.print_dashboard_fn()

    async def _scheduled_maintenance(self) -> None:
        console.rule("[yellow]Nightly maintenance[/]")
        await self.nightly_maintenance(show_progress=True)

    # ── Per-match prediction + logging ─────────────────────────────────────────

    async def _predict_and_log_match(
        self,
        match: dict[str, Any],
        semaphore: asyncio.Semaphore,
        use_cache: bool,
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

            context = await self._build_match_context(match=match, use_cache=use_cache)
            if context is None:
                if show_progress and self._progress and self._predict_task is not None:
                    self._progress.advance(self._predict_task)
                return None

            feature_frame = build_feature_frame([context])
            market_implied_prob = lookup_market_implied_probability(
                context["team_a"]["name"],
                context["team_b"]["name"],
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
            }
            if veto_maps:
                map_frame = build_map_feature_frame([context])
                if not map_frame.is_empty():
                    series_result = self.predict_series_fn(
                        map_feature_frame=map_frame,
                        best_of=best_of,
                    )

            map_preds: list[dict[str, Any]] = series_result.get("map_predictions") or []
            raw_series_prob: float | None = series_result.get("series_probability")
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
                "edge": prediction_payload.get("edge"),
                "map_predictions": map_preds,
            }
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
        if max_rank > 0 and not _is_top_rank_match(
            match.get("team1_rank"),
            match.get("team2_rank"),
            max_rank=max_rank,
            strict_missing=False,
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
        if match_id and not match.get("_detail_enriched"):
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
                except FileNotFoundError as exc:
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
            except FileNotFoundError as exc:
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
            _bet_badge(bet),
        )

        if r.get("map_predictions"):
            map_parts = "  ".join(
                f"{mp['map_name']}=[bold]{(_probability_for_winner(mp.get('probability'), team_a, winner) or 0.0):.0%}[/]"
                for mp in r["map_predictions"]
            )
            table.add_row("", f"  [dim]{map_parts}[/]", "", "", "", "")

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

    if args.dashboard:
        print_dashboard()
        return

    if args.retrain:
        console.rule("[bold cyan]CS2 Prediction Engine — Retrain[/]")
        result = await engine.nightly_maintenance(show_progress=True)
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

    if args.predict:
        console.rule("[bold cyan]CS2 Prediction Engine — Predict[/]")
        results = await engine.run_prediction_cycle(
            limit=args.limit,
            use_cache=use_cache,
            show_progress=True,
        )
        if results:
            _print_results_table(results)
            console.print()
            print_dashboard()
        else:
            console.print("[yellow]No predictions produced.[/]")
        return

    # Continuous mode
    await engine.start_scheduler()


if __name__ == "__main__":
    asyncio.run(async_main())
