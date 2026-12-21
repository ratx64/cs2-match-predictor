import asyncio
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import polars as pl

from main import (
    PredictionEngine,
    SCHEDULED_EVENING_PREDICTION_RUN_KEY,
    _classify_event_tier,
    _classify_match_event_tier,
    _scheduled_run_time_reached,
    _format_accuracy_report,
    _format_telegram_summary,
    _apply_lineup_adjustment,
    _filter_top_rank_matches,
    _is_top_rank_match,
    _parse_match_start,
    _probability_for_winner,
    _stabilize_series_probability,
)
from model import CS2BettingModel, series_scoreline_distribution
from tracker import PredictionTracker


class _DummyCalibratedModel:
    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([[1.0 - self.probability, self.probability] for _ in X])


class ProbabilityLogicTests(unittest.TestCase):
    def test_parse_match_start_returns_utc_datetime(self) -> None:
        parsed = _parse_match_start({"match_start_ts_utc": "2026-06-05T11:30:00Z"})

        self.assertEqual(parsed, datetime(2026, 6, 5, 11, 30, tzinfo=timezone.utc))

    def test_probability_for_winner_inverts_team_a_probability_for_team_b_pick(
        self,
    ) -> None:
        self.assertAlmostEqual(
            _probability_for_winner(0.2706, "FaZe", "Aurora"),
            0.7294,
            places=4,
        )

    def test_series_probability_is_stabilized_toward_match_model(self) -> None:
        stabilized = _stabilize_series_probability(
            0.2706,
            0.7639,
            [
                {"map_name": "dust2", "probability": 0.68},
                {"map_name": "mirage", "probability": 0.71},
                {"map_name": "inferno", "probability": 0.66},
            ],
        )

        self.assertIsNotNone(stabilized)
        self.assertLess(stabilized, 0.5)
        self.assertAlmostEqual(stabilized or 0.0, 0.3693, places=4)

    def test_match_model_bet_logic_respects_team_b_favorites(self) -> None:
        model = CS2BettingModel(feature_columns=["x"])
        model.base_model = object()
        model.calibrated_model = _DummyCalibratedModel(probability=0.27)
        model._compute_shap_values = lambda X: [{} for _ in range(len(X))]

        prediction = model.predict(
            pl.DataFrame(
                [{"x": 0.0, "team_a": "FaZe", "team_b": "Aurora"}], strict=False
            ),
            market_implied_probs=[0.40],
        )[0]

        self.assertEqual(prediction.predicted_winner, "Aurora")
        self.assertTrue(prediction.should_bet)
        self.assertAlmostEqual(prediction.edge or 0.0, 0.13, places=4)

    def test_lineup_adjustment_penalizes_team_with_multiple_standins(self) -> None:
        adjusted = _apply_lineup_adjustment(
            0.58,
            {
                "confirmed_lineup": False,
                "lineup_detected": True,
                "standin_count": 2,
                "coach_standin_count": 1,
                "lineup_overlap_count": 3,
                "lineup_players": [{}, {}, {}, {}],
            },
            {
                "confirmed_lineup": True,
                "lineup_detected": True,
                "standin_count": 0,
                "coach_standin_count": 0,
                "lineup_overlap_count": 5,
                "lineup_players": [{}, {}, {}, {}, {}],
            },
        )

        self.assertLess(adjusted, 0.5)

    def test_top_rank_filter_requires_both_teams_within_threshold(self) -> None:
        self.assertTrue(_is_top_rank_match(5, 42, max_rank=50))
        self.assertFalse(_is_top_rank_match(5, 51, max_rank=50))
        self.assertFalse(_is_top_rank_match(None, 12, max_rank=50, strict_missing=True))
        self.assertTrue(
            _is_top_rank_match(None, 12, max_rank=50, strict_missing=False)
        )

    def test_rank_prefilter_only_drops_known_non_top50_matches(self) -> None:
        matches = [
            {"team1": "A", "team2": "B", "team1_rank": 12, "team2_rank": 19},
            {"team1": "C", "team2": "D", "team1_rank": 8, "team2_rank": 74},
            {"team1": "E", "team2": "F", "team1_rank": None, "team2_rank": 18},
        ]

        filtered = _filter_top_rank_matches(matches, max_rank=50)

        self.assertEqual(len(filtered), 2)
        self.assertEqual(filtered[0]["team1"], "A")
        self.assertEqual(filtered[1]["team1"], "E")

    def test_pandascore_event_tier_uses_api_tier_before_name_keywords(self) -> None:
        self.assertEqual(
            _classify_match_event_tier(
                {
                    "source": "pandascore",
                    "event_name": "BC Game Masters - Europe Series #2",
                    "pandascore_tournament_tier": "d",
                }
            ),
            3,
        )
        self.assertEqual(
            _classify_match_event_tier(
                {
                    "source": "pandascore",
                    "event_name": "ESL Challenger",
                    "pandascore_tournament_tier": "b",
                }
            ),
            2,
        )

    def test_ewc_name_keywords_override_low_pandascore_tier(self) -> None:
        """Esports World Cup is Tier-1 even if PandaScore labels it lower."""
        self.assertEqual(
            _classify_match_event_tier(
                {
                    "source": "pandascore",
                    "event_name": "Esports World Cup - 2026 - Group B",
                    "pandascore_tournament_tier": "d",
                }
            ),
            1,
        )
        self.assertEqual(
            _classify_event_tier("Esports World Cup - 2026 - Group C"),
            1,
        )


class TrackerDeduplicationTests(unittest.TestCase):
    def test_relogging_pending_match_keeps_history_and_uses_first_daily_guess(self) -> None:
        db_path = Path(__file__).resolve().parent / f"tracker-{uuid4().hex}.db"
        try:
            tracker = PredictionTracker(db_path=str(db_path))
            tracker.log_prediction(
                match_id="2390802",
                team_a="The Last Resort",
                team_b="CTRL",
                pred_prob=0.39,
                features={},
                shap_values={},
                timestamp=datetime(2026, 3, 18, 4, 23, tzinfo=timezone.utc),
                event_name="UKIC Masters Spring 2026 Finals",
                series_prob=0.71,
                map_predictions=[],
                prediction_day_local="2026-03-18",
                predicted_scoreline="1-2",
            )
            tracker.log_prediction(
                match_id="2390802",
                team_a="The Last Resort",
                team_b="CTRL",
                pred_prob=0.79,
                features={},
                shap_values={},
                timestamp=datetime(2026, 3, 18, 5, 54, tzinfo=timezone.utc),
                event_name="UKIC Masters Spring 2026 Finals",
                series_prob=0.77,
                map_predictions=[],
                prediction_day_local="2026-03-18",
                predicted_scoreline="2-1",
            )
            tracker.update_result(
                match_id="2390802",
                winner="The Last Resort",
                actual_scoreline="2-1",
            )

            rows = tracker._latest_predictions(limit=10)
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]["pred_prob"]), 0.79, places=4)

            with tracker._connect() as conn:
                count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            self.assertEqual(count, 2)

            accuracy = tracker.get_accuracy(rolling_days=3650)
            self.assertEqual(accuracy["resolved_predictions"], 1)
            self.assertEqual(accuracy["accuracy"], 0.0)
            self.assertEqual(accuracy["scoreline_count"], 1)
            self.assertEqual(accuracy["scoreline_accuracy"], 0.0)
        finally:
            for candidate in (
                db_path,
                db_path.with_suffix(db_path.suffix + "-wal"),
                db_path.with_suffix(db_path.suffix + "-shm"),
            ):
                try:
                    candidate.unlink(missing_ok=True)
                except PermissionError:
                    pass

    def test_prediction_run_completion_persists_even_with_zero_predictions(self) -> None:
        db_path = Path(__file__).resolve().parent / f"tracker-{uuid4().hex}.db"
        try:
            tracker = PredictionTracker(db_path=str(db_path))
            tracker.mark_prediction_run_started(
                run_key="scheduled_prediction",
                target_date_local="2026-03-20",
                timestamp=datetime(2026, 3, 20, 8, 0, tzinfo=timezone.utc),
            )
            tracker.mark_prediction_run_finished(
                run_key="scheduled_prediction",
                target_date_local="2026-03-20",
                status="completed",
                result_count=0,
                timestamp=datetime(2026, 3, 20, 8, 1, tzinfo=timezone.utc),
            )

            self.assertTrue(
                tracker.prediction_run_completed(
                    run_key="scheduled_prediction",
                    target_date_local="2026-03-20",
                )
            )
        finally:
            for candidate in (
                db_path,
                db_path.with_suffix(db_path.suffix + "-wal"),
                db_path.with_suffix(db_path.suffix + "-shm"),
            ):
                try:
                    candidate.unlink(missing_ok=True)
                except PermissionError:
                    pass


class SeriesScorelineTests(unittest.TestCase):
    def test_scoreline_distribution_sums_to_one(self) -> None:
        distribution = series_scoreline_distribution([0.6, 0.6, 0.6], best_of=3)
        self.assertTrue(distribution)
        self.assertAlmostEqual(sum(distribution.values()), 1.0, places=3)

    def test_scoreline_distribution_prefers_20_when_map_edge_is_strong(self) -> None:
        distribution = series_scoreline_distribution([0.8, 0.8, 0.8], best_of=3)
        self.assertGreater(distribution.get("2-0", 0.0), distribution.get("2-1", 0.0))
        self.assertGreater(distribution.get("2-0", 0.0), distribution.get("1-2", 0.0))


class DailyDateFilterTests(unittest.IsolatedAsyncioTestCase):
    async def test_filter_matches_for_target_date_resolves_missing_dates_from_detail(
        self,
    ) -> None:
        async def fake_get_match_detail(
            match_id: int,
            candidate: dict | None = None,
            use_cache: bool = True,
        ) -> dict:
            if match_id == 2:
                return {
                    **(candidate or {}),
                    "match_id": 2,
                    "match_date_local": "2026-03-20",
                }
            return dict(candidate or {})

        engine = PredictionEngine(get_match_detail_fn=fake_get_match_detail)
        matches = [
            {"match_id": 1, "match_date_local": "2026-03-19"},
            {"match_id": 2, "team1": "A", "team2": "B"},
            {"match_id": 3, "match_date_local": "2026-03-21"},
        ]

        filtered = await engine._filter_matches_for_target_date(
            matches=matches,
            target_date=date(2026, 3, 20),
            use_cache=True,
        )

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["match_id"], 2)

    async def test_pandascore_rank_validation_requires_resolved_top50_ranks(
        self,
    ) -> None:
        engine = PredictionEngine()
        matches = [
            {
                "source": "pandascore",
                "match_id": 1,
                "team1": "Known Top",
                "team2": "Missing Rank",
                "team1_rank": 12,
            },
            {
                "source": "pandascore",
                "match_id": 2,
                "team1": "Known Top",
                "team2": "Outside Top",
                "team1_rank": 12,
                "team2_rank": 92,
            },
            {
                "source": "pandascore",
                "match_id": 3,
                "team1": "Known Top",
                "team2": "Also Top",
                "team1_rank": 12,
                "team2_rank": 40,
            },
        ]

        filtered = await engine._validate_top_rank_candidates(
            matches=matches,
            max_rank=50,
            use_cache=True,
        )

        self.assertEqual([match["match_id"] for match in filtered], [3])


class MatchPredictionTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_match_context_timeout_skips_match(self) -> None:
        async def slow_team_bundle(**_kwargs) -> dict:
            await asyncio.sleep(1)
            return {}

        async def slow_h2h(*_args, **_kwargs) -> dict:
            await asyncio.sleep(1)
            return {}

        engine = PredictionEngine(
            build_team_bundle_fn=slow_team_bundle,
            get_h2h_fn=slow_h2h,
        )

        with patch("main._match_context_timeout_seconds", return_value=0.01):
            result = await engine._predict_and_log_match(
                match={
                    "match_id": 123,
                    "team1": "Falcons",
                    "team2": "Monte",
                    "team1_id": 1,
                    "team2_id": 2,
                    "team1_rank": 10,
                    "team2_rank": 20,
                    "_detail_enriched": True,
                },
                semaphore=asyncio.Semaphore(1),
                use_cache=True,
                prediction_day_local="2026-03-20",
                prediction_run_type="scheduled",
            )

        self.assertIsNone(result)

    async def test_cancelled_match_task_is_skipped_from_results(self) -> None:
        async def fake_fetch(**_kwargs) -> list[dict]:
            return [{"match_id": 123, "team1": "Falcons", "team2": "Monte"}]

        engine = PredictionEngine(fetch_upcoming_matches_fn=fake_fetch)
        engine._ensure_model_ready = lambda **_kwargs: asyncio.sleep(0, result=True)  # type: ignore[method-assign]
        engine._filter_matches_for_target_date = lambda **kwargs: asyncio.sleep(  # type: ignore[method-assign]
            0, result=kwargs["matches"]
        )
        engine._validate_top_rank_candidates = lambda **kwargs: asyncio.sleep(  # type: ignore[method-assign]
            0, result=kwargs["matches"]
        )

        async def cancelled_predict(**_kwargs) -> None:
            raise asyncio.CancelledError()

        engine._predict_and_log_match = cancelled_predict  # type: ignore[method-assign]

        results = await engine.run_prediction_cycle(
            target_date=date(2026, 3, 20),
            show_progress=False,
        )

        self.assertEqual(results, [])


class ScheduledCatchupTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_catchup_runs_after_scheduled_time_when_missing(self) -> None:
        seen: list[tuple[str, str, str | None]] = []

        async def fake_run(target_day: date, *, trigger_reason: str = "cron") -> None:
            seen.append(("run", target_day.isoformat(), trigger_reason))

        engine = PredictionEngine(
            prediction_run_completed_fn=lambda *_args, **_kwargs: False,
        )
        engine._run_scheduled_prediction_for_date = fake_run  # type: ignore[method-assign]

        with patch("main.datetime") as mock_datetime:
            mock_now = datetime(2026, 3, 20, 9, 15, tzinfo=timezone.utc)
            mock_datetime.now.return_value = mock_now
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            await engine._startup_prediction_catchup()

        self.assertEqual(seen, [("run", "2026-03-20", "startup_catchup")])

    async def test_startup_catchup_skips_before_scheduled_time(self) -> None:
        seen: list[tuple[str, str, str | None]] = []

        async def fake_run(target_day: date, *, trigger_reason: str = "cron") -> None:
            seen.append(("run", target_day.isoformat(), trigger_reason))

        engine = PredictionEngine(
            prediction_run_completed_fn=lambda *_args, **_kwargs: False,
        )
        engine._run_scheduled_prediction_for_date = fake_run  # type: ignore[method-assign]

        with patch("main.datetime") as mock_datetime:
            mock_now = datetime(2026, 3, 20, 7, 59, tzinfo=timezone.utc)
            mock_datetime.now.return_value = mock_now
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            await engine._startup_prediction_catchup()

        self.assertEqual(seen, [])

    async def test_scheduled_run_marks_completion_with_zero_results(self) -> None:
        events: list[tuple[str, str, object]] = []

        async def fake_cycle(**kwargs) -> list[dict]:
            events.append(("cycle", kwargs["target_date"].isoformat(), kwargs["prediction_run_type"]))
            return []

        async def fake_send(results: list[dict], target_date: date) -> None:
            events.append(("telegram", target_date.isoformat(), len(results)))

        engine = PredictionEngine(
            prediction_run_completed_fn=lambda *_args, **_kwargs: False,
            mark_prediction_run_started_fn=lambda run_key, target_date_local: events.append(
                ("started", run_key, target_date_local)
            ),
            mark_prediction_run_finished_fn=lambda run_key, target_date_local, **kwargs: events.append(
                ("finished", target_date_local, kwargs["status"])
            ),
        )
        engine.run_prediction_cycle = fake_cycle  # type: ignore[method-assign]
        engine._send_daily_telegram_summary = fake_send  # type: ignore[method-assign]

        with patch("main.datetime") as mock_datetime:
            mock_now = datetime(2026, 3, 20, 9, 5, tzinfo=timezone.utc)
            mock_datetime.now.return_value = mock_now
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            await engine._run_scheduled_prediction_for_date(date(2026, 3, 20))

        self.assertIn(("started", "scheduled_prediction", "2026-03-20"), events)
        self.assertIn(("finished", "2026-03-20", "completed"), events)
        self.assertIn(("telegram", "2026-03-20", 0), events)

    async def test_evening_run_uses_separate_key_and_skips_logged(self) -> None:
        events: list[tuple[str, object, object]] = []

        async def fake_cycle(**kwargs) -> list[dict]:
            events.append(
                (
                    "cycle",
                    kwargs["prediction_run_type"],
                    kwargs["skip_logged_matches"],
                )
            )
            return [
                {
                    "match_id": "n1",
                    "event_tier": 2,
                    "team_a": "NaVi",
                    "team_b": "G2",
                    "predicted_winner": "NaVi",
                    "probability": 0.62,
                    "series_probability": None,
                    "should_bet": True,
                    "best_of": 3,
                }
            ]

        async def fake_send(results: list[dict], target_date: date) -> None:
            events.append(("telegram", target_date.isoformat(), len(results)))

        engine = PredictionEngine(
            prediction_run_completed_fn=lambda *_args, **_kwargs: False,
            mark_prediction_run_started_fn=lambda run_key, target_date_local: events.append(
                ("started", run_key, target_date_local)
            ),
            mark_prediction_run_finished_fn=lambda run_key, target_date_local, **kwargs: events.append(
                ("finished", run_key, kwargs["status"])
            ),
            print_dashboard_fn=lambda: None,
        )
        engine.run_prediction_cycle = fake_cycle  # type: ignore[method-assign]
        engine._send_daily_telegram_summary = fake_send  # type: ignore[method-assign]

        await engine._run_scheduled_prediction_for_date(
            date(2026, 3, 20),
            run_key=SCHEDULED_EVENING_PREDICTION_RUN_KEY,
            prediction_run_type="scheduled_evening",
            skip_logged_matches=True,
        )

        self.assertIn(
            ("started", SCHEDULED_EVENING_PREDICTION_RUN_KEY, "2026-03-20"),
            events,
        )
        self.assertIn(("cycle", "scheduled_evening", True), events)
        self.assertIn(("telegram", "2026-03-20", 1), events)

    async def test_evening_empty_results_skip_telegram(self) -> None:
        events: list[tuple[str, object, object]] = []

        async def fake_cycle(**_kwargs) -> list[dict]:
            return []

        async def fake_send(results: list[dict], target_date: date) -> None:
            events.append(("telegram", target_date.isoformat(), len(results)))

        engine = PredictionEngine(
            prediction_run_completed_fn=lambda *_args, **_kwargs: False,
            mark_prediction_run_started_fn=lambda *_args, **_kwargs: None,
            mark_prediction_run_finished_fn=lambda *_args, **_kwargs: None,
        )
        engine.run_prediction_cycle = fake_cycle  # type: ignore[method-assign]
        engine._send_daily_telegram_summary = fake_send  # type: ignore[method-assign]

        await engine._run_scheduled_prediction_for_date(
            date(2026, 3, 20),
            run_key=SCHEDULED_EVENING_PREDICTION_RUN_KEY,
            prediction_run_type="scheduled_evening",
            skip_logged_matches=True,
        )
        self.assertEqual(events, [])

    async def test_startup_evening_catchup_runs_after_evening_time(self) -> None:
        seen: list[tuple[str, str | None]] = []

        async def fake_run(target_day: date, **kwargs) -> None:
            seen.append((kwargs.get("run_key") or "scheduled_prediction", kwargs.get("trigger_reason")))

        engine = PredictionEngine(
            prediction_run_completed_fn=lambda run_key, *_args, **_kwargs: run_key
            == "scheduled_prediction",
        )
        engine._run_scheduled_prediction_for_date = fake_run  # type: ignore[method-assign]

        with patch("main.datetime") as mock_datetime:
            mock_now = datetime(2026, 3, 20, 18, 5, tzinfo=timezone.utc)
            mock_datetime.now.return_value = mock_now
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            await engine._startup_prediction_catchup()

        self.assertEqual(
            seen,
            [(SCHEDULED_EVENING_PREDICTION_RUN_KEY, "startup_catchup")],
        )

    async def test_startup_evening_catchup_skips_before_evening_time(self) -> None:
        seen: list[tuple[str, str | None]] = []

        async def fake_run(target_day: date, **kwargs) -> None:
            seen.append((kwargs.get("run_key") or "scheduled_prediction", kwargs.get("trigger_reason")))

        engine = PredictionEngine(
            prediction_run_completed_fn=lambda run_key, *_args, **_kwargs: run_key
            == "scheduled_prediction",
        )
        engine._run_scheduled_prediction_for_date = fake_run  # type: ignore[method-assign]

        with patch("main.datetime") as mock_datetime:
            mock_now = datetime(2026, 3, 20, 17, 59, tzinfo=timezone.utc)
            mock_datetime.now.return_value = mock_now
            mock_datetime.fromisoformat.side_effect = datetime.fromisoformat
            await engine._startup_prediction_catchup()

        self.assertEqual(seen, [])

    async def test_run_cycle_skips_already_logged_matches(self) -> None:
        predicted: list[str] = []

        async def fake_fetch(**_kwargs) -> list[dict]:
            return [
                {"match_id": "old", "team1": "FaZe", "team2": "Vitality"},
                {"match_id": "new", "team1": "NaVi", "team2": "G2"},
            ]

        engine = PredictionEngine(fetch_upcoming_matches_fn=fake_fetch)
        engine._ensure_model_ready = lambda **_kwargs: asyncio.sleep(0, result=True)  # type: ignore[method-assign]
        engine._filter_matches_for_target_date = lambda **kwargs: asyncio.sleep(  # type: ignore[method-assign]
            0, result=kwargs["matches"]
        )
        engine._already_logged_match_ids = lambda _ids: {"old"}  # type: ignore[method-assign]

        async def fake_predict(match: dict, **_kwargs) -> dict:
            predicted.append(str(match["match_id"]))
            return {"match_id": match["match_id"]}

        engine._predict_and_log_match = fake_predict  # type: ignore[method-assign]

        results = await engine.run_prediction_cycle(
            target_date=date(2026, 3, 20),
            show_progress=False,
            skip_logged_matches=True,
        )
        self.assertEqual(predicted, ["new"])
        self.assertEqual([row["match_id"] for row in results], ["new"])

    async def test_scheduled_run_timeout_marks_failed(self) -> None:
        events: list[tuple[str, str, object]] = []

        async def fake_cycle(**_kwargs) -> list[dict]:
            await asyncio.sleep(1)
            return []

        async def fake_send(results: list[dict], target_date: date) -> None:
            events.append(("telegram", target_date.isoformat(), len(results)))

        engine = PredictionEngine(
            prediction_run_completed_fn=lambda *_args, **_kwargs: False,
            mark_prediction_run_started_fn=lambda run_key, target_date_local: events.append(
                ("started", run_key, target_date_local)
            ),
            mark_prediction_run_finished_fn=lambda run_key, target_date_local, **kwargs: events.append(
                ("finished", target_date_local, kwargs["status"])
            ),
        )
        engine.run_prediction_cycle = fake_cycle  # type: ignore[method-assign]
        engine._send_daily_telegram_summary = fake_send  # type: ignore[method-assign]

        with patch("main._prediction_cycle_timeout_seconds", return_value=0.01):
            with self.assertRaises(RuntimeError):
                await engine._run_scheduled_prediction_for_date(date(2026, 3, 20))

        self.assertIn(("started", "scheduled_prediction", "2026-03-20"), events)
        self.assertIn(("finished", "2026-03-20", "failed"), events)
        self.assertNotIn(("telegram", "2026-03-20", 0), events)


class SchedulerTimingTests(unittest.TestCase):
    def test_scheduled_run_time_reached(self) -> None:
        self.assertTrue(
            _scheduled_run_time_reached(
                datetime(2026, 3, 20, 8, 0, tzinfo=timezone.utc)
            )
        )
        self.assertFalse(
            _scheduled_run_time_reached(
                datetime(2026, 3, 20, 7, 59, tzinfo=timezone.utc)
            )
        )


class TelegramSummaryTests(unittest.TestCase):
    def test_telegram_summary_includes_odds_and_edge_when_available(self) -> None:
        text = _format_telegram_summary(
            results=[
                {
                    "team_a": "Falcons",
                    "team_b": "NRG",
                    "predicted_winner": "Falcons",
                    "display_probability": 0.86,
                    "should_bet": True,
                    "edge": 0.11,
                    "winner_decimal_odds": 1.65,
                    "predicted_scoreline": "2-0",
                }
            ],
            target_date=date(2026, 3, 20),
        )
        self.assertIn("Falcons vs NRG", text)
        self.assertIn("edge=+11.0%", text)
        self.assertIn("odds=1.65", text)
        self.assertIn("score=2-0", text)

    def test_telegram_summary_handles_no_recommended_bets(self) -> None:
        text = _format_telegram_summary(
            results=[
                {
                    "team_a": "A",
                    "team_b": "B",
                    "predicted_winner": "A",
                    "display_probability": 0.55,
                    "should_bet": False,
                }
            ],
            target_date=date(2026, 3, 20),
        )
        self.assertIn("No recommended bets today.", text)

    def test_telegram_summary_uses_paper_ok_not_model_should_bet(self) -> None:
        text = _format_telegram_summary(
            results=[
                {
                    "team_a": "Inner Circle Academy",
                    "team_b": "TheChampionGG",
                    "predicted_winner": "TheChampionGG",
                    "display_probability": 0.55,
                    "should_bet": True,
                    "paper_ok": False,
                    "edge": 0.42,
                    "winner_decimal_odds": 7.4,
                },
                {
                    "team_a": "Falcons",
                    "team_b": "NRG",
                    "predicted_winner": "Falcons",
                    "display_probability": 0.62,
                    "should_bet": True,
                    "paper_ok": True,
                    "edge": 0.05,
                    "winner_decimal_odds": 1.72,
                },
            ],
            target_date=date(2026, 3, 20),
        )
        self.assertIn("Falcons vs NRG", text)
        self.assertNotIn("Inner Circle Academy", text)
        self.assertIn("Recommended bets: 1", text)


class AccuracyReportFormattingTests(unittest.TestCase):
    def test_accuracy_report_includes_live_accuracy_metrics(self) -> None:
        text = _format_accuracy_report(
            label="Weekly",
            rolling_days=7,
            stats={
                "resolved_predictions": 12,
                "accuracy": 0.6667,
                "high_confidence_accuracy": 0.75,
                "high_confidence_count": 4,
                "scoreline_accuracy": 0.25,
                "scoreline_count": 8,
            },
            as_of=date(2026, 3, 20),
        )
        self.assertIn("CS2 Accuracy Report - Weekly", text)
        self.assertIn("Resolved predictions: 12", text)
        self.assertIn("Accuracy: 66.7% (n=12)", text)
        self.assertIn("High-confidence accuracy: 75.0% (n=4)", text)
        self.assertIn("Scoreline accuracy: 25.0% (n=8)", text)


class TelegramIntegrationSmokeTests(unittest.IsolatedAsyncioTestCase):
    @patch("main.telegram_is_configured", return_value=True)
    @patch("main.send_telegram_message", return_value=(True, "ok"))
    async def test_send_daily_telegram_summary_uses_notifier(
        self,
        mock_send_message,
        _mock_is_configured,
    ) -> None:
        engine = PredictionEngine()
        await engine._send_daily_telegram_summary(
            results=[],
            target_date=date(2026, 3, 20),
        )

        mock_send_message.assert_called_once()

    @patch("main.telegram_is_configured", return_value=True)
    @patch("main.send_telegram_message", return_value=(True, "ok"))
    @patch(
        "main.get_accuracy",
        return_value={
            "resolved_predictions": 9,
            "accuracy": 0.6667,
            "high_confidence_accuracy": 0.8,
            "high_confidence_count": 5,
            "scoreline_accuracy": 0.2222,
            "scoreline_count": 9,
        },
    )
    async def test_send_accuracy_report_uses_tracker_metrics(
        self,
        _mock_get_accuracy,
        mock_send_message,
        _mock_is_configured,
    ) -> None:
        events: list[tuple[str, str, object]] = []
        engine = PredictionEngine(
            prediction_run_completed_fn=lambda *_args, **_kwargs: False,
            mark_prediction_run_started_fn=lambda run_key, target_date_local: events.append(
                ("started", run_key, target_date_local)
            ),
            mark_prediction_run_finished_fn=lambda run_key, target_date_local, **kwargs: events.append(
                ("finished", target_date_local, kwargs["status"])
            ),
        )
        await engine._send_accuracy_report(
            run_key="weekly_accuracy_report",
            label="Weekly",
            rolling_days=7,
            target_date=date(2026, 3, 20),
        )

        mock_send_message.assert_called_once()
        self.assertIn(("started", "weekly_accuracy_report", "2026-03-20"), events)
        self.assertIn(("finished", "2026-03-20", "completed"), events)


class SafeRetrainTests(unittest.TestCase):
    def test_safe_retrain_skips_match_model_when_training_rows_missing(self) -> None:
        engine = PredictionEngine(
            train_model_fn=lambda **_kwargs: (_ for _ in ()).throw(
                ValueError("The discovered datasets did not contain usable training rows.")
            ),
            train_map_model_fn=lambda **_kwargs: {"status": "skipped", "reason": "no maps"},
        )
        result = engine._safe_retrain(365, show_progress=False)
        self.assertEqual(result["match_model"]["status"], "skipped")
        self.assertIn("usable training rows", result["match_model"]["reason"])
        self.assertEqual(result["map_model"]["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
