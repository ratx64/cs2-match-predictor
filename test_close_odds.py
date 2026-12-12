import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from tracker import (
    PredictionTracker,
    closing_line_value,
    predicted_side_decimal_odds,
)


def _cleanup(db_path: Path) -> None:
    for candidate in (
        db_path,
        db_path.with_suffix(db_path.suffix + "-wal"),
        db_path.with_suffix(db_path.suffix + "-shm"),
    ):
        try:
            candidate.unlink(missing_ok=True)
        except PermissionError:
            pass


class CloseOddsHelperTests(unittest.TestCase):
    def test_predicted_side_uses_team_b_when_pred_prob_below_half(self) -> None:
        self.assertAlmostEqual(
            predicted_side_decimal_odds(0.30, 1.40, 2.80),
            2.80,
            places=4,
        )
        self.assertAlmostEqual(
            predicted_side_decimal_odds(0.50, 1.90, 2.00),
            1.90,
            places=4,
        )

    def test_clv_is_taken_over_close_minus_one(self) -> None:
        self.assertAlmostEqual(closing_line_value(2.00, 1.80), (2.00 / 1.80) - 1.0)
        self.assertIsNone(closing_line_value(1.80, None))
        self.assertIsNone(closing_line_value(1.0, 1.80))


class CloseOddsTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db_path = Path(__file__).resolve().parent / f"tracker-{uuid4().hex}.db"
        self.tracker = PredictionTracker(db_path=str(self.db_path))
        self.start = datetime(2026, 6, 5, 12, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        _cleanup(self.db_path)

    def _log(
        self,
        *,
        match_id: str = "m1",
        pred_prob: float = 0.62,
        should_bet: bool = True,
        winner_odds: float = 1.80,
        team_a_odds: float = 1.80,
        team_b_odds: float = 2.10,
        match_start: datetime | None = None,
        match_date_local: str | None = "2026-06-05",
        timestamp: datetime | None = None,
    ) -> int:
        return self.tracker.log_prediction(
            match_id=match_id,
            team_a="Alpha",
            team_b="Bravo",
            pred_prob=pred_prob,
            features={},
            shap_values={},
            timestamp=timestamp or datetime(2026, 6, 5, 6, 0, tzinfo=timezone.utc),
            event_name="ESL Challenger League",
            match_date_local=match_date_local,
            team_a_decimal_odds=team_a_odds,
            team_b_decimal_odds=team_b_odds,
            winner_decimal_odds=winner_odds,
            market_implied_winner=0.52,
            edge=0.10,
            should_bet=should_bet,
            paper_stake_units=1.0 if should_bet else None,
            match_start_ts_utc=match_start.isoformat() if match_start else None,
        )

    def _row(self, prediction_id: int):
        with self.tracker._connect() as conn:
            return conn.execute(
                "SELECT * FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()

    def test_record_closing_odds_stores_predicted_side_clv(self) -> None:
        pid = self._log(pred_prob=0.30, winner_odds=2.00, team_a_odds=1.70, team_b_odds=2.00)
        wrote = self.tracker.record_closing_odds(
            pid,
            team_a_decimal_odds=1.55,
            team_b_decimal_odds=2.40,
            captured_at=self.start - timedelta(minutes=15),
        )
        self.assertTrue(wrote)
        row = self._row(pid)
        self.assertAlmostEqual(float(row["closing_decimal_odds"]), 2.40, places=4)
        self.assertAlmostEqual(float(row["clv"]), (2.00 / 2.40) - 1.0, places=4)
        self.assertEqual(int(row["should_bet"]), 1)

    def test_record_closing_odds_does_not_change_should_bet_or_paper_pnl(self) -> None:
        pid = self._log(winner_odds=1.80)
        self.tracker.update_result("m1", "Alpha")
        before = self._row(pid)
        self.assertAlmostEqual(float(before["paper_pnl_units"]), 0.80, places=4)
        self.tracker.record_closing_odds(
            pid,
            team_a_decimal_odds=1.20,
            team_b_decimal_odds=4.50,
            captured_at=self.start,
        )
        after = self._row(pid)
        self.assertEqual(int(after["should_bet"]), int(before["should_bet"]))
        self.assertAlmostEqual(
            float(after["paper_pnl_units"]),
            float(before["paper_pnl_units"]),
            places=4,
        )
        self.assertAlmostEqual(float(after["winner_decimal_odds"]), 1.80, places=4)

    def test_overwrite_only_when_new_capture_is_closer_to_start(self) -> None:
        pid = self._log(match_start=self.start)
        calls: list[float] = []

        def lookup_factory(close_a: float):
            def _lookup(_a, _b, start_time=None):
                calls.append(close_a)
                return {
                    "team_a_decimal_odds": close_a,
                    "team_b_decimal_odds": 2.20,
                    "event_starts_at": self.start.isoformat(),
                }

            return _lookup

        first = self.tracker.snapshot_pending_closing_odds(
            lookup_factory(1.70),
            now=self.start - timedelta(minutes=90),
        )
        self.assertEqual(first["updated"], 1)
        mid = self.tracker.snapshot_pending_closing_odds(
            lookup_factory(1.65),
            now=self.start - timedelta(minutes=20),
        )
        self.assertEqual(mid["updated"], 1)
        skipped = self.tracker.snapshot_pending_closing_odds(
            lookup_factory(9.99),
            now=self.start - timedelta(minutes=40),
        )
        self.assertEqual(skipped["updated"], 0)
        row = self._row(pid)
        self.assertAlmostEqual(float(row["closing_decimal_odds"]), 1.65, places=4)
        self.assertEqual(calls, [1.70, 1.65])

    def test_skip_after_grace_and_before_window(self) -> None:
        self._log(match_id="late", match_start=self.start)
        calls: list[str] = []

        def lookup(_a, _b, start_time=None):
            calls.append("hit")
            return {
                "team_a_decimal_odds": 1.60,
                "team_b_decimal_odds": 2.30,
            }

        after = self.tracker.snapshot_pending_closing_odds(
            lookup,
            now=self.start + timedelta(minutes=10),
        )
        early = self.tracker.snapshot_pending_closing_odds(
            lookup,
            now=self.start - timedelta(hours=3),
        )
        self.assertEqual(after["attempted"], 0)
        self.assertEqual(early["attempted"], 0)
        self.assertEqual(calls, [])

    def test_bootstrap_recent_row_without_start_then_skip_old_leftovers(self) -> None:
        recent_id = self._log(
            match_id="today",
            match_start=None,
            match_date_local="2026-06-05",
        )
        old_id = self._log(
            match_id="old",
            match_start=None,
            match_date_local="2026-05-20",
        )
        seen: list[str] = []

        def lookup(team_a, team_b, start_time=None):
            seen.append(f"{team_a}-{team_b}")
            return {
                "team_a_decimal_odds": 1.66,
                "team_b_decimal_odds": 2.25,
                "event_starts_at": self.start.isoformat(),
            }

        stats = self.tracker.snapshot_pending_closing_odds(
            lookup,
            now=self.start - timedelta(minutes=25),
        )
        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(stats["updated"], 1)
        recent = self._row(recent_id)
        old = self._row(old_id)
        self.assertIsNotNone(recent["match_start_ts_utc"])
        self.assertAlmostEqual(float(recent["closing_decimal_odds"]), 1.66, places=4)
        self.assertIsNone(old["closing_decimal_odds"])
        self.assertIsNone(old["match_start_ts_utc"])

    def test_persist_start_outside_window_without_writing_close(self) -> None:
        pid = self._log(match_start=None, match_date_local="2026-06-05")
        far_start = self.start + timedelta(hours=6)

        def lookup(_a, _b, start_time=None):
            return {
                "team_a_decimal_odds": 1.55,
                "team_b_decimal_odds": 2.40,
                "event_starts_at": far_start.isoformat(),
            }

        stats = self.tracker.snapshot_pending_closing_odds(
            lookup,
            now=self.start,
        )
        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(stats["updated"], 0)
        row = self._row(pid)
        self.assertIsNotNone(row["match_start_ts_utc"])
        self.assertIsNone(row["closing_decimal_odds"])
        self.assertIsNone(row["clv"])

    def test_get_clv_summary_paper_only(self) -> None:
        paper_id = self._log(match_id="paper", should_bet=True, winner_odds=2.00)
        cover_id = self._log(
            match_id="cover",
            should_bet=False,
            winner_odds=1.50,
            team_a_odds=1.50,
            team_b_odds=2.60,
        )
        self.tracker.record_closing_odds(
            paper_id,
            team_a_decimal_odds=1.80,
            team_b_decimal_odds=2.10,
        )
        self.tracker.record_closing_odds(
            cover_id,
            team_a_decimal_odds=1.40,
            team_b_decimal_odds=2.80,
        )
        paper = self.tracker.get_clv_summary(should_bet_only=True)
        all_rows = self.tracker.get_clv_summary(should_bet_only=False)
        self.assertEqual(paper["n"], 1)
        self.assertEqual(all_rows["n"], 2)
        self.assertAlmostEqual(paper["mean_clv"], (2.00 / 1.80) - 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
