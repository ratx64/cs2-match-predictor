import unittest
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import polars as pl

from main import (
    _apply_lineup_adjustment,
    _probability_for_winner,
    _stabilize_series_probability,
)
from model import CS2BettingModel
from tracker import PredictionTracker


class _DummyCalibratedModel:
    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([[1.0 - self.probability, self.probability] for _ in X])


class ProbabilityLogicTests(unittest.TestCase):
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


class TrackerDeduplicationTests(unittest.TestCase):
    def test_relogging_pending_match_replaces_old_row(self) -> None:
        db_path = Path(__file__).resolve().parent / f"tracker-{uuid4().hex}.db"
        try:
            tracker = PredictionTracker(db_path=str(db_path))
            tracker.log_prediction(
                match_id="2390802",
                team_a="The Last Resort",
                team_b="CTRL",
                pred_prob=0.61,
                features={},
                shap_values={},
                timestamp=datetime(2026, 3, 18, 4, 23, tzinfo=timezone.utc),
                event_name="UKIC Masters Spring 2026 Finals",
                series_prob=0.71,
                map_predictions=[],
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
            )

            rows = tracker._latest_predictions(limit=10)
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]["pred_prob"]), 0.79, places=4)

            with tracker._connect() as conn:
                count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            self.assertEqual(count, 1)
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


if __name__ == "__main__":
    unittest.main()
