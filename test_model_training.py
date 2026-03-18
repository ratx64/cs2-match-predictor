import unittest

import polars as pl

from config import FEATURE_COLUMNS
from feature_engineering import build_feature_frame, build_map_feature_frame
from model import CS2BettingModel, MapLevelModel


class MapModelTrainingTests(unittest.TestCase):
    def test_prepare_training_frame_preserves_requested_map_columns(self) -> None:
        row = {column: 0.0 for column in FEATURE_COLUMNS}
        row.update(
            {
                "match_id": "m1",
                "team_a": "Alpha",
                "team_b": "Bravo",
                "label": 1,
                "team1_dust2": 63.2,
                "team2_dust2": 48.5,
                "team1_dust2_played": 19,
                "team2_dust2_played": 22,
            }
        )
        frame = pl.DataFrame([row], strict=False)

        prepared = CS2BettingModel().prepare_training_frame(
            frame,
            preserve_columns=[
                "team1_dust2",
                "team2_dust2",
                "team1_dust2_played",
                "team2_dust2_played",
            ],
        )

        self.assertIn("team1_dust2", prepared.columns)
        self.assertIn("team2_dust2", prepared.columns)
        self.assertIn("team1_dust2_played", prepared.columns)
        self.assertIn("team2_dust2_played", prepared.columns)
        self.assertEqual(prepared["team1_dust2"][0], 63.2)
        self.assertEqual(prepared["team2_dust2"][0], 48.5)

    def test_expand_to_map_rows_uses_preserved_map_columns(self) -> None:
        row = {column: 0.0 for column in FEATURE_COLUMNS}
        row.update(
            {
                "match_id": "m1",
                "team_a": "Alpha",
                "team_b": "Bravo",
                "label": 1,
                "team1_dust2": 63.2,
                "team2_dust2": 48.5,
                "team1_dust2_played": 19,
                "team2_dust2_played": 22,
                "team1_mirage": 41.0,
                "team2_mirage": 55.0,
                "team1_mirage_played": 12,
                "team2_mirage_played": 18,
            }
        )
        frame = pl.DataFrame([row], strict=False)

        expanded = MapLevelModel()._expand_to_map_rows(frame)
        rows = {row["map_name"]: row for row in expanded.to_dicts()}

        self.assertEqual(rows["dust2"]["team_a_map_win_pct"], 63.2)
        self.assertEqual(rows["dust2"]["team_b_map_win_pct"], 48.5)
        self.assertEqual(rows["dust2"]["team_a_map_games_played"], 19.0)
        self.assertEqual(rows["dust2"]["team_b_map_games_played"], 22.0)
        self.assertEqual(rows["mirage"]["team_a_map_win_pct"], 41.0)
        self.assertEqual(rows["mirage"]["team_b_map_win_pct"], 55.0)

    def test_live_map_stats_are_scaled_to_training_units(self) -> None:
        context = {
            "match_id": 1,
            "best_of": 3,
            "veto_maps": ["dust2", "mirage"],
            "team_a": {
                "name": "Alpha",
                "stats_3m": {},
                "stats_6m": {},
                "players_3m": [],
                "players_6m": [],
                "recent_maps": [],
                "map_stats": {
                    "dust2": {"win_pct": 0.692},
                    "mirage": {"win_pct": 0.533},
                },
            },
            "team_b": {
                "name": "Bravo",
                "stats_3m": {},
                "stats_6m": {},
                "players_3m": [],
                "players_6m": [],
                "recent_maps": [],
                "map_stats": {
                    "dust2": {"win_pct": 0.478},
                    "mirage": {"win_pct": 0.620},
                },
            },
            "h2h": {},
        }

        match_frame = build_feature_frame([context]).to_dicts()[0]
        map_rows = {row["map_name"]: row for row in build_map_feature_frame([context]).to_dicts()}

        self.assertAlmostEqual(match_frame["map_win_pct_diff_veto"], 6.35, places=2)
        self.assertAlmostEqual(map_rows["dust2"]["team_a_map_win_pct"], 69.2, places=2)
        self.assertAlmostEqual(map_rows["dust2"]["team_b_map_win_pct"], 47.8, places=2)
        self.assertAlmostEqual(map_rows["mirage"]["team_a_map_win_pct"], 53.3, places=2)
        self.assertAlmostEqual(map_rows["mirage"]["team_b_map_win_pct"], 62.0, places=2)

    def test_walk_forward_evaluation_returns_chronological_summary(self) -> None:
        rows = []
        for index in range(420):
            signal = (index % 14) / 13.0
            rows.append(
                {
                    "match_id": f"m{index}",
                    "match_date": f"2025-01-{(index % 28) + 1:02d}",
                    "team_a": f"Alpha{index % 9}",
                    "team_b": f"Bravo{index % 11}",
                    "x": signal,
                    "label": 1 if signal >= 0.5 else 0,
                }
            )
        frame = pl.DataFrame(rows, strict=False).sort(["match_date", "match_id"])

        walk_forward = CS2BettingModel(feature_columns=["x"])._walk_forward_evaluation(
            frame,
            target_column="label",
        )

        self.assertIsNotNone(walk_forward)
        summary = (walk_forward or {}).get("summary", {})
        self.assertGreaterEqual(summary.get("folds", 0), 1)
        self.assertGreater(summary.get("accuracy", 0.0), 0.6)
        self.assertIn("brier_score", summary)


if __name__ == "__main__":
    unittest.main()
