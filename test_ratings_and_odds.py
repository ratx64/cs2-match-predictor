import unittest
from unittest.mock import patch

import polars as pl

from feature_engineering import _team_rating_snapshot, build_feature_frame
from odds_provider import lookup_market_implied_probability, lookup_market_snapshot
from ratings import (
    augment_frame_with_map_ratings,
    augment_frame_with_team_ratings,
    blend_map_elo,
    build_team_map_rating_snapshot,
    build_team_rating_snapshot,
)


class TeamRatingsTests(unittest.TestCase):
    def test_augment_frame_with_team_ratings_tracks_pre_match_elo(self) -> None:
        frame = pl.DataFrame(
            [
                {
                    "match_id": "m1",
                    "match_date": "2026-03-01",
                    "team_a": "Alpha",
                    "team_b": "Bravo",
                    "label": 1,
                },
                {
                    "match_id": "m2",
                    "match_date": "2026-03-02",
                    "team_a": "Alpha",
                    "team_b": "Charlie",
                    "label": 0,
                },
                {
                    "match_id": "m3",
                    "match_date": "2026-03-03",
                    "team_a": "Bravo",
                    "team_b": "Charlie",
                    "label": 1,
                },
            ],
            strict=False,
        )

        augmented = augment_frame_with_team_ratings(frame).sort("match_date")
        rows = augmented.to_dicts()

        self.assertEqual(rows[0]["team_elo_diff"], 0.0)
        self.assertGreater(rows[1]["team_elo_diff"], 0.0)
        self.assertLess(rows[2]["team_elo_diff"], 0.0)

        snapshot = build_team_rating_snapshot(frame)
        self.assertNotEqual(snapshot["alpha"]["rating"], 1500.0)
        self.assertNotEqual(snapshot["bravo"]["rating"], 1500.0)
        self.assertLess(snapshot["charlie"]["rating"], 1500.0)

    def test_live_feature_frame_uses_snapshot_and_lineup_depth(self) -> None:
        _team_rating_snapshot.cache_clear()
        context = {
            "match_id": 1,
            "best_of": 3,
            "veto_maps": ["dust2", "mirage"],
            "team_a": {
                "name": "Alpha",
                "stats_3m": {"rating_2_0": 1.08, "adr": 81.0, "k_d": 1.1},
                "stats_6m": {"adr": 79.0},
                "players_3m": [
                    {"nickname": "a1", "rating_2_0": 1.20, "kpr": 0.80, "impact": 1.15},
                    {"nickname": "a2", "rating_2_0": 1.12, "kpr": 0.76, "impact": 1.10},
                    {"nickname": "a3", "rating_2_0": 1.05, "kpr": 0.72, "impact": 1.02},
                    {"nickname": "a4", "rating_2_0": 1.00, "kpr": 0.68, "impact": 0.99},
                    {"nickname": "a5", "rating_2_0": 0.96, "kpr": 0.66, "impact": 0.95},
                ],
                "recent_maps": [{"win": True}, {"win": True}, {"win": False}],
                "map_stats": {"dust2": {"win_pct": 0.62}, "mirage": {"win_pct": 0.58}},
                "world_rank": 8,
                "ranking_tier": 2,
                "roster_stability_days": 180,
            },
            "team_b": {
                "name": "Bravo",
                "stats_3m": {"rating_2_0": 1.01, "adr": 76.0, "k_d": 1.02},
                "stats_6m": {"adr": 75.0},
                "players_3m": [
                    {"nickname": "b1", "rating_2_0": 1.18, "kpr": 0.78, "impact": 1.12},
                    {"nickname": "b2", "rating_2_0": 1.04, "kpr": 0.71, "impact": 1.00},
                    {"nickname": "b3", "rating_2_0": 0.97, "kpr": 0.67, "impact": 0.94},
                    {"nickname": "b4", "rating_2_0": 0.94, "kpr": 0.65, "impact": 0.91},
                    {"nickname": "b5", "rating_2_0": 0.90, "kpr": 0.62, "impact": 0.88},
                ],
                "recent_maps": [{"win": False}, {"win": True}, {"win": False}],
                "map_stats": {"dust2": {"win_pct": 0.49}, "mirage": {"win_pct": 0.51}},
                "world_rank": 15,
                "ranking_tier": 3,
                "roster_stability_days": 40,
            },
            "h2h": {},
        }
        snapshot = {
            "alpha": {"rating": 1542.0, "form": 8.5, "matches": 40},
            "bravo": {"rating": 1498.0, "form": -3.0, "matches": 36},
        }

        with patch("feature_engineering.load_team_rating_snapshot", return_value=snapshot):
            _team_rating_snapshot.cache_clear()
            row = build_feature_frame([context]).to_dicts()[0]

        self.assertAlmostEqual(row["team_elo_diff"], 44.0, places=4)
        self.assertAlmostEqual(row["team_elo_form_diff"], 11.5, places=4)
        self.assertGreater(row["player_rating_depth_diff"], 0.0)
        self.assertGreater(row["lineup_balance_diff"], 0.0)

    def test_map_rating_augmentation_tracks_pre_match_map_strength(self) -> None:
        frame = pl.DataFrame(
            [
                {
                    "match_id": "m1",
                    "match_date": "2026-03-01",
                    "team_a": "Alpha",
                    "team_b": "Bravo",
                    "label": 1,
                    "team1_dust2": 70.0,
                    "team2_dust2": 45.0,
                    "team1_dust2_played": 20,
                    "team2_dust2_played": 12,
                },
                {
                    "match_id": "m2",
                    "match_date": "2026-03-02",
                    "team_a": "Alpha",
                    "team_b": "Charlie",
                    "label": 0,
                    "team1_dust2": 66.0,
                    "team2_dust2": 58.0,
                    "team1_dust2_played": 18,
                    "team2_dust2_played": 14,
                },
            ],
            strict=False,
        )

        augmented = augment_frame_with_map_ratings(frame).sort("match_date")
        rows = augmented.to_dicts()

        self.assertEqual(rows[0]["team1_dust2_elo_dynamic"], 0.0)
        self.assertGreater(rows[1]["team1_dust2_elo_dynamic"], 0.0)
        snapshot = build_team_map_rating_snapshot(frame)
        self.assertGreater(snapshot["alpha"]["dust2"]["rating"], 0.0)
        self.assertLess(snapshot["bravo"]["dust2"]["rating"], 0.0)

    def test_blend_map_elo_uses_live_and_dynamic_components(self) -> None:
        blended = blend_map_elo(
            62.0,
            dynamic_rating=85.0,
            dynamic_form=12.0,
            games_played=14,
        )

        self.assertGreater(blended, 85.0)
        self.assertLess(blended, 200.0)


class OddsSnapshotTests(unittest.TestCase):
    @patch(
        "odds_provider.load_odds_snapshot",
        return_value=[
            {
                "team_a": "FaZe",
                "team_b": "Aurora",
                "team_a_decimal_odds": 2.40,
                "team_b_decimal_odds": 1.60,
            }
        ],
    )
    def test_lookup_market_implied_probability_handles_reversed_team_order(
        self, _mock_snapshot
    ) -> None:
        implied = lookup_market_implied_probability("Aurora", "FaZe")
        self.assertIsNotNone(implied)
        self.assertGreater(implied or 0.0, 0.55)
        self.assertLess(implied or 1.0, 0.65)

    @patch(
        "odds_provider.load_odds_snapshot",
        return_value=[
            {
                "team_a": "FaZe",
                "team_b": "Aurora",
                "team_a_decimal_odds": 2.40,
                "team_b_decimal_odds": 1.60,
            }
        ],
    )
    def test_lookup_market_snapshot_returns_odds_and_implied_probs(
        self, _mock_snapshot
    ) -> None:
        snapshot = lookup_market_snapshot("Aurora", "FaZe")
        self.assertIsNotNone(snapshot)
        self.assertAlmostEqual(float(snapshot["team_a_decimal_odds"]), 1.60, places=2)
        self.assertAlmostEqual(float(snapshot["team_b_decimal_odds"]), 2.40, places=2)
        self.assertGreater(float(snapshot["team_a_implied_prob"]), 0.55)

    @patch("odds_provider.lookup_api_io_market_snapshot")
    @patch("odds_provider.load_odds_snapshot", return_value=[])
    def test_lookup_market_snapshot_falls_back_to_live_api(
        self, _mock_snapshot, mock_live
    ) -> None:
        mock_live.return_value = {
            "team_a_implied_prob": 0.62,
            "team_b_implied_prob": 0.38,
            "team_a_decimal_odds": 1.7,
            "team_b_decimal_odds": 2.2,
        }

        snapshot = lookup_market_snapshot(
            "Aurora",
            "FaZe",
            start_time="2026-03-20T12:00:00Z",
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["team_a_implied_prob"], 0.62)
        mock_live.assert_called_once()


if __name__ == "__main__":
    unittest.main()
