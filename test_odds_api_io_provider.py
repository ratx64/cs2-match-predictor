import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from odds_api_io_provider import (
    _extract_market_snapshot,
    lookup_market_snapshot,
)


class OddsApiIoProviderTests(unittest.TestCase):
    def test_extract_market_snapshot_normalizes_vig_and_keeps_best_odds(self) -> None:
        snapshot = _extract_market_snapshot(
            {"id": "evt_1", "home": "FaZe", "away": "Aurora"},
            {
                "bookmakers": {
                    "Book A": [
                        {
                            "name": "ML",
                            "odds": [{"home": "2.40", "away": "1.60"}],
                        }
                    ],
                    "Book B": [
                        {
                            "name": "ML",
                            "odds": [{"home": "2.50", "away": "1.55"}],
                        }
                    ],
                    "Book C": [
                        {
                            "name": "ML",
                            "outcomes": [
                                {"name": "FaZe", "price": 2.45},
                                {"name": "Aurora", "price": 1.58},
                            ],
                        }
                    ],
                }
            },
            team_a="Aurora",
            team_b="FaZe",
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["bookmaker_count"], 3)
        self.assertAlmostEqual(float(snapshot["team_a_decimal_odds"]), 1.6, places=2)
        self.assertAlmostEqual(float(snapshot["team_b_decimal_odds"]), 2.5, places=2)
        self.assertGreater(float(snapshot["team_a_implied_prob"]), 0.58)
        self.assertEqual(snapshot["odds_source"], "odds-api.io")

    def test_extract_market_snapshot_supports_outcome_list_shape(self) -> None:
        snapshot = _extract_market_snapshot(
            {"id": "evt_1"},
            {
                "bookmakers": [
                    {
                        "markets": [
                            {
                                "key": "moneyline",
                                "outcomes": [
                                    {"name": "FaZe", "price": 2.4},
                                    {"name": "Aurora", "price": 1.6},
                                ],
                            }
                        ],
                    }
                ]
            },
            team_a="Aurora",
            team_b="FaZe",
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["bookmaker_count"], 1)
        self.assertAlmostEqual(float(snapshot["team_a_decimal_odds"]), 1.6, places=2)
        self.assertAlmostEqual(float(snapshot["team_b_decimal_odds"]), 2.4, places=2)
        self.assertGreater(float(snapshot["team_a_implied_prob"]), 0.58)

    @patch("odds_api_io_provider.is_configured", return_value=True)
    @patch(
        "odds_api_io_provider._request_events",
        return_value=[
            {
                "id": "evt_1",
                "home": "FaZe",
                "away": "Aurora",
                "startsAt": "2026-03-20T12:00:00Z",
            }
        ],
    )
    @patch(
        "odds_api_io_provider._request_event_odds",
        return_value={
            "bookmakers": [
                {
                    "markets": [
                        {
                            "key": "moneyline",
                            "outcomes": [
                                {"name": "FaZe", "price": 2.4},
                                {"name": "Aurora", "price": 1.6},
                            ],
                        }
                    ]
                }
            ]
        },
    )
    def test_lookup_market_snapshot_fetches_matching_event(
        self,
        _mock_odds,
        _mock_events,
        _mock_configured,
    ) -> None:
        snapshot = lookup_market_snapshot(
            "Aurora",
            "FaZe",
            start_time=datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc),
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["odds_event_id"], "evt_1")
        self.assertAlmostEqual(float(snapshot["team_a_decimal_odds"]), 1.6, places=2)


if __name__ == "__main__":
    unittest.main()
