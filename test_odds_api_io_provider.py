import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from odds_api_io_provider import (
    _extract_market_snapshot,
    _request_event_odds,
    lookup_market_snapshot,
    reset_bookmaker_resolution_cache,
)


class OddsApiIoProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_bookmaker_resolution_cache()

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

    @patch("odds_api_io_provider._bookmaker_names", return_value=["Bet365", "Unibet"])
    @patch("odds_api_io_provider._request_json")
    def test_request_event_odds_retries_without_paid_plan_book(
        self,
        mock_request,
        _mock_names,
    ) -> None:
        mock_request.side_effect = [
            RuntimeError(
                'Odds-API.io returned HTTP 403: {"error":"Bet365 is only available on our paid plans. Upgrade at https://odds-api.io/dashboard"}'
            ),
            {"bookmakers": {"Unibet": []}},
        ]

        payload = _request_event_odds("evt_1")

        self.assertEqual(payload, {"bookmakers": {"Unibet": []}})
        self.assertEqual(mock_request.call_count, 2)
        self.assertEqual(mock_request.call_args_list[0].args[1]["bookmakers"], "Bet365,Unibet")
        self.assertEqual(mock_request.call_args_list[1].args[1]["bookmakers"], "Unibet")
        self.assertEqual(mock_request.call_args_list[0].args[0], "/odds")

    @patch("odds_api_io_provider._bookmaker_names", return_value=["Unibet"])
    @patch("odds_api_io_provider._request_json")
    def test_request_event_odds_reraises_when_no_free_book_remains(
        self,
        mock_request,
        _mock_names,
    ) -> None:
        mock_request.side_effect = RuntimeError(
            'Odds-API.io returned HTTP 403: {"error":"Unibet is only available on our paid plans."}'
        )

        with self.assertRaises(RuntimeError):
            _request_event_odds("evt_1")

        self.assertEqual(mock_request.call_count, 1)

    @patch("odds_api_io_provider._bookmaker_names", return_value=["Unibet"])
    @patch("odds_api_io_provider._request_json")
    def test_request_event_odds_reraises_unrelated_403(
        self,
        mock_request,
        _mock_names,
    ) -> None:
        mock_request.side_effect = RuntimeError(
            'Odds-API.io returned HTTP 403: {"error":"Pinnacle is only available on our paid plans."}'
        )

        with self.assertRaises(RuntimeError):
            _request_event_odds("evt_1")

        self.assertEqual(mock_request.call_count, 1)

    @patch("odds_api_io_provider._bookmaker_names", return_value=["Bet365", "Unibet"])
    @patch("odds_api_io_provider._request_json")
    def test_request_event_odds_retries_with_plan_allowed_books(
        self,
        mock_request,
        _mock_names,
    ) -> None:
        mock_request.side_effect = [
            RuntimeError(
                'Odds-API.io returned HTTP 403: {"error":"Access denied. You\'re allowed max 2 bookmakers. Allowed: Unibet, Unibet UK. To reset your selections"}'
            ),
            {"bookmakers": {"Unibet": []}},
        ]

        payload = _request_event_odds("evt_1")

        self.assertEqual(payload, {"bookmakers": {"Unibet": []}})
        self.assertEqual(mock_request.call_args_list[0].args[1]["bookmakers"], "Bet365,Unibet")
        self.assertEqual(mock_request.call_args_list[1].args[1]["bookmakers"], "Unibet")

    @patch("odds_api_io_provider._bookmaker_names", return_value=["Bet365", "Unibet"])
    @patch("odds_api_io_provider._request_json")
    def test_request_event_odds_caches_plan_allowed_books(
        self,
        mock_request,
        _mock_names,
    ) -> None:
        mock_request.side_effect = [
            RuntimeError(
                'Odds-API.io returned HTTP 403: {"error":"Access denied. You\'re allowed max 2 bookmakers. Allowed: Unibet, Unibet UK. To reset your selections"}'
            ),
            {"bookmakers": {"Unibet": []}},
            {"bookmakers": {"Unibet": ["ok"]}},
        ]

        first = _request_event_odds("evt_1")
        second = _request_event_odds("evt_2")

        self.assertEqual(first, {"bookmakers": {"Unibet": []}})
        self.assertEqual(second, {"bookmakers": {"Unibet": ["ok"]}})
        self.assertEqual(mock_request.call_count, 3)
        self.assertEqual(mock_request.call_args_list[2].args[1]["bookmakers"], "Unibet")

    @patch(
        "odds_api_io_provider._bookmaker_names",
        return_value=["Thunderpick", "GG.bet", "Betway", "1xbet"],
    )
    @patch("odds_api_io_provider._request_json")
    def test_request_event_odds_keeps_dotted_allowed_book_names(
        self,
        mock_request,
        _mock_names,
    ) -> None:
        mock_request.side_effect = [
            RuntimeError(
                'Odds-API.io returned HTTP 403: {"error":"Access denied. You\'re allowed max 2 bookmakers. Allowed: Thunderpick, GG.bet. To reset your selections"}'
            ),
            {"bookmakers": {"Thunderpick": [], "GG.bet": []}},
        ]

        payload = _request_event_odds("evt_1")

        self.assertEqual(payload, {"bookmakers": {"Thunderpick": [], "GG.bet": []}})
        self.assertEqual(
            mock_request.call_args_list[1].args[1]["bookmakers"],
            "Thunderpick,GG.bet",
        )


if __name__ == "__main__":
    unittest.main()
