from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any

from config import ODDS_SNAPSHOT_PATH
from odds_api_io_provider import lookup_market_snapshot as lookup_api_io_market_snapshot
from ratings import normalize_team_name

LOGGER = logging.getLogger(__name__)


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalized_implied_probs(entry: dict[str, Any]) -> tuple[float | None, float | None]:
    explicit_a = _to_float(
        entry.get("team_a_implied_prob")
        or entry.get("home_implied_prob")
        or entry.get("team1_implied_prob")
    )
    explicit_b = _to_float(
        entry.get("team_b_implied_prob")
        or entry.get("away_implied_prob")
        or entry.get("team2_implied_prob")
    )
    if explicit_a is not None and explicit_b is not None:
        total = explicit_a + explicit_b
        if total > 1e-9:
            return explicit_a / total, explicit_b / total
    if explicit_a is not None:
        return explicit_a, (1.0 - explicit_a)
    if explicit_b is not None:
        return (1.0 - explicit_b), explicit_b

    odds_a = _to_float(
        entry.get("team_a_decimal_odds")
        or entry.get("home_decimal_odds")
        or entry.get("team1_decimal_odds")
    )
    odds_b = _to_float(
        entry.get("team_b_decimal_odds")
        or entry.get("away_decimal_odds")
        or entry.get("team2_decimal_odds")
    )
    if odds_a and odds_b and odds_a > 1.0 and odds_b > 1.0:
        inv_a = 1.0 / odds_a
        inv_b = 1.0 / odds_b
        total = inv_a + inv_b
        if total > 1e-9:
            return inv_a / total, inv_b / total

    return None, None


def _decimal_odds(entry: dict[str, Any]) -> tuple[float | None, float | None]:
    odds_a = _to_float(
        entry.get("team_a_decimal_odds")
        or entry.get("home_decimal_odds")
        or entry.get("team1_decimal_odds")
    )
    odds_b = _to_float(
        entry.get("team_b_decimal_odds")
        or entry.get("away_decimal_odds")
        or entry.get("team2_decimal_odds")
    )
    if odds_a is not None and odds_a <= 1.0:
        odds_a = None
    if odds_b is not None and odds_b <= 1.0:
        odds_b = None
    return odds_a, odds_b


@lru_cache(maxsize=1)
def load_odds_snapshot() -> list[dict[str, Any]]:
    if not ODDS_SNAPSHOT_PATH.exists():
        return []
    try:
        payload = json.loads(ODDS_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        matches = payload.get("matches") or payload.get("items") or []
        if isinstance(matches, list):
            return [item for item in matches if isinstance(item, dict)]
    return []


def lookup_market_snapshot(
    team_a: str | None,
    team_b: str | None,
    *,
    start_time: Any = None,
) -> dict[str, Any] | None:
    team_a_key = normalize_team_name(team_a)
    team_b_key = normalize_team_name(team_b)
    if not team_a_key or not team_b_key:
        return None

    for entry in load_odds_snapshot():
        entry_team_a = normalize_team_name(
            entry.get("team_a") or entry.get("home_team") or entry.get("team1")
        )
        entry_team_b = normalize_team_name(
            entry.get("team_b") or entry.get("away_team") or entry.get("team2")
        )
        implied_a, implied_b = _normalized_implied_probs(entry)
        odds_a, odds_b = _decimal_odds(entry)
        if entry_team_a == team_a_key and entry_team_b == team_b_key:
            if implied_a is None or implied_b is None:
                continue
            return {
                "team_a_implied_prob": implied_a,
                "team_b_implied_prob": implied_b,
                "team_a_decimal_odds": odds_a,
                "team_b_decimal_odds": odds_b,
            }
        if entry_team_a == team_b_key and entry_team_b == team_a_key:
            if implied_a is None or implied_b is None:
                continue
            return {
                "team_a_implied_prob": implied_b,
                "team_b_implied_prob": implied_a,
                "team_a_decimal_odds": odds_b,
                "team_b_decimal_odds": odds_a,
            }

    try:
        return lookup_api_io_market_snapshot(
            team_a=team_a,
            team_b=team_b,
            start_time=start_time,
        )
    except Exception as exc:
        LOGGER.warning("Live odds lookup failed for %s vs %s: %s", team_a, team_b, exc)
        return None


def lookup_market_implied_probability(
    team_a: str | None,
    team_b: str | None,
) -> float | None:
    snapshot = lookup_market_snapshot(team_a=team_a, team_b=team_b)
    if not snapshot:
        return None
    implied = snapshot.get("team_a_implied_prob")
    return float(implied) if implied is not None else None
