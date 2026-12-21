from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from config import (
    ODDS_API_IO_API_KEY,
    ODDS_API_IO_BASE_URL,
    ODDS_API_IO_BOOKMAKERS,
    ODDS_API_IO_ENABLED,
    ODDS_API_IO_EVENT_WINDOW_HOURS,
    ODDS_API_IO_SPORT,
)
from ratings import normalize_team_name

LOGGER = logging.getLogger(__name__)
HTTP_TIMEOUT_SECONDS = 20
# Event catalogs go stale within hours; never cache forever in the long-running
# predictor process (that was why paper odds stayed empty for weeks).
_EVENTS_CACHE_TTL_SECONDS = 300
_events_cache: dict[str, tuple[float, tuple[dict[str, Any], ...]]] = {}
# After a plan 403, remember the books this key may actually request.
_bookmaker_resolution_key: tuple[str, ...] | None = None
_bookmaker_resolution_value: list[str] | None = None


def is_configured() -> bool:
    return bool(ODDS_API_IO_ENABLED and ODDS_API_IO_API_KEY)


def _to_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 1.0 else None


def _parse_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _bookmaker_names() -> list[str]:
    return [
        item.strip()
        for item in str(ODDS_API_IO_BOOKMAKERS or "").split(",")
        if item.strip()
    ]


def reset_bookmaker_resolution_cache() -> None:
    global _bookmaker_resolution_key, _bookmaker_resolution_value
    _bookmaker_resolution_key = None
    _bookmaker_resolution_value = None


def _resolved_bookmaker_names() -> list[str]:
    names = _bookmaker_names()
    key = tuple(names)
    if (
        _bookmaker_resolution_key == key
        and _bookmaker_resolution_value is not None
    ):
        return list(_bookmaker_resolution_value)
    return names


def _store_bookmaker_resolution(names: list[str]) -> None:
    global _bookmaker_resolution_key, _bookmaker_resolution_value
    _bookmaker_resolution_key = tuple(_bookmaker_names())
    _bookmaker_resolution_value = list(names)


def _event_team_names(event: dict[str, Any]) -> tuple[str | None, str | None]:
    home = (
        event.get("home")
        or event.get("home_team")
        or event.get("homeTeam")
        or event.get("team1")
    )
    away = (
        event.get("away")
        or event.get("away_team")
        or event.get("awayTeam")
        or event.get("team2")
    )
    if isinstance(home, dict):
        home = home.get("name")
    if isinstance(away, dict):
        away = away.get("name")
    return str(home).strip() if home else None, str(away).strip() if away else None


def _event_time(event: dict[str, Any]) -> datetime | None:
    for key in ("startsAt", "starts_at", "commence_time", "startTime", "date"):
        parsed = _parse_datetime(event.get(key))
        if parsed is not None:
            return parsed
    return None


def _same_teams(event: dict[str, Any], team_a: str | None, team_b: str | None) -> bool:
    event_home, event_away = _event_team_names(event)
    event_keys = {normalize_team_name(event_home), normalize_team_name(event_away)}
    target_keys = {normalize_team_name(team_a), normalize_team_name(team_b)}
    return bool("" not in event_keys and "" not in target_keys and event_keys == target_keys)


def _within_window(event: dict[str, Any], start_time: datetime | None) -> bool:
    if start_time is None:
        return True
    event_start = _event_time(event)
    if event_start is None:
        return True
    window = timedelta(hours=max(int(ODDS_API_IO_EVENT_WINDOW_HOURS or 1), 1))
    return abs(event_start - start_time.astimezone(timezone.utc)) <= window


def _request_json(path: str, params: dict[str, Any]) -> Any:
    query = urlencode({**params, "apiKey": ODDS_API_IO_API_KEY}, doseq=True)
    url = f"{ODDS_API_IO_BASE_URL}{path}?{query}"
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "cs2-match-predictor/1.0",
        },
    )
    try:
        with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Odds-API.io returned HTTP {exc.code}: {body[:300]}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Odds-API.io request failed: {exc}") from exc


def _request_sport_events(sport: str) -> tuple[dict[str, Any], ...]:
    now = time.monotonic()
    cached = _events_cache.get(sport)
    if cached is not None and (now - cached[0]) < _EVENTS_CACHE_TTL_SECONDS:
        return cached[1]

    params: dict[str, Any] = {"sport": sport, "limit": 1000}
    payload = _request_json("/events", params)
    events = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        result: tuple[dict[str, Any], ...] = ()
    else:
        result = tuple(event for event in events if isinstance(event, dict))
    _events_cache[sport] = (now, result)
    LOGGER.debug(
        "Odds-API.io refreshed sport=%s events=%s (ttl=%ss)",
        sport,
        len(result),
        _EVENTS_CACHE_TTL_SECONDS,
    )
    return result


def _league_slug(event: dict[str, Any]) -> str:
    league = event.get("league") or {}
    if isinstance(league, dict):
        return str(league.get("slug") or league.get("name") or "").lower()
    return str(league).lower()


def _is_counter_strike_event(event: dict[str, Any]) -> bool:
    slug = _league_slug(event)
    return "counter-strike" in slug or "cs2" in slug or "csgo" in slug or "cs-go" in slug


def _request_events(
    team_a: str | None,
    team_b: str | None,
    *,
    start_time: datetime | None = None,
) -> list[dict[str, Any]]:
    matched = [
        event
        for event in _request_sport_events(ODDS_API_IO_SPORT)
        if _same_teams(event, team_a, team_b)
        and _within_window(event, start_time)
    ]
    # Prefer CS when the same org names appear in other esports titles.
    cs_only = [event for event in matched if _is_counter_strike_event(event)]
    return cs_only or matched


def _event_id(event: dict[str, Any]) -> str | None:
    value = event.get("id") or event.get("event_id") or event.get("eventId")
    return str(value).strip() if value is not None else None


_PAID_PLAN_BOOK_RE = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9 ._-]*?) is only available on our paid plans",
    re.IGNORECASE,
)
# Stop at ". To reset" / ". Upgrade", not at the first "." — book names like GG.bet.
_ALLOWED_BOOKS_RE = re.compile(
    r"Allowed:\s*(.+?)(?:\.\s+(?:To reset|Upgrade)|$)",
    re.IGNORECASE,
)


def _bookmakers_after_paid_plan_block(
    names: list[str], error: BaseException
) -> list[str] | None:
    """Drop the book named in a paid-plan 403. None means the caller should re-raise."""
    text = str(error)
    if "HTTP 403" not in text:
        return None
    match = _PAID_PLAN_BOOK_RE.search(text)
    if match is None:
        return None
    blocked = match.group(1).strip().casefold()
    if not blocked:
        return None
    kept = [name for name in names if name.casefold() != blocked]
    if not kept or len(kept) == len(names):
        return None
    return kept


def _bookmakers_after_selection_block(
    names: list[str], error: BaseException
) -> list[str] | None:
    """Retry with the books this plan actually allows. None means do not retry."""
    text = str(error)
    if "HTTP 403" not in text:
        return None
    match = _ALLOWED_BOOKS_RE.search(text)
    if match is None:
        return None
    allowed = [part.strip() for part in match.group(1).split(",") if part.strip()]
    if not allowed:
        return None
    allowed_names = {name.casefold() for name in allowed}
    kept = [name for name in names if name.casefold() in allowed_names]
    if kept and len(kept) < len(names):
        return kept
    if {name.casefold() for name in names} == allowed_names:
        return None
    return allowed


def _request_event_odds(event_id: str) -> dict[str, Any] | None:
    bookmaker_names = _resolved_bookmaker_names()
    while True:
        params: dict[str, Any] = {"eventId": event_id}
        if bookmaker_names:
            params["bookmakers"] = ",".join(bookmaker_names)
        try:
            payload = _request_json("/odds", params)
        except RuntimeError as exc:
            remaining = _bookmakers_after_paid_plan_block(bookmaker_names, exc)
            if remaining is None:
                remaining = _bookmakers_after_selection_block(bookmaker_names, exc)
            if remaining is None:
                raise
            dropped = [
                name
                for name in bookmaker_names
                if name.casefold() not in {item.casefold() for item in remaining}
            ]
            LOGGER.warning(
                "Odds-API.io rejected bookmaker %s; retrying without it",
                ", ".join(dropped),
            )
            bookmaker_names = remaining
            _store_bookmaker_resolution(bookmaker_names)
            continue
        if _bookmaker_resolution_value is None:
            _store_bookmaker_resolution(bookmaker_names)
        return payload if isinstance(payload, dict) else None


def _iter_bookmakers(odds_payload: dict[str, Any]) -> list[dict[str, Any]]:
    bookmakers = odds_payload.get("bookmakers") or odds_payload.get("data") or []
    if isinstance(bookmakers, dict):
        return [
            {"name": name, "markets": markets}
            for name, markets in bookmakers.items()
            if isinstance(markets, (dict, list))
        ]
    if isinstance(bookmakers, list):
        return [item for item in bookmakers if isinstance(item, dict)]
    return []


def _iter_markets(bookmaker: dict[str, Any]) -> list[dict[str, Any]]:
    markets = bookmaker.get("markets") or bookmaker.get("odds") or []
    if isinstance(markets, dict):
        return [item for item in markets.values() if isinstance(item, dict)]
    if isinstance(markets, list):
        return [item for item in markets if isinstance(item, dict)]
    return []


def _market_is_moneyline(market: dict[str, Any]) -> bool:
    key = str(market.get("key") or market.get("name") or market.get("market") or "").lower()
    return key in {"h2h", "ml", "moneyline", "match winner", "winner", "match result"}


def _iter_outcomes(market: dict[str, Any]) -> list[dict[str, Any]]:
    outcomes = market.get("outcomes") or market.get("selections") or market.get("prices") or []
    if isinstance(outcomes, dict):
        return [item for item in outcomes.values() if isinstance(item, dict)]
    if isinstance(outcomes, list):
        return [item for item in outcomes if isinstance(item, dict)]
    return []


def _outcome_name(outcome: dict[str, Any]) -> str:
    value = outcome.get("name") or outcome.get("label") or outcome.get("team") or outcome.get("participant")
    if isinstance(value, dict):
        value = value.get("name")
    return str(value or "").strip()


def _outcome_decimal_odds(outcome: dict[str, Any]) -> float | None:
    return _to_float(
        outcome.get("price")
        or outcome.get("odds")
        or outcome.get("decimal")
        or outcome.get("decimalOdds")
    )


def _extract_market_snapshot(
    event: dict[str, Any],
    odds_payload: dict[str, Any],
    *,
    team_a: str | None,
    team_b: str | None,
) -> dict[str, Any] | None:
    team_a_key = normalize_team_name(team_a)
    team_b_key = normalize_team_name(team_b)
    fair_a_values: list[float] = []
    fair_b_values: list[float] = []
    best_a: float | None = None
    best_b: float | None = None
    bookmaker_count = 0
    event_home, event_away = _event_team_names(event)

    for bookmaker in _iter_bookmakers(odds_payload):
        for market in _iter_markets(bookmaker):
            if not _market_is_moneyline(market):
                continue
            odds_a: float | None = None
            odds_b: float | None = None
            odds_rows = market.get("odds")
            if isinstance(odds_rows, list):
                for row in odds_rows:
                    if not isinstance(row, dict):
                        continue
                    home_odds = _to_float(row.get("home"))
                    away_odds = _to_float(row.get("away"))
                    if home_odds is None or away_odds is None:
                        continue
                    home_key = normalize_team_name(event_home)
                    away_key = normalize_team_name(event_away)
                    team_a_key = normalize_team_name(team_a)
                    team_b_key = normalize_team_name(team_b)
                    if home_key == team_a_key and away_key == team_b_key:
                        odds_a, odds_b = home_odds, away_odds
                    elif home_key == team_b_key and away_key == team_a_key:
                        odds_a, odds_b = away_odds, home_odds
                    if odds_a is not None and odds_b is not None:
                        break
            for outcome in _iter_outcomes(market):
                name_key = normalize_team_name(_outcome_name(outcome))
                odds = _outcome_decimal_odds(outcome)
                if odds is None:
                    continue
                if name_key == team_a_key:
                    odds_a = odds
                elif name_key == team_b_key:
                    odds_b = odds
            if odds_a is None or odds_b is None:
                continue
            inv_a = 1.0 / odds_a
            inv_b = 1.0 / odds_b
            total = inv_a + inv_b
            if total <= 1e-9:
                continue
            fair_a_values.append(inv_a / total)
            fair_b_values.append(inv_b / total)
            best_a = odds_a if best_a is None else max(best_a, odds_a)
            best_b = odds_b if best_b is None else max(best_b, odds_b)
            bookmaker_count += 1
            break

    if not fair_a_values or not fair_b_values:
        return None

    event_start = _event_time(event)
    return {
        "team_a_implied_prob": sum(fair_a_values) / len(fair_a_values),
        "team_b_implied_prob": sum(fair_b_values) / len(fair_b_values),
        "team_a_decimal_odds": best_a,
        "team_b_decimal_odds": best_b,
        "bookmaker_count": bookmaker_count,
        "odds_source": "odds-api.io",
        "odds_event_id": _event_id(event),
        "event_starts_at": event_start.isoformat() if event_start else None,
    }


def lookup_market_snapshot(
    team_a: str | None,
    team_b: str | None,
    *,
    start_time: datetime | None = None,
) -> dict[str, Any] | None:
    if not is_configured():
        LOGGER.debug("Odds-API.io not configured; skipping market lookup")
        return None
    try:
        events = _request_events(team_a, team_b, start_time=start_time)
    except Exception as exc:
        LOGGER.warning(
            "Odds-API.io event list failed for %s vs %s: %s",
            team_a,
            team_b,
            exc,
        )
        return None
    if not events:
        LOGGER.info(
            "No odds-api event match for %s vs %s (start=%s)",
            team_a,
            team_b,
            start_time.isoformat() if start_time else None,
        )
        return None
    for event in events:
        event_id = _event_id(event)
        if not event_id:
            continue
        try:
            odds_payload = _request_event_odds(event_id)
        except Exception as exc:
            LOGGER.warning(
                "Odds-API.io odds fetch failed event_id=%s %s vs %s: %s",
                event_id,
                team_a,
                team_b,
                exc,
            )
            continue
        if not odds_payload:
            continue
        snapshot = _extract_market_snapshot(
            event,
            odds_payload,
            team_a=team_a,
            team_b=team_b,
        )
        if snapshot is not None:
            LOGGER.info(
                "Odds snapshot %s vs %s: a=%.2f b=%.2f books=%s event_id=%s",
                team_a,
                team_b,
                snapshot.get("team_a_decimal_odds") or 0.0,
                snapshot.get("team_b_decimal_odds") or 0.0,
                snapshot.get("bookmaker_count"),
                snapshot.get("odds_event_id"),
            )
            return snapshot
    LOGGER.info(
        "Odds-API.io matched event(s) but no moneyline parse for %s vs %s",
        team_a,
        team_b,
    )
    return None
