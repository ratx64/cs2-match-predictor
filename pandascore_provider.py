from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from config import PANDASCORE_BASE_URL, PANDASCORE_ENABLED, PANDASCORE_TOKEN, PREDICTION_TIMEZONE

LOGGER = logging.getLogger(__name__)
PREDICTION_TZ = ZoneInfo(PREDICTION_TIMEZONE)
HTTP_TIMEOUT_SECONDS = 20


def is_configured() -> bool:
    return bool(PANDASCORE_ENABLED and PANDASCORE_TOKEN)


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _parse_datetime(value: Any) -> datetime | None:
    text = _normalize_text(value)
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


def _match_time(match: dict[str, Any]) -> datetime | None:
    for key in ("scheduled_at", "begin_at", "original_scheduled_at"):
        parsed = _parse_datetime(match.get(key))
        if parsed is not None:
            return parsed
    return None


def _best_of(match: dict[str, Any]) -> int | None:
    value = match.get("number_of_games") or match.get("games_count")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _event_name(match: dict[str, Any]) -> str | None:
    parts: list[str] = []
    for container_name in ("league", "serie", "tournament"):
        container = match.get(container_name)
        if isinstance(container, dict):
            name = _normalize_text(container.get("name") or container.get("full_name"))
            if name and name not in parts:
                parts.append(name)
    return " - ".join(parts) if parts else None


def _tournament_tier(match: dict[str, Any]) -> str | None:
    tournament = match.get("tournament")
    if not isinstance(tournament, dict):
        return None
    tier = _normalize_text(tournament.get("tier")).lower()
    return tier or None


def _opponents(match: dict[str, Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in match.get("opponents") or []:
        if not isinstance(item, dict):
            continue
        opponent = item.get("opponent")
        if not isinstance(opponent, dict):
            continue
        name = _normalize_text(opponent.get("name"))
        if not name:
            continue
        normalized.append(
            {
                "id": opponent.get("id"),
                "name": name,
                "slug": opponent.get("slug"),
                "acronym": opponent.get("acronym"),
            }
        )
    return normalized[:2]


def _lineup(match: dict[str, Any], opponent_id: Any) -> list[dict[str, Any]]:
    players: list[dict[str, Any]] = []
    for game in match.get("games") or []:
        if not isinstance(game, dict):
            continue
        for player in game.get("players") or []:
            if not isinstance(player, dict):
                continue
            if opponent_id is not None and player.get("team_id") != opponent_id:
                continue
            player_id = player.get("id") or player.get("player_id")
            name = _normalize_text(player.get("name") or player.get("slug"))
            if player_id is None or not name:
                continue
            entry = {"id": player_id, "name": name}
            if entry not in players:
                players.append(entry)
    return players[:5]


def _score_for_opponent(match: dict[str, Any], opponent_id: Any) -> int | None:
    for result in match.get("results") or []:
        if not isinstance(result, dict):
            continue
        if result.get("team_id") != opponent_id:
            continue
        try:
            return int(result.get("score"))
        except (TypeError, ValueError):
            return None
    return None


def normalize_match(match: dict[str, Any]) -> dict[str, Any] | None:
    opponents = _opponents(match)
    if len(opponents) < 2:
        return None
    if any(_normalize_text(item.get("name")).upper() == "TBD" for item in opponents):
        return None

    start = _match_time(match)
    start_local = start.astimezone(PREDICTION_TZ) if start is not None else None
    team1, team2 = opponents[0], opponents[1]
    payload: dict[str, Any] = {
        "match_id": match.get("id"),
        "team1": team1["name"],
        "team2": team2["name"],
        "team1_id": team1.get("id"),
        "team2_id": team2.get("id"),
        "team1_acronym": team1.get("acronym"),
        "team2_acronym": team2.get("acronym"),
        "best_of": _best_of(match),
        "event_name": _event_name(match) or _normalize_text(match.get("name")),
        "source": "pandascore",
        "match_start_ts_utc": start.isoformat() if start is not None else None,
        "match_date_local": start_local.date().isoformat() if start_local else None,
        "pandascore_slug": match.get("slug"),
        "pandascore_status": match.get("status"),
        "pandascore_tournament_tier": _tournament_tier(match),
        "_detail_enriched": True,
    }
    team1_lineup = _lineup(match, team1.get("id"))
    team2_lineup = _lineup(match, team2.get("id"))
    if team1_lineup:
        payload["team1_lineup"] = team1_lineup
        payload["team1_lineup_confirmed"] = len(team1_lineup) >= 5
    if team2_lineup:
        payload["team2_lineup"] = team2_lineup
        payload["team2_lineup_confirmed"] = len(team2_lineup) >= 5
    return payload


def normalize_result(match: dict[str, Any]) -> dict[str, Any] | None:
    normalized = normalize_match(match)
    if normalized is None:
        return None
    if _normalize_text(match.get("status")) != "finished":
        return None
    score1 = _score_for_opponent(match, normalized.get("team1_id"))
    score2 = _score_for_opponent(match, normalized.get("team2_id"))
    winner = match.get("winner")
    winner_name = _normalize_text(winner.get("name") if isinstance(winner, dict) else None)
    if score1 is None or score2 is None or score1 == score2:
        if winner_name and winner_name == normalized.get("team1"):
            score1, score2 = 1, 0
        elif winner_name and winner_name == normalized.get("team2"):
            score1, score2 = 0, 1
        else:
            return None
    normalized["score1"] = score1
    normalized["score2"] = score2
    normalized["source"] = "pandascore"
    return normalized


class PandaScoreClient:
    def __init__(self, base_url: str = PANDASCORE_BASE_URL, token: str = PANDASCORE_TOKEN) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    async def get_upcoming_matches(self, days: int) -> list[dict[str, Any]]:
        if not is_configured():
            return []
        cutoff = datetime.now(timezone.utc) + timedelta(days=max(days, 0))
        params = {
            "per_page": 100,
            "sort": "scheduled_at",
        }
        raw_matches = await asyncio.to_thread(
            self._request_json, "/csgo/matches/upcoming", params
        )
        matches: list[dict[str, Any]] = []
        for item in raw_matches if isinstance(raw_matches, list) else []:
            if not isinstance(item, dict):
                continue
            start = _match_time(item)
            if start is not None and start > cutoff:
                continue
            normalized = normalize_match(item)
            if normalized is not None:
                matches.append(normalized)
        return matches

    async def get_match_result(self, match_id: int | str) -> dict[str, Any] | None:
        if not is_configured():
            return None
        params = {
            "filter[id]": str(match_id),
            "per_page": 1,
        }
        raw_matches = await asyncio.to_thread(
            self._request_json, "/csgo/matches/past", params
        )
        if not isinstance(raw_matches, list) or not raw_matches:
            return None
        first = raw_matches[0]
        return normalize_result(first) if isinstance(first, dict) else None

    def _request_json(self, path: str, params: dict[str, Any]) -> Any:
        query = urlencode(params)
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{query}"
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self.token}",
                "User-Agent": "cs2-match-predictor/1.0",
            },
        )
        try:
            with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"PandaScore API returned HTTP {exc.code}: {body[:300]}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"PandaScore API request failed: {exc}") from exc


_DEFAULT_CLIENT: PandaScoreClient | None = None


def get_client() -> PandaScoreClient:
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = PandaScoreClient()
    return _DEFAULT_CLIENT


async def get_upcoming_matches(days: int = 3) -> list[dict[str, Any]]:
    return await get_client().get_upcoming_matches(days=days)


async def get_match_result(match_id: int | str) -> dict[str, Any] | None:
    return await get_client().get_match_result(match_id=match_id)
