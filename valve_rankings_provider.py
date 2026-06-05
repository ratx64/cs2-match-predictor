from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from config import (
    VALVE_RANKINGS_CACHE_TTL_HOURS,
    VALVE_RANKINGS_ENABLED,
    VALVE_RANKINGS_REPO_API_URL,
    VALVE_RANKINGS_SNAPSHOT_PATH,
)

LOGGER = logging.getLogger(__name__)
HTTP_TIMEOUT_SECONDS = 20


@dataclass(frozen=True)
class ValveRankingEntry:
    rank: int
    points: float
    team_name: str
    roster: tuple[str, ...]
    source_file: str
    source_url: str
    as_of: str | None = None


def _normalize_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _parse_as_of(filename: str) -> str | None:
    match = re.search(r"standings_global_(\d{4})_(\d{2})_(\d{2})\.md$", filename)
    if not match:
        return None
    return "-".join(match.groups())


def _request_json(url: str) -> Any:
    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "cs2-match-predictor/1.0",
        },
    )
    with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def _request_text(url: str) -> str:
    request = Request(
        url,
        headers={
            "Accept": "text/plain",
            "User-Agent": "cs2-match-predictor/1.0",
        },
    )
    with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
        return response.read().decode("utf-8")


def _latest_global_standings_file() -> dict[str, Any]:
    current_year = datetime.now(timezone.utc).year
    candidates: list[dict[str, Any]] = []
    for year in (current_year, current_year - 1):
        try:
            payload = _request_json(f"{VALVE_RANKINGS_REPO_API_URL}/{year}")
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            LOGGER.debug("Valve rankings directory fetch failed for %s: %s", year, exc)
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            if re.fullmatch(r"standings_global_\d{4}_\d{2}_\d{2}\.md", name):
                candidates.append(item)
    if not candidates:
        raise RuntimeError("No Valve global standings files found")
    return max(candidates, key=lambda item: str(item.get("name") or ""))


def parse_valve_standings_markdown(
    text: str,
    *,
    source_file: str = "",
    source_url: str = "",
) -> list[ValveRankingEntry]:
    entries: list[ValveRankingEntry] = []
    as_of = _parse_as_of(source_file)
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            columns = [column.strip() for column in line.strip().strip("|").split("|")]
            if len(columns) >= 4:
                try:
                    rank = int(columns[0])
                    points = float(columns[1])
                except ValueError:
                    continue
                roster = tuple(
                    player.strip()
                    for player in columns[3].split(",")
                    if player.strip()
                )
                entries.append(
                    ValveRankingEntry(
                        rank=rank,
                        points=points,
                        team_name=columns[2],
                        roster=roster,
                        source_file=source_file,
                        source_url=source_url,
                        as_of=as_of,
                    )
                )
            continue

        match = re.match(r"^\s*(\d+)\s+(\d+(?:\.\d+)?)\s+(.+?)\s*$", line)
        if not match:
            continue
        rank = int(match.group(1))
        points = float(match.group(2))
        remainder = match.group(3).replace("【", " 【").strip()
        tokens = remainder.split()
        first_roster_token = next(
            (index for index, token in enumerate(tokens) if token.endswith(",")),
            None,
        )
        if first_roster_token is None or first_roster_token <= 0:
            continue
        team_name = " ".join(tokens[:first_roster_token]).strip()
        roster_tokens = tokens[first_roster_token:]
        roster: list[str] = []
        for token in roster_tokens:
            if token.startswith("【") or token.lower() == "details":
                break
            player = token.strip().strip(",")
            if player:
                roster.append(player)
        entries.append(
            ValveRankingEntry(
                rank=rank,
                points=points,
                team_name=team_name,
                roster=tuple(roster),
                source_file=source_file,
                source_url=source_url,
                as_of=as_of,
            )
        )
    return entries


def _load_cache() -> dict[str, Any] | None:
    try:
        return json.loads(VALVE_RANKINGS_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _cache_fresh(payload: dict[str, Any]) -> bool:
    fetched_at = str(payload.get("fetched_at") or "")
    try:
        parsed = datetime.fromisoformat(fetched_at.replace("Z", "+00:00"))
    except ValueError:
        return False
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    ttl = timedelta(hours=max(int(VALVE_RANKINGS_CACHE_TTL_HOURS or 1), 1))
    return datetime.now(timezone.utc) - parsed.astimezone(timezone.utc) < ttl


def _entries_from_cache(payload: dict[str, Any]) -> list[ValveRankingEntry]:
    entries: list[ValveRankingEntry] = []
    for item in payload.get("entries") or []:
        if not isinstance(item, dict):
            continue
        try:
            entries.append(
                ValveRankingEntry(
                    rank=int(item["rank"]),
                    points=float(item["points"]),
                    team_name=str(item["team_name"]),
                    roster=tuple(str(player) for player in item.get("roster") or []),
                    source_file=str(item.get("source_file") or ""),
                    source_url=str(item.get("source_url") or ""),
                    as_of=item.get("as_of"),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return entries


def _save_cache(entries: list[ValveRankingEntry], *, source_file: str, source_url: str) -> None:
    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "source_file": source_file,
        "source_url": source_url,
        "entries": [asdict(entry) for entry in entries],
    }
    try:
        VALVE_RANKINGS_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        VALVE_RANKINGS_SNAPSHOT_PATH.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    except OSError as exc:
        LOGGER.debug("Valve rankings cache write failed: %s", exc)


def load_valve_rankings(*, use_cache: bool = True) -> list[ValveRankingEntry]:
    if not VALVE_RANKINGS_ENABLED:
        return []
    cached = _load_cache() if use_cache else None
    if cached and _cache_fresh(cached):
        return _entries_from_cache(cached)
    try:
        latest = _latest_global_standings_file()
        source_file = str(latest.get("name") or "")
        source_url = str(latest.get("download_url") or "")
        if not source_url:
            raise RuntimeError(f"Valve standings file has no download_url: {source_file}")
        entries = parse_valve_standings_markdown(
            _request_text(source_url),
            source_file=source_file,
            source_url=source_url,
        )
        if not entries:
            raise RuntimeError(f"Valve standings file parsed no entries: {source_file}")
        _save_cache(entries, source_file=source_file, source_url=source_url)
        return entries
    except Exception as exc:
        if cached:
            LOGGER.warning("Valve rankings fetch failed; using stale cache: %s", exc)
            return _entries_from_cache(cached)
        raise


def find_valve_ranking(
    team_name: Any,
    *,
    acronym: Any = None,
    rankings: list[ValveRankingEntry] | None = None,
    use_cache: bool = True,
) -> ValveRankingEntry | None:
    names = [_normalize_key(team_name), _normalize_key(acronym)]
    names = [name for name in names if name]
    if not names:
        return None
    for entry in rankings if rankings is not None else load_valve_rankings(use_cache=use_cache):
        entry_key = _normalize_key(entry.team_name)
        if entry_key in names:
            return entry
    return None


def enrich_match_with_valve_rankings(
    match: dict[str, Any],
    *,
    rankings: list[ValveRankingEntry] | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    enriched = dict(match)
    resolved_rankings = rankings if rankings is not None else load_valve_rankings(use_cache=use_cache)
    team1 = find_valve_ranking(
        enriched.get("team1"),
        acronym=enriched.get("team1_acronym"),
        rankings=resolved_rankings,
        use_cache=use_cache,
    )
    team2 = find_valve_ranking(
        enriched.get("team2"),
        acronym=enriched.get("team2_acronym"),
        rankings=resolved_rankings,
        use_cache=use_cache,
    )
    if team1 is not None:
        enriched["team1_rank"] = team1.rank
        enriched["team1_valve_points"] = team1.points
        enriched["team1_valve_name"] = team1.team_name
        enriched["team1_valve_roster"] = list(team1.roster)
    if team2 is not None:
        enriched["team2_rank"] = team2.rank
        enriched["team2_valve_points"] = team2.points
        enriched["team2_valve_name"] = team2.team_name
        enriched["team2_valve_roster"] = list(team2.roster)
    if team1 is not None or team2 is not None:
        enriched["ranking_source"] = "valve"
        enriched["ranking_source_file"] = (team1 or team2).source_file
        enriched["ranking_as_of"] = (team1 or team2).as_of
    return enriched
