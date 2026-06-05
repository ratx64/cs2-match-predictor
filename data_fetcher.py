from __future__ import annotations

import asyncio
import gzip
import json
import logging
import random
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from config import (
    CACHE_TTL_HOURS,
    CAMOUFOX_PROXY,
    CS2_MAPS,
    EVENT_TIER_KEYWORDS,
    MIN_EVENT_STAR_RATING,
    PREDICTION_TIMEZONE,
    SQLITE_DB,
)
from pandascore_provider import (
    get_match_result as get_pandascore_match_result,
    get_upcoming_matches as get_pandascore_upcoming_matches,
    is_configured as pandascore_is_configured,
)

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover - depends on local environment
    BeautifulSoup = None

# One-time setup after installing requirements:
#   pip install camoufox[geoip]
#   python -m camoufox fetch
#
# Camoufox is a stealth Firefox build that injects fingerprints at the C++ level,
# making it undetectable by Cloudflare's bot detection (unlike plain Playwright).
# It is fully API-compatible with Playwright — only the browser init changes.
try:
    from camoufox.async_api import AsyncCamoufox

    _CAMOUFOX_AVAILABLE = True
except ImportError:
    AsyncCamoufox = None
    _CAMOUFOX_AVAILABLE = False

try:
    from playwright.async_api import (
        Error as PlaywrightError,
        TimeoutError as PlaywrightTimeoutError,
        async_playwright,
    )

    _PLAYWRIGHT_AVAILABLE = True
except ImportError:
    async_playwright = None
    _PLAYWRIGHT_AVAILABLE = False

    class PlaywrightError(RuntimeError):
        pass

    class PlaywrightTimeoutError(PlaywrightError):
        pass


if not _CAMOUFOX_AVAILABLE and not _PLAYWRIGHT_AVAILABLE:
    raise ImportError(
        "Neither camoufox nor playwright is installed.\n"
        "Run: pip install camoufox[geoip] && python -m camoufox fetch"
    )

LOGGER = logging.getLogger(__name__)
PREDICTION_TZ = ZoneInfo(PREDICTION_TIMEZONE)

HLTV_BASE_URL = "https://www.hltv.org"
CSAPI_BASE_URL = "https://api.csapi.de"
MATCHES_URL = f"{HLTV_BASE_URL}/matches"
RESULTS_URL = f"{HLTV_BASE_URL}/results"
TEAM_STATS_URL = f"{HLTV_BASE_URL}/stats/teams"
PLAYER_STATS_URL = f"{HLTV_BASE_URL}/stats/players"
TEAM_MAP_STATS_URL = f"{HLTV_BASE_URL}/stats/teams/maps"
TEAM_PAGE_URL = f"{HLTV_BASE_URL}/team"
MATCH_PAGE_URL = f"{HLTV_BASE_URL}/matches"

DEFAULT_NAVIGATION_TIMEOUT_MS = 45_000
NETWORK_IDLE_TIMEOUT_MS = 10_000
POST_RENDER_WAIT_MS = 1_500
SELECTOR_WAIT_TIMEOUT_MS = 7_000
RESULTS_PAGE_SIZE = 100
HTTP_FETCH_TIMEOUT_SECONDS = 20
PLAYWRIGHT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:136.0) "
    "Gecko/20100101 Firefox/136.0"
)
BLOCKED_RESOURCE_TYPES = {"image", "media", "font"}
PREMIER_EVENT_KEYWORDS = (
    "major",
    "blast",
    "iem",
    "esl pro league",
    "esl challenger",
    "pgl",
    "katowice",
    "cologne",
    "thunderpick",
    "world final",
    "masters",
)
_LISTING_STAGE_MARKERS = (
    "grand final",
    "semi-final",
    "semifinal",
    "quarter-final",
    "quarterfinal",
    "upper bracket",
    "lower bracket",
    "elimination match",
    "decider match",
    "opening match",
    "play-in",
    "showmatch",
    "swiss round",
)
_LOWERCASE_NAME_CONNECTORS = {
    "and",
    "at",
    "de",
    "do",
    "for",
    "in",
    "of",
    "on",
    "the",
    "to",
}
_TEAM_NAME_SUFFIX_HINTS = {"academy", "female", "fe", "junior", "women"}
_LISTING_DAY_PATTERN = re.compile(
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s*-\s*(\d{4}-\d{2}-\d{2})",
    flags=re.IGNORECASE,
)
_MAP_NAME_ALIASES = {
    "dust2": "dust2",
    "dust 2": "dust2",
    "dust ii": "dust2",
    "inferno": "inferno",
    "mirage": "mirage",
    "nuke": "nuke",
    "ancient": "ancient",
    "anubis": "anubis",
    "overpass": "overpass",
}
_DISPLAY_MAP_NAMES = {
    "dust2": "Dust2",
    "inferno": "Inferno",
    "mirage": "Mirage",
    "nuke": "Nuke",
    "ancient": "Ancient",
    "anubis": "Anubis",
    "overpass": "Overpass",
}

# ── Cloudflare detection & retry config ───────────────────────────────────────
# Phrases that appear in Cloudflare challenge / block pages but never in real
# HLTV content. Checking for these lets us detect a soft-block early.
_CF_BLOCK_PHRASES: tuple[str, ...] = (
    "just a moment",
    "checking your browser",
    "please wait",
    "enable javascript and cookies",
    "cf-browser-verification",
    "ray id",
    "attention required",
    "cloudflare",
    "why have i been blocked",
    "error 1020",
    "error 1015",
)
_CF_MAX_RETRIES = 3  # attempts per URL before giving up
_CF_RETRY_BASE_DELAY = 4.0  # seconds — doubles each retry (4s, 8s, 16s)
PAGE_SEMAPHORE_ACQUIRE_TIMEOUT_SECONDS = 120
BROWSER_CLOSE_TIMEOUT_SECONDS = 10
# Minimum real content size.  A CF challenge page is ~10 KB; real HLTV pages
# are typically 100 KB+.  Pages smaller than this threshold are re-checked.
_CF_MIN_CONTENT_BYTES = 20_000


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _slugify(value: str | None) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", (value or "").lower()).strip("-")
    return cleaned or "unknown"


def _map_key(value: Any) -> str | None:
    normalized = _normalize_text(value).lower()
    normalized = re.sub(r"^de_", "", normalized).strip()
    return _MAP_NAME_ALIASES.get(normalized)


def _normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _normalize_lookup(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", _normalize_text(value).lower())


def _extract_id_from_href(href: str | None, entity: str) -> int | None:
    if not href:
        return None
    patterns = {
        "team": r"/(?:stats/teams|team)/(\d+)",
        "player": r"/(?:stats/players|player)/(\d+)",
        "match": r"/matches/(\d+)",
    }
    match = re.search(patterns[entity], href)
    return int(match.group(1)) if match else None


def _parse_numeric(value: Any) -> Any:
    if value is None:
        return None
    text = _normalize_text(value)
    if not text or text in {"-", "N/A", "TBD"}:
        return None
    lowered = text.lower()
    if lowered == "live":
        return text
    cleaned = (
        text.replace("%", "")
        .replace("$", "")
        .replace(",", "")
        .replace("+", "")
        .replace(" ", "")
    )
    if re.fullmatch(r"-?\d+", cleaned):
        return int(cleaned)
    if re.fullmatch(r"-?\d+\.\d+", cleaned):
        return float(cleaned)
    return text


def _as_int(value: Any) -> int | None:
    numeric = _parse_numeric(value)
    if isinstance(numeric, (int, float)):
        return int(numeric)
    return None


def _coerce_unix_timestamp(value: Any) -> float | None:
    numeric = _parse_numeric(value)
    if not isinstance(numeric, (int, float)):
        return None
    timestamp = float(numeric)
    if timestamp > 10_000_000_000:
        timestamp /= 1000.0
    return timestamp


def _timestamp_iso_utc(value: float | None) -> str | None:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def _match_date_local_iso(
    *,
    timestamp: float | None = None,
    listing_day: date | None = None,
) -> str | None:
    if timestamp is not None:
        try:
            dt_utc = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
            return dt_utc.astimezone(PREDICTION_TZ).date().isoformat()
        except (TypeError, ValueError, OSError):
            pass
    if listing_day is not None:
        return listing_day.isoformat()
    return None


def _parse_pct_value(value: Any) -> float | None:
    numeric = _parse_numeric(value)
    if not isinstance(numeric, (int, float)):
        return None
    parsed = float(numeric)
    if parsed > 1.0:
        parsed /= 100.0
    return parsed


def _is_closed_target_error(exc: Exception) -> bool:
    message = _normalize_text(exc).lower()
    return any(
        fragment in message
        for fragment in (
            "target page, context or browser has been closed",
            "browsercontext.new_page: target page, context or browser has been closed",
            "target closed",
            "has been closed",
        )
    )


def _require_bs4() -> None:
    if BeautifulSoup is None:
        raise RuntimeError(
            "beautifulsoup4 is required for HLTV HTML parsing. "
            "Install it with `python -m pip install beautifulsoup4`."
        )


def _require_browser() -> None:
    """Raise a clear error if neither camoufox nor playwright is usable."""
    if not _CAMOUFOX_AVAILABLE and not _PLAYWRIGHT_AVAILABLE:
        raise RuntimeError(
            "No browser backend available.\n"
            "Preferred:  pip install camoufox[geoip] && python -m camoufox fetch\n"
            "Fallback:   pip install playwright && python -m playwright install firefox"
        )


def _is_cloudflare_block(html: str) -> bool:
    """Return True if the HTML looks like a Cloudflare challenge or block page."""
    if not html:
        return True
    lowered = html.lower()
    if any(phrase in lowered for phrase in _CF_BLOCK_PHRASES):
        return True
    # Keep the size check as a fallback for small non-HLTV challenge pages.
    if len(html.encode("utf-8", errors="replace")) < _CF_MIN_CONTENT_BYTES:
        return any(phrase in lowered for phrase in _CF_BLOCK_PHRASES)
    return any(
        phrase in lowered
        for phrase in ("error 1020", "error 1015", "why have i been blocked")
    )


def _browser_proxy_options(proxy_url: str | None = None) -> dict[str, str] | None:
    raw = _normalize_text(proxy_url if proxy_url is not None else CAMOUFOX_PROXY)
    if not raw:
        return None
    if "://" not in raw:
        raw = f"http://{raw}"

    parsed = urlsplit(raw)
    if not parsed.hostname:
        raise ValueError("CAMOUFOX_PROXY must include a proxy host")

    scheme = parsed.scheme or "http"
    server = f"{scheme}://{parsed.hostname}"
    if parsed.port is not None:
        server = f"{server}:{parsed.port}"

    proxy: dict[str, str] = {"server": server}
    if parsed.username:
        proxy["username"] = unquote(parsed.username)
    if parsed.password:
        proxy["password"] = unquote(parsed.password)
    return proxy


def _extract_star_rating(node: Any) -> int:
    filled = node.select(".matchRating i.faded + i, .stars i:not(.faded)")
    if filled:
        return len(filled)
    icons = node.select(".matchRating i, .stars i")
    if icons:
        return len([icon for icon in icons if "faded" not in icon.get("class", [])])
    text = _normalize_text(
        node.select_one(".matchMeta") or node.select_one(".stars") or ""
    )
    numeric = re.search(r"(\d)\s*star", text, flags=re.IGNORECASE)
    return int(numeric.group(1)) if numeric else 0


def _build_url(base: str, **params: Any) -> str:
    query = urlencode(
        {key: value for key, value in params.items() if value not in (None, "")}
    )
    return f"{base}?{query}" if query else base


def _classify_event_tier_name(event_name: Any) -> int:
    lowered = _normalize_text(event_name).lower()
    for tier, keywords in sorted(EVENT_TIER_KEYWORDS.items()):
        if any(keyword in lowered for keyword in keywords):
            return tier
    return 3


class SQLiteTTLCache:
    def __init__(
        self, db_path: str = SQLITE_DB, ttl_hours: int = CACHE_TTL_HOURS
    ) -> None:
        self.db_path = db_path
        self.ttl = timedelta(hours=ttl_hours)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_schema(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS fetch_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def get(self, cache_key: str) -> Any | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT payload, created_at FROM fetch_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        created_at = datetime.fromisoformat(row["created_at"])
        if _utcnow() - created_at > self.ttl:
            return None
        return json.loads(row["payload"])

    def set(self, cache_key: str, payload: Any) -> None:
        serialized = json.dumps(payload, ensure_ascii=True)
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO fetch_cache (cache_key, payload, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload = excluded.payload,
                    created_at = excluded.created_at
                """,
                (cache_key, serialized, _utcnow().isoformat()),
            )
            connection.commit()


class HLTVDataFetcher:
    _startup_log_emitted = False

    def __init__(
        self,
        db_path: str = SQLITE_DB,
        cache_ttl_hours: int = CACHE_TTL_HOURS,
        session: Any | None = None,
    ) -> None:
        self.cache = SQLiteTTLCache(db_path=db_path, ttl_hours=cache_ttl_hours)
        self._session = session
        self._playwright: Any | None = None
        self._browser: Any | None = None
        self._context: Any | None = None
        self._browser_lock = asyncio.Lock()
        self._page_semaphore = asyncio.Semaphore(1)
        self._http_semaphore = asyncio.Semaphore(4)
        self._page_delay_lock = asyncio.Lock()
        self._last_page_started_at: float | None = None
        self._stats_table_memory_cache: dict[str, list[dict[str, Any]]] = {}
        self._stats_table_inflight: dict[str, asyncio.Task[list[dict[str, Any]]]] = {}
        self._team_context_memory_cache: dict[str, dict[str, Any]] = {}
        self._player_context_memory_cache: dict[str, dict[str, Any]] = {}
        self._team_name_lookup: dict[int, str] = {}
        self._player_context_seeds: dict[int, dict[str, Any]] = {}
        self._lookup_warning_keys: set[str] = set()
        self._managed_calls = 0
        self._managed_calls_lock = asyncio.Lock()

        if not type(self)._startup_log_emitted:
            LOGGER.info(
                "Using Playwright Firefox for full dynamic page rendering on HLTV.org"
            )
            type(self)._startup_log_emitted = True

    async def run_managed(self, operation: Any) -> Any:
        async with self._managed_calls_lock:
            self._managed_calls += 1
        try:
            return await operation
        finally:
            should_close = False
            async with self._managed_calls_lock:
                self._managed_calls -= 1
                should_close = self._managed_calls == 0
            if should_close:
                await self.aclose()

    async def aclose(self) -> None:
        async with self._browser_lock:
            context = self._context
            browser = self._browser
            backend = self._playwright
            self._context = None
            self._browser = None
            self._playwright = None

        if context is not None:
            await self._close_with_timeout(context.close(), "browser context")
        if browser is not None:
            await self._close_with_timeout(browser.close(), "browser")
        if backend is not None:
            try:
                # Camoufox uses async context manager protocol (__aexit__),
                # plain Playwright exposes .stop().
                if hasattr(backend, "__aexit__"):
                    await self._close_with_timeout(
                        backend.__aexit__(None, None, None), "browser backend"
                    )
                elif hasattr(backend, "stop"):
                    await self._close_with_timeout(backend.stop(), "browser backend")
            except Exception:
                LOGGER.debug("Browser backend shutdown failed", exc_info=True)

    @staticmethod
    async def _close_with_timeout(awaitable: Any, label: str) -> None:
        try:
            await asyncio.wait_for(awaitable, timeout=BROWSER_CLOSE_TIMEOUT_SECONDS)
        except TimeoutError:
            LOGGER.warning(
                "Timed out after %ss closing %s; continuing cleanup.",
                BROWSER_CLOSE_TIMEOUT_SECONDS,
                label,
            )
        except Exception:
            LOGGER.debug("%s close failed", label.capitalize(), exc_info=True)

    async def _recover_stalled_browser_state(self) -> None:
        async with self._browser_lock:
            context = self._context
            browser = self._browser
            backend = self._playwright
            self._context = None
            self._browser = None
            self._playwright = None
            self._page_semaphore = asyncio.Semaphore(1)

        if context is not None:
            await self._close_with_timeout(context.close(), "stalled browser context")
        if browser is not None:
            await self._close_with_timeout(browser.close(), "stalled browser")
        if backend is not None:
            if hasattr(backend, "__aexit__"):
                await self._close_with_timeout(
                    backend.__aexit__(None, None, None), "stalled browser backend"
                )
            elif hasattr(backend, "stop"):
                await self._close_with_timeout(
                    backend.stop(), "stalled browser backend"
                )

    async def get_upcoming_matches(
        self,
        days: int = 3,
        min_star_rating: int = MIN_EVENT_STAR_RATING,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        cache_key = f"upcoming_matches::{days}::{min_star_rating}"
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            return cached
        try:
            matches = await self._fetch_upcoming_matches(
                days=days, min_star_rating=min_star_rating
            )
        except Exception as exc:
            LOGGER.error("Upcoming match fetch failed: %s", exc)
            matches = []
        filtered = [
            match
            for match in matches
            if match.get("team1")
            and match.get("team2")
            and match["team1"] != "TBD"
            and match["team2"] != "TBD"
        ]
        self.cache.set(cache_key, filtered)
        return filtered

    async def get_match_detail(
        self,
        match_id: int,
        candidate: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        cache_key = f"match_detail::{int(match_id)}"
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            return {**(candidate or {}), **cached}

        seed = dict(candidate or {})
        seed["match_id"] = int(match_id)
        detail = await self._enrich_upcoming_match(seed)
        if detail is None:
            detail = seed

        self._remember_team_name(detail.get("team1_id"), detail.get("team1"))
        self._remember_team_name(detail.get("team2_id"), detail.get("team2"))
        self.cache.set(cache_key, detail)
        return detail

    async def get_team_stats(
        self,
        team_id: int,
        start_date: str,
        end_date: str,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        stats = await self._get_stats_table(
            "team", TEAM_STATS_URL, start_date, end_date, use_cache
        )
        team_stats = next((row for row in stats if row.get("id") == int(team_id)), None)
        if team_stats is None:
            raise LookupError(f"No team stats found for team_id={team_id}")
        return team_stats

    async def get_player_stats(
        self,
        player_id: int,
        start_date: str,
        end_date: str,
        use_cache: bool = True,
        nickname: str | None = None,
    ) -> dict[str, Any]:
        cache_key = f"player_stats::{int(player_id)}::{start_date}::{end_date}"
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            return cached

        resolved_nickname = _normalize_text(
            nickname
            or (self._player_context_seeds.get(int(player_id)) or {}).get("nickname")
            or str(player_id)
        )
        stats_url = _build_url(
            f"{PLAYER_STATS_URL}/{int(player_id)}/{_slugify(resolved_nickname)}",
            startDate=start_date,
            endDate=end_date,
        )
        profile_url = f"{HLTV_BASE_URL}/player/{int(player_id)}/{_slugify(resolved_nickname)}"
        payload: dict[str, Any] | None = None
        last_exc: Exception | None = None

        for url, use_browser in (
            (stats_url, False),
            (stats_url, True),
            (profile_url, False),
            (profile_url, True),
        ):
            try:
                html = (
                    await self._fetch_text(url, wait_selectors=self._player_wait_selectors())
                    if use_browser
                    else await self._fetch_text_http(
                        url,
                        expected_markers=(
                            "Rating 3.0",
                            "Rating 2.1",
                            "Rating 2.0",
                            "Rating 1.0",
                            "Maps played",
                            "KPR",
                            "ADR",
                            "Complete statistics for",
                        ),
                    )
                )
                payload = self._parse_player_stats_page(
                    html=html,
                    player_id=int(player_id),
                    nickname=resolved_nickname,
                )
                break
            except Exception as exc:
                last_exc = exc

        if payload is None:
            if last_exc is not None:
                raise last_exc
            raise ValueError(
                f"Unable to fetch player stats page for {resolved_nickname} ({player_id})"
            )
        self.cache.set(cache_key, payload)
        return payload

    async def get_h2h(
        self,
        team1: int | str | dict[str, Any],
        team2: int | str | dict[str, Any],
        days: int = 180,
        max_results: int = 200,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        team1_name = self._resolve_team_display_name(team1)
        team2_name = self._resolve_team_display_name(team2)
        cache_key = f"h2h::{_normalize_lookup(team1_name)}::{_normalize_lookup(team2_name)}::{days}"
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            return cached
        if not team1_name or not team2_name:
            summary = self._empty_h2h(team1_name, team2_name)
            self.cache.set(cache_key, summary)
            return summary

        results = await self._get_recent_results(
            days=days, max_results=max_results, use_cache=use_cache
        )
        relevant = []
        team1_key = _normalize_lookup(team1_name)
        team2_key = _normalize_lookup(team2_name)
        for result in results:
            if {
                _normalize_lookup(result.get("team1")),
                _normalize_lookup(result.get("team2")),
            } != {
                team1_key,
                team2_key,
            }:
                continue
            relevant.append(result)

        team1_wins = 0
        team2_wins = 0
        for match in relevant:
            score1 = _parse_numeric(match.get("score1"))
            score2 = _parse_numeric(match.get("score2"))
            if score1 is None or score2 is None:
                continue
            winner = match.get("team1") if score1 > score2 else match.get("team2")
            if _normalize_lookup(winner) == team1_key:
                team1_wins += 1
            elif _normalize_lookup(winner) == team2_key:
                team2_wins += 1

        total = team1_wins + team2_wins
        summary = {
            "team1": team1_name,
            "team2": team2_name,
            "matches_played": total,
            "team1_wins": team1_wins,
            "team2_wins": team2_wins,
            "team1_win_pct": round(team1_wins / total, 4) if total else 0.0,
            "team2_win_pct": round(team2_wins / total, 4) if total else 0.0,
            "recent_matches": relevant[:10],
        }
        self.cache.set(cache_key, summary)
        return summary

    async def get_recent_results(
        self,
        days: int = 1,
        max_results: int = 200,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        return await self._get_recent_results(
            days=days, max_results=max_results, use_cache=use_cache
        )

    async def get_match_result(self, match_id: int | str) -> dict[str, Any] | None:
        return await self._get_match_result_from_csapi(match_id)

    async def get_team_map_stats(
        self,
        team_id: int,
        team_name: str,
        start_date: str,
        end_date: str,
        use_cache: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Fetch per-map win rates for a team from HLTV stats/teams/maps."""
        cache_key = f"team_map_stats::v2::{team_id}::{start_date}::{end_date}"
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            return cached

        url = _build_url(
            f"{TEAM_MAP_STATS_URL}/{int(team_id)}/{_slugify(team_name)}",
            startDate=start_date,
            endDate=end_date,
        )
        try:
            try:
                html = await self._fetch_text_http(
                    url,
                    expected_markers=(
                        "Map overview",
                        "Map breakdown",
                        "Wins / draws / losses",
                        "Win rate",
                    ),
                )
            except Exception:
                html = await self._fetch_text(
                    url, wait_selectors=self._team_map_wait_selectors()
                )
            map_stats = self._parse_map_stats_table(html)
        except Exception as exc:
            LOGGER.warning(
                "Team map stats fetch failed for %s (%s): %s", team_name, team_id, exc
            )
            map_stats = {}

        self.cache.set(cache_key, map_stats)
        return map_stats

    async def get_team_context(
        self,
        team_id: int,
        team_name: str,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        cache_key = f"team_context::{team_id}::{_slugify(team_name)}"
        if cache_key in self._team_context_memory_cache:
            return self._team_context_memory_cache[cache_key]
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            self._team_context_memory_cache[cache_key] = cached
            self._remember_team_name(team_id, cached.get("title") or team_name)
            self._seed_player_contexts(
                team_id, cached.get("title") or team_name, cached.get("players") or {}
            )
            return cached

        try:
            html = await self._fetch_text(
                f"{TEAM_PAGE_URL}/{int(team_id)}/{_slugify(team_name)}",
                wait_selectors=(
                    ".profile-team-name",
                    "table.players-table",
                    "a[href*='/player/']",
                ),
            )
            payload = self._parse_team_context(
                html=html, team_id=team_id, team_name=team_name
            )
        except Exception as exc:
            LOGGER.warning(
                "Team context fetch failed for %s (%s): %s", team_name, team_id, exc
            )
            payload = self._default_team_context(team_id=team_id, team_name=team_name)

        self._team_context_memory_cache[cache_key] = payload
        self._remember_team_name(team_id, payload.get("title") or team_name)
        self._seed_player_contexts(
            team_id, payload.get("title") or team_name, payload.get("players") or {}
        )
        self.cache.set(cache_key, payload)
        return payload

    async def get_player_context(
        self,
        player_id: int,
        nickname: str,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        cache_key = f"player_context::{player_id}::{_slugify(nickname)}"
        if cache_key in self._player_context_memory_cache:
            return self._player_context_memory_cache[cache_key]
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            self._player_context_memory_cache[cache_key] = cached
            return cached

        seed = self._player_context_seeds.get(int(player_id))
        payload = self._default_player_context(player_id=player_id, nickname=nickname)
        if seed is not None:
            payload["nickname"] = _normalize_text(seed.get("nickname") or nickname)
            payload["team"] = _normalize_text(seed.get("team"))
            payload["team_id"] = _parse_numeric(seed.get("team_id"))

        self._player_context_memory_cache[cache_key] = payload
        self.cache.set(cache_key, payload)
        return payload

    async def build_team_bundle(
        self,
        team_id: int,
        team_name: str,
        start_date_3m: str,
        start_date_6m: str,
        end_date: str,
        lineup_players: list[dict[str, Any]] | None = None,
        lineup_confirmed: bool = False,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        team_context = await self.get_team_context(
            team_id=team_id, team_name=team_name, use_cache=use_cache
        )
        stats_3m, stats_6m, map_stats = await asyncio.gather(
            self._safe_team_stats_lookup(
                team_id=team_id,
                team_name=team_name,
                start_date=start_date_3m,
                end_date=end_date,
                use_cache=use_cache,
            ),
            self._safe_team_stats_lookup(
                team_id=team_id,
                team_name=team_name,
                start_date=start_date_6m,
                end_date=end_date,
                use_cache=use_cache,
            ),
            self.get_team_map_stats(
                team_id=team_id,
                team_name=team_name,
                start_date=start_date_3m,
                end_date=end_date,
                use_cache=use_cache,
            ),
        )
        player_entries, lineup_metadata = self._team_lineup_selection(
            team_context=team_context,
            lineup_players=lineup_players,
            lineup_confirmed=lineup_confirmed,
        )
        players = (
            await asyncio.gather(
                *[
                    self._build_player_bundle(
                        player_id=int(player_id),
                        nickname=nickname,
                        start_date_3m=start_date_3m,
                        start_date_6m=start_date_6m,
                        end_date=end_date,
                        use_cache=use_cache,
                    )
                    for nickname, player_id in player_entries
                ]
            )
            if player_entries
            else []
        )
        stats_3m = {
            **self._derive_team_stats_from_players(players, "stats_3m"),
            **(stats_3m or {}),
        }
        stats_6m = {
            **self._derive_team_stats_from_players(players, "stats_6m"),
            **(stats_6m or {}),
        }

        rank = _parse_numeric(team_context.get("rank"))
        merged_map_stats = self._merge_map_stats(
            map_stats,
            team_context.get("map_overview"),
        )
        roster_stability_days = _parse_numeric(team_context.get("roster_stability_days"))
        if roster_stability_days is None:
            weeks_in_top_30 = _parse_numeric(team_context.get("weeks_in_top_30"))
            roster_stability_days = weeks_in_top_30 * 7 if weeks_in_top_30 is not None else 0
        return {
            "id": int(team_id),
            "name": _normalize_text(team_name),
            "world_rank": rank,
            "ranking_tier": self._derive_ranking_tier(rank),
            "coach": team_context.get("coach"),
            "roster_stability_days": roster_stability_days,
            "stats_3m": stats_3m,
            "stats_6m": stats_6m,
            "confirmed_lineup": bool(lineup_metadata.get("confirmed_lineup")),
            "lineup_detected": bool(lineup_metadata.get("lineup_detected")),
            "lineup_players": lineup_metadata.get("lineup_players") or [],
            "standins": lineup_metadata.get("standins") or [],
            "standin_count": int(lineup_metadata.get("standin_count") or 0),
            "coach_standin_count": int(
                lineup_metadata.get("coach_standin_count") or 0
            ),
            "lineup_overlap_count": int(
                lineup_metadata.get("lineup_overlap_count") or 0
            ),
            "players_3m": [
                {**player.get("context", {}), **player.get("stats_3m", {})}
                for player in players
            ],
            "players_6m": [
                {**player.get("context", {}), **player.get("stats_6m", {})}
                for player in players
            ],
            "recent_maps": team_context.get("recent_maps") or [],
            "map_stats": merged_map_stats,
        }

    def _team_lineup_selection(
        self,
        team_context: dict[str, Any],
        lineup_players: list[dict[str, Any]] | None,
        lineup_confirmed: bool,
    ) -> tuple[list[tuple[str, int]], dict[str, Any]]:
        roster = team_context.get("players") or {}
        coach_name = _normalize_text(team_context.get("coach"))
        coach_key = _normalize_lookup(coach_name)

        roster_entries: list[tuple[str, int]] = []
        roster_name_lookup: dict[str, tuple[str, int]] = {}
        roster_id_lookup: dict[int, str] = {}
        for nickname, player_id in roster.items():
            parsed_player_id = _as_int(player_id)
            normalized_nickname = _normalize_text(nickname)
            if parsed_player_id is None or not normalized_nickname:
                continue
            roster_entries.append((normalized_nickname, int(parsed_player_id)))
            roster_name_lookup[_normalize_lookup(normalized_nickname)] = (
                normalized_nickname,
                int(parsed_player_id),
            )
            roster_id_lookup[int(parsed_player_id)] = normalized_nickname

        selected_entries: list[tuple[str, int]] = []
        selected_ids: set[int] = set()
        normalized_lineup: list[dict[str, Any]] = []
        standins: list[dict[str, Any]] = []
        lineup_overlap_count = 0
        coach_standin_count = 0

        for player in lineup_players or []:
            if not isinstance(player, dict):
                continue
            parsed_player_id = _as_int(player.get("id"))
            raw_name = _normalize_text(player.get("name") or player.get("nickname"))
            roster_match: tuple[str, int] | None = None
            if parsed_player_id is not None and int(parsed_player_id) in roster_id_lookup:
                roster_name = roster_id_lookup[int(parsed_player_id)]
                roster_match = (roster_name, int(parsed_player_id))
            elif raw_name:
                roster_match = roster_name_lookup.get(_normalize_lookup(raw_name))

            player_name = roster_match[0] if roster_match is not None else raw_name
            player_id = (
                roster_match[1]
                if roster_match is not None
                else int(parsed_player_id)
                if parsed_player_id is not None
                else None
            )
            if player_id is None or not player_name:
                continue

            is_standin = roster_match is None
            is_coach_standin = bool(
                is_standin and coach_key and _normalize_lookup(player_name) == coach_key
            )
            if roster_match is not None:
                lineup_overlap_count += 1
            if is_standin:
                standins.append(
                    {
                        "id": int(player_id),
                        "name": player_name,
                        "is_coach": is_coach_standin,
                    }
                )
            if is_coach_standin:
                coach_standin_count += 1

            normalized_lineup.append(
                {
                    "id": int(player_id),
                    "name": player_name,
                    "is_standin": is_standin,
                    "is_coach_standin": is_coach_standin,
                }
            )
            if int(player_id) not in selected_ids:
                selected_entries.append((player_name, int(player_id)))
                selected_ids.add(int(player_id))

        for nickname, player_id in roster_entries:
            if player_id in selected_ids:
                continue
            selected_entries.append((nickname, player_id))
            selected_ids.add(player_id)
            if len(selected_entries) >= 5:
                break

        if not selected_entries:
            selected_entries = roster_entries[:5]

        return selected_entries[:5], {
            "confirmed_lineup": bool(lineup_confirmed and normalized_lineup),
            "lineup_detected": bool(normalized_lineup),
            "lineup_players": normalized_lineup,
            "standins": standins,
            "standin_count": len(standins),
            "coach_standin_count": coach_standin_count,
            "lineup_overlap_count": lineup_overlap_count,
        }

    async def _safe_team_stats_lookup(
        self,
        team_id: int,
        team_name: str,
        start_date: str,
        end_date: str,
        use_cache: bool,
    ) -> dict[str, Any]:
        try:
            return await self.get_team_stats(
                team_id=team_id,
                start_date=start_date,
                end_date=end_date,
                use_cache=use_cache,
            )
        except Exception as exc:
            if isinstance(exc, ValueError) and "Unable to locate team stats table" in str(
                exc
            ):
                LOGGER.debug(
                    "Falling back to player-derived team stats for %s (%s) between %s and %s: %s",
                    team_name,
                    team_id,
                    start_date,
                    end_date,
                    exc,
                )
            else:
                LOGGER.warning(
                    "Team stats lookup failed for %s (%s) between %s and %s: %s",
                    team_name,
                    team_id,
                    start_date,
                    end_date,
                    exc,
                )
            return {}

    async def _ensure_context(self) -> Any:
        if self._context is not None and self._browser is not None:
            try:
                if not hasattr(self._browser, "is_connected") or self._browser.is_connected():
                    return self._context
            except Exception:
                pass
        async with self._browser_lock:
            if self._context is not None and self._browser is not None:
                try:
                    if (
                        not hasattr(self._browser, "is_connected")
                        or self._browser.is_connected()
                    ):
                        return self._context
                except Exception:
                    pass
            self._context = None
            self._browser = None
            self._playwright = None
            _require_browser()
            if _CAMOUFOX_AVAILABLE:
                await self._launch_camoufox()
            else:
                await self._launch_playwright_firefox()
            return self._context

    async def _launch_camoufox(self) -> None:
        """Launch Camoufox — stealth Firefox with C-level fingerprint injection."""
        proxy = _browser_proxy_options()
        LOGGER.info(
            "Launching Camoufox (stealth Firefox) for HLTV scraping%s.",
            " with proxy" if proxy else "",
        )
        launch_options: dict[str, Any] = {
            "headless": True,
            # humanize=True adds subtle mouse/timing jitter to avoid bot patterns.
            "humanize": True,
            # os randomises the reported OS fingerprint across platforms.
            "os": ("windows", "macos", "linux"),
            # NOTE: block_images is intentionally omitted — Camoufox warns that
            # blocking images at this level triggers WAF detection on major sites.
            # Images are still blocked at the Playwright route level via
            # _route_handler, which intercepts at the network layer instead.
        }
        if proxy is not None:
            launch_options["proxy"] = proxy
            launch_options["geoip"] = True
        camoufox_instance = AsyncCamoufox(**launch_options)
        browser = await camoufox_instance.__aenter__()
        context = await browser.new_context(
            locale="en-US",
            timezone_id="Europe/Helsinki",
        )
        await context.route("**/*", self._route_handler)
        self._playwright = camoufox_instance
        self._browser = browser
        self._context = context

    async def _launch_playwright_firefox(self) -> None:
        """Fallback: plain Playwright Firefox (less stealth, may hit CF blocks)."""
        LOGGER.warning(
            "Camoufox not available — falling back to plain Playwright Firefox. "
            "Install camoufox for reliable Cloudflare bypass: "
            "pip install camoufox[geoip] && python -m camoufox fetch"
        )
        _require_browser()
        playwright = await async_playwright().start()
        launch_options: dict[str, Any] = {"headless": True}
        proxy = _browser_proxy_options()
        if proxy is not None:
            launch_options["proxy"] = proxy
        browser = await playwright.firefox.launch(**launch_options)
        context = await browser.new_context(
            locale="en-US",
            timezone_id="Europe/Helsinki",
            user_agent=PLAYWRIGHT_USER_AGENT,
        )
        await context.route("**/*", self._route_handler)
        self._playwright = playwright
        self._browser = browser
        self._context = context

    async def _route_handler(self, route: Any) -> None:
        if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
            await route.abort()
            return
        await route.continue_()

    async def _render(self, url: str, wait_selectors: tuple[str, ...] = ()) -> str:
        """Render a URL with Cloudflare-aware retry logic.

        On each attempt:
        1. Navigate and wait for the page to settle.
        2. Detect if the response is a CF challenge/block page.
        3. If blocked, wait with exponential back-off and retry, recreating the
           browser context on the final attempt to get a fresh fingerprint.
        """
        last_exc: Exception | None = None

        for attempt in range(1, _CF_MAX_RETRIES + 1):
            semaphore = self._page_semaphore
            acquired = False
            try:
                await asyncio.wait_for(
                    semaphore.acquire(),
                    timeout=PAGE_SEMAPHORE_ACQUIRE_TIMEOUT_SECONDS,
                )
                acquired = True
            except TimeoutError as exc:
                last_exc = exc
                LOGGER.error(
                    "Timed out after %ss waiting for the HLTV render slot for %s; "
                    "resetting browser state.",
                    PAGE_SEMAPHORE_ACQUIRE_TIMEOUT_SECONDS,
                    url,
                )
                await self._recover_stalled_browser_state()
                semaphore = self._page_semaphore
                await asyncio.wait_for(semaphore.acquire(), timeout=10)
                acquired = True
            try:
                page = None
                await self._polite_delay()
                try:
                    context = await self._ensure_context()
                    page = await context.new_page()
                    await page.goto(
                        url,
                        wait_until="domcontentloaded",
                        timeout=DEFAULT_NAVIGATION_TIMEOUT_MS,
                    )
                    await self._dismiss_banner(page)
                    try:
                        await page.wait_for_load_state(
                            "networkidle", timeout=NETWORK_IDLE_TIMEOUT_MS
                        )
                    except PlaywrightTimeoutError:
                        pass

                    if wait_selectors:
                        matched_selector = await self._wait_for_any_selector(
                            page, wait_selectors
                        )
                        if matched_selector is None:
                            LOGGER.debug(
                                "Timed out waiting for selectors %s on %s",
                                wait_selectors,
                                url,
                            )

                    await page.wait_for_timeout(POST_RENDER_WAIT_MS)
                    html = await page.content()

                    if _is_cloudflare_block(html):
                        delay = _CF_RETRY_BASE_DELAY * (2 ** (attempt - 1))
                        LOGGER.warning(
                            "Cloudflare block detected on attempt %d/%d for %s — "
                            "waiting %.0fs before retry.",
                            attempt,
                            _CF_MAX_RETRIES,
                            url,
                            delay,
                        )
                        last_exc = RuntimeError(
                            f"Cloudflare block on attempt {attempt} for {url}"
                        )
                        await self._close_with_timeout(page.close(), "page")
                        page = None
                        await asyncio.sleep(delay)

                        # On the last retry, recreate the browser context to get
                        # a fresh Camoufox fingerprint.
                        if attempt == _CF_MAX_RETRIES - 1:
                            await self._reset_context()

                        continue

                    return html

                except (PlaywrightError, PlaywrightTimeoutError) as exc:
                    last_exc = exc
                    LOGGER.warning(
                        "Playwright error on attempt %d/%d for %s: %s",
                        attempt,
                        _CF_MAX_RETRIES,
                        url,
                        exc,
                    )
                    if _is_closed_target_error(exc):
                        LOGGER.info(
                            "Browser context became invalid while fetching %s; recreating browser state.",
                            url,
                        )
                        await self.aclose()
                finally:
                    if page is not None:
                        await self._close_with_timeout(page.close(), "page")
            finally:
                if acquired:
                    semaphore.release()

        raise RuntimeError(
            f"Failed to fetch {url} after {_CF_MAX_RETRIES} attempts. "
            f"Last error: {last_exc}"
        )

    async def _reset_context(self) -> None:
        """Drop the current browser state so the next render launches fresh."""
        LOGGER.info("Resetting browser state to obtain a fresh fingerprint.")
        await self._recover_stalled_browser_state()

    async def _polite_delay(self) -> None:
        async with self._page_delay_lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            if self._last_page_started_at is not None:
                gap = random.uniform(2.0, 3.0)
                elapsed = now - self._last_page_started_at
                if elapsed < gap:
                    await asyncio.sleep(gap - elapsed)
                    now = loop.time()
            self._last_page_started_at = now

    async def _dismiss_banner(self, page: Any) -> None:
        for selector in (
            "button#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
            "button:has-text('Allow all')",
            "button:has-text('Accept')",
        ):
            try:
                locator = page.locator(selector).first
                if await locator.count():
                    await locator.click(timeout=1_000)
                    await page.wait_for_timeout(250)
                    return
            except PlaywrightError:
                continue

    async def _fetch_upcoming_matches(
        self, days: int, min_star_rating: int
    ) -> list[dict[str, Any]]:
        _require_bs4()
        html = await self._fetch_text(
            MATCHES_URL,
            wait_selectors=(
                "a.upcomingMatch",
                "a.match",
                ".upcomingMatchesSection",
                'a[href*="/matches/"]',
            ),
        )
        soup = BeautifulSoup(html, "html.parser")
        nodes = self._match_listing_nodes(soup)
        matches: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        seen_candidate_ids: set[int] = set()
        cutoff = _utcnow().timestamp() + max(days, 0) * 86_400
        now_ts = _utcnow().timestamp()
        today = _utcnow().date()
        cutoff_date = (_utcnow() + timedelta(days=max(days, 0))).date()
        for node in nodes:
            match_id = self._match_id(node)
            if match_id is None or match_id in seen_candidate_ids:
                continue
            context_node = self._listing_context_node(node)
            event_name = self._listing_event_name(context_node)
            star_rating = self._listing_star_rating(
                context_node, event_name=event_name
            )
            time_value, timestamp = self._extract_match_time(context_node)
            listing_day = self._listing_day(context_node)
            if timestamp is not None and not (now_ts <= timestamp <= cutoff):
                continue
            if timestamp is None:
                if listing_day is not None and not (today <= listing_day <= cutoff_date):
                    continue
            team_names = self._listing_team_names(context_node)
            team1_id, team2_id = self._match_team_ids(context_node)
            candidates.append(
                {
                    "match_id": match_id,
                    "date": None,
                    "time": time_value,
                    "team1": team_names[0] if len(team_names) >= 1 else None,
                    "team2": team_names[1] if len(team_names) >= 2 else None,
                    "team1_id": team1_id,
                    "team2_id": team2_id,
                    "best_of": _parse_numeric(node.get("maps"))
                    or _parse_numeric(context_node.get("maps"))
                    or self._best_of(context_node),
                    "star_rating": star_rating,
                    "event_name": event_name,
                    "source": "playwright_firefox",
                    "_timestamp": timestamp,
                    "match_start_ts_utc": _timestamp_iso_utc(timestamp),
                    "match_date_local": _match_date_local_iso(
                        timestamp=timestamp,
                        listing_day=listing_day,
                    ),
                }
            )
            seen_candidate_ids.add(match_id)

        for match in candidates:
            star_rating = _as_int(match.get("star_rating"))
            if star_rating is not None and star_rating < min_star_rating:
                continue
            if not match.get("team1") or not match.get("team2"):
                continue
            matches.append(match)
            self._remember_team_name(match.get("team1_id"), match.get("team1"))
            self._remember_team_name(match.get("team2_id"), match.get("team2"))
        matches.sort(
            key=lambda item: (
                item.get("_timestamp") is None,
                item.get("_timestamp") or float("inf"),
                item.get("match_id") or 0,
            )
        )
        for match in matches:
            match.pop("_timestamp", None)
        return matches

    async def _get_stats_table(
        self,
        entity: str,
        url: str,
        start_date: str,
        end_date: str,
        use_cache: bool,
    ) -> list[dict[str, Any]]:
        cache_key = f"{entity}_stats::{start_date}::{end_date}"
        if cache_key in self._stats_table_memory_cache:
            return self._stats_table_memory_cache[cache_key]
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            self._stats_table_memory_cache[cache_key] = cached
            return cached
        if cache_key in self._stats_table_inflight:
            return await self._stats_table_inflight[cache_key]

        task = asyncio.create_task(
            self._fetch_stats_table(entity, url, start_date, end_date)
        )
        self._stats_table_inflight[cache_key] = task
        try:
            rows = await task
        finally:
            self._stats_table_inflight.pop(cache_key, None)
        self._stats_table_memory_cache[cache_key] = rows
        self.cache.set(cache_key, rows)
        return rows

    async def _fetch_stats_table(
        self,
        entity: str,
        url: str,
        start_date: str,
        end_date: str,
    ) -> list[dict[str, Any]]:
        wait_selectors = ("table.stats-table", "tbody tr")
        if entity == "team":
            wait_selectors = wait_selectors + (
                'a[href*="/stats/teams/"]',
                'a[href*="/team/"]',
            )
        elif entity == "player":
            wait_selectors = wait_selectors + (
                'a[href*="/stats/players/"]',
                'a[href*="/player/"]',
            )
        html = await self._fetch_text(
            _build_url(url, startDate=start_date, endDate=end_date),
            wait_selectors=wait_selectors,
        )
        return self._parse_stats_table(html, entity)

    async def _get_recent_results(
        self,
        days: int,
        max_results: int,
        use_cache: bool,
    ) -> list[dict[str, Any]]:
        cache_key = f"results::{days}::{max_results}"
        if use_cache and (cached := self.cache.get(cache_key)) is not None:
            return cached
        start_date = (_utcnow() - timedelta(days=days)).date().isoformat()
        end_date = _utcnow().date().isoformat()
        results: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for offset in range(0, max_results, RESULTS_PAGE_SIZE):
            html = await self._fetch_text(
                _build_url(
                    RESULTS_URL, startDate=start_date, endDate=end_date, offset=offset
                ),
                wait_selectors=(
                    ".results-holder",
                    ".result-con",
                    'a[href*="/matches/"]',
                ),
            )
            page_results = self._parse_results_page(html)
            if not page_results:
                break
            added = 0
            for item in page_results:
                match_id = _as_int(item.get("match_id"))
                if match_id is None or match_id in seen_ids:
                    continue
                seen_ids.add(match_id)
                results.append(item)
                added += 1
                if len(results) >= max_results:
                    break
            if (
                len(results) >= max_results
                or added == 0
                or len(page_results) < RESULTS_PAGE_SIZE
            ):
                break
        self.cache.set(cache_key, results)
        return results

    async def _get_match_result_from_csapi(
        self, match_id: int | str
    ) -> dict[str, Any] | None:
        parsed_match_id = _as_int(match_id)
        if parsed_match_id is None:
            return None
        cache_key = f"csapi_match_result::{parsed_match_id}"
        if cached := self.cache.get(cache_key):
            return cached

        url = f"{CSAPI_BASE_URL}/matches/{parsed_match_id}"
        try:
            payload = await self._fetch_json_http(url)
        except Exception as exc:
            LOGGER.debug("CSAPI match lookup failed for %s: %s", parsed_match_id, exc)
            payload = await self._fetch_json_http(f"{CSAPI_BASE_URL}/matches?limit=250")
            if isinstance(payload, list):
                payload = next(
                    (
                        item
                        for item in payload
                        if isinstance(item, dict)
                        and _as_int(item.get("id")) == parsed_match_id
                    ),
                    None,
                )
        result = self._parse_csapi_match_result(payload)
        if result is not None:
            self.cache.set(cache_key, result)
        return result

    async def _fetch_json_http(self, url: str) -> Any:
        text = await self._fetch_text_http(url)
        return json.loads(text)

    @staticmethod
    def _parse_csapi_match_result(payload: Any) -> dict[str, Any] | None:
        if not isinstance(payload, dict):
            return None
        team1 = payload.get("team1") or {}
        team2 = payload.get("team2") or {}
        if not isinstance(team1, dict) or not isinstance(team2, dict):
            return None
        score1 = _as_int(team1.get("score"))
        score2 = _as_int(team2.get("score"))
        team1_name = _normalize_text(team1.get("name"))
        team2_name = _normalize_text(team2.get("name"))
        match_id = _as_int(payload.get("id"))
        if match_id is None or not team1_name or not team2_name:
            return None
        if score1 is None or score2 is None or score1 == score2:
            return None
        return {
            "match_id": match_id,
            "team1": team1_name,
            "team2": team2_name,
            "score1": score1,
            "score2": score2,
            "event_name": payload.get("event"),
            "date": payload.get("date"),
            "source": "csapi",
        }

    async def _build_player_bundle(
        self,
        player_id: int,
        nickname: str,
        start_date_3m: str,
        start_date_6m: str,
        end_date: str,
        use_cache: bool,
    ) -> dict[str, Any]:
        context = await self.get_player_context(
            player_id=player_id, nickname=nickname, use_cache=use_cache
        )
        stats_3m, stats_6m = await asyncio.gather(
            self._safe_player_stats_lookup(
                player_id, nickname, start_date_3m, end_date, use_cache
            ),
            self._safe_player_stats_lookup(
                player_id, nickname, start_date_6m, end_date, use_cache
            ),
        )
        return {
            "id": player_id,
            "nickname": nickname,
            "context": context,
            "stats_3m": stats_3m,
            "stats_6m": stats_6m,
        }

    async def _safe_player_stats_lookup(
        self,
        player_id: int,
        nickname: str,
        start_date: str,
        end_date: str,
        use_cache: bool,
    ) -> dict[str, Any]:
        try:
            return await self.get_player_stats(
                player_id=player_id,
                start_date=start_date,
                end_date=end_date,
                use_cache=use_cache,
                nickname=nickname,
            )
        except Exception as exc:
            warning_key = (
                f"player_stats::{player_id}::{type(exc).__name__}::{str(exc)}"
            )
            if warning_key not in self._lookup_warning_keys:
                self._lookup_warning_keys.add(warning_key)
                LOGGER.warning(
                    "Player stats lookup failed for %s (%s) between %s and %s: %s",
                    nickname,
                    player_id,
                    start_date,
                    end_date,
                    exc,
                )
            return {}

    @staticmethod
    def _player_wait_selectors() -> tuple[str, ...]:
        return (
            "text=Rating 3.0",
            "text=Rating 2.1",
            "text=Rating 2.0",
            "text=Rating 1.0",
            "text=Maps played",
            "text=Complete statistics for",
            'a[href*="/stats/players/"]',
            'a[href*="/player/"]',
        )

    @staticmethod
    def _team_map_wait_selectors() -> tuple[str, ...]:
        return (
            "text=Map overview",
            "text=Map breakdown",
            "text=Wins / draws / losses",
            "text=Win rate",
            "text=All stats for",
        )

    @staticmethod
    def _metric_from_lines(
        lines: list[str],
        label: str,
        direction: str = "after",
        max_distance: int = 4,
    ) -> float | int | None:
        lowered_label = label.lower()
        for index, line in enumerate(lines):
            lowered_line = line.lower()
            if lowered_label not in lowered_line:
                continue
            suffix = line[lowered_line.find(lowered_label) + len(label) :].strip()
            inline_match = re.search(r"[-+]?\d+(?:\.\d+)?", suffix)
            if inline_match is not None:
                inline_value = _parse_numeric(inline_match.group(0))
                if isinstance(inline_value, (int, float)):
                    return inline_value
            if direction not in {"after", "before"}:
                continue
            step = 1 if direction == "after" else -1
            for distance in range(1, max_distance + 1):
                candidate_index = index + step * distance
                if not (0 <= candidate_index < len(lines)):
                    break
                candidate = lines[candidate_index]
                numeric_match = re.search(r"[-+]?\d+(?:\.\d+)?", candidate)
                if numeric_match is None:
                    continue
                value = _parse_numeric(numeric_match.group(0))
                if isinstance(value, (int, float)):
                    return value
        return None

    @staticmethod
    def _empty_player_stats_payload(
        player_id: int,
        nickname: str,
    ) -> dict[str, Any]:
        return {
            "id": int(player_id),
            "name": _normalize_text(nickname),
            "maps_played": 0,
            "rating": 0.0,
            "rating_2_0": 0.0,
            "rating_2_1": 0.0,
            "rating_3_0": 0.0,
            "impact": 0.0,
            "impact_rating": 0.0,
            "adr": 0.0,
            "kpr": 0.0,
            "kills_per_round": 0.0,
            "dpr": 0.0,
            "deaths_per_round": 0.0,
            "k_d": 0.0,
            "k_d_ratio": 0.0,
            "kd": 0.0,
            "hs_pct": 0.0,
            "headshot_pct": 0.0,
            "clutch_win_pct": 0.0,
            "opening_success": 0.0,
            "opening_duel_win_pct": 0.0,
            "opening_kill_win_pct": 0.0,
            "utility_damage": 0.0,
            "utility_damage_per_round": 0.0,
            "udpr": 0.0,
            "kills": 0,
        }

    @staticmethod
    def _looks_like_empty_player_stats_page(
        page_text: str,
        payload: dict[str, Any],
    ) -> bool:
        lowered = page_text.lower()
        maps_played = _parse_numeric(payload.get("maps_played"))
        if maps_played == 0:
            return True
        if "no statistics available" in lowered or "no stats available" in lowered:
            return True
        if "maps played 0" in lowered:
            return True
        if "total kills 0" in lowered and (
            "kills / round 0.00" in lowered
            or "kills per round 0.00" in lowered
            or "deaths / round 0.00" in lowered
            or "deaths per round 0.00" in lowered
        ):
            return True
        return False

    def _parse_player_stats_page(
        self,
        html: str,
        player_id: int,
        nickname: str,
    ) -> dict[str, Any]:
        _require_bs4()
        soup = BeautifulSoup(html, "html.parser")
        raw_lines = soup.get_text("\n", strip=True).splitlines()
        lines = [_normalize_text(line) for line in raw_lines if _normalize_text(line)]
        page_text = _normalize_text(soup.get_text(" ", strip=True))

        def search(*patterns: str) -> float | int | None:
            for pattern in patterns:
                match = re.search(pattern, page_text, flags=re.IGNORECASE)
                if match is None:
                    continue
                value = _parse_numeric(match.group(1))
                if isinstance(value, (int, float)):
                    return value
            return None

        payload: dict[str, Any] = {
            "id": int(player_id),
            "name": _normalize_text(nickname),
            "rating": search(
                r"([0-9]+(?:\.[0-9]+)?)\s+Rating 1\.0",
                r"Rating 1\.0\s*([0-9]+(?:\.[0-9]+)?)",
                r"([0-9]+(?:\.[0-9]+)?)\s+Rating 2\.0",
                r"Rating 2\.0\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Rating 1.0", direction="before")
            or self._metric_from_lines(lines, "Rating 1.0")
            or self._metric_from_lines(lines, "Rating 2.0", direction="before")
            or self._metric_from_lines(lines, "Rating 2.0"),
            "rating_2_0": search(
                r"([0-9]+(?:\.[0-9]+)?)\s+Rating 2\.0",
                r"Rating 2\.0\s*([0-9]+(?:\.[0-9]+)?)",
                r"Featured ratings Rating 2\.0\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Featured ratings Rating 2.0")
            or self._metric_from_lines(lines, "Rating 2.0", direction="before")
            or self._metric_from_lines(lines, "Rating 2.0"),
            "rating_2_1": search(
                r"([0-9]+(?:\.[0-9]+)?)\s+Rating 2\.1",
                r"Rating 2\.1\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Rating 2.1", direction="before")
            or self._metric_from_lines(lines, "Rating 2.1"),
            "rating_3_0": search(
                r"([0-9]+(?:\.[0-9]+)?)\s+Rating 3\.0",
                r"Rating 3\.0\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Rating 3.0", direction="before")
            or self._metric_from_lines(lines, "Rating 3.0"),
            "impact": search(
                r"Impact rating\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Impact rating")
            or self._metric_from_lines(lines, "Impact rating", direction="before"),
            "impact_rating": search(
                r"Impact rating\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Impact rating")
            or self._metric_from_lines(lines, "Impact rating", direction="before"),
            "kast": search(
                r"([0-9]+(?:\.[0-9]+)?)%\s+KAST",
                r"KAST\s*([0-9]+(?:\.[0-9]+)?)%",
            )
            or self._metric_from_lines(lines, "KAST", direction="before")
            or self._metric_from_lines(lines, "KAST"),
            "adr": search(
                r"Damage\s*/\s*Round\s*([0-9]+(?:\.[0-9]+)?)",
                r"Damage per round\s*([0-9]+(?:\.[0-9]+)?)",
                r"ADR\s*([0-9]+(?:\.[0-9]+)?)",
                r"([0-9]+(?:\.[0-9]+)?)\s+ADR",
            )
            or self._metric_from_lines(lines, "Damage / Round")
            or self._metric_from_lines(lines, "Damage per round")
            or self._metric_from_lines(lines, "ADR")
            or self._metric_from_lines(lines, "ADR"),
            "kpr": search(
                r"Kills\s*/\s*round\s*([0-9]+(?:\.[0-9]+)?)",
                r"Kills per round\s*([0-9]+(?:\.[0-9]+)?)",
                r"KPR\s*([0-9]+(?:\.[0-9]+)?)",
                r"([0-9]+(?:\.[0-9]+)?)\s+KPR",
            )
            or self._metric_from_lines(lines, "Kills / round")
            or self._metric_from_lines(lines, "Kills per round")
            or self._metric_from_lines(lines, "KPR")
            or self._metric_from_lines(lines, "KPR"),
            "kills_per_round": search(
                r"Kills\s*/\s*round\s*([0-9]+(?:\.[0-9]+)?)",
                r"Kills per round\s*([0-9]+(?:\.[0-9]+)?)",
                r"KPR\s*([0-9]+(?:\.[0-9]+)?)",
                r"([0-9]+(?:\.[0-9]+)?)\s+KPR",
            )
            or self._metric_from_lines(lines, "Kills / round")
            or self._metric_from_lines(lines, "Kills per round")
            or self._metric_from_lines(lines, "KPR")
            or self._metric_from_lines(lines, "KPR"),
            "dpr": search(
                r"Deaths\s*/\s*round\s*([0-9]+(?:\.[0-9]+)?)",
                r"Deaths per round\s*([0-9]+(?:\.[0-9]+)?)",
                r"DPR\s*([0-9]+(?:\.[0-9]+)?)",
                r"([0-9]+(?:\.[0-9]+)?)\s+DPR",
            )
            or self._metric_from_lines(lines, "Deaths / round")
            or self._metric_from_lines(lines, "Deaths per round")
            or self._metric_from_lines(lines, "DPR")
            or self._metric_from_lines(lines, "DPR"),
            "deaths_per_round": search(
                r"Deaths\s*/\s*round\s*([0-9]+(?:\.[0-9]+)?)",
                r"Deaths per round\s*([0-9]+(?:\.[0-9]+)?)",
                r"DPR\s*([0-9]+(?:\.[0-9]+)?)",
                r"([0-9]+(?:\.[0-9]+)?)\s+DPR",
            )
            or self._metric_from_lines(lines, "Deaths / round")
            or self._metric_from_lines(lines, "Deaths per round")
            or self._metric_from_lines(lines, "DPR")
            or self._metric_from_lines(lines, "DPR"),
            "k_d": search(
                r"K/D Ratio\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "K/D Ratio"),
            "k_d_ratio": search(
                r"K/D Ratio\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "K/D Ratio"),
            "kd": search(
                r"K/D Ratio\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "K/D Ratio"),
            "kills": search(
                r"Total kills\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Total kills"),
            "maps_played": search(
                r"Maps played\s*([0-9]+(?:\.[0-9]+)?)",
                r"statistics\s*\(\s*Past\s+\d+\s+months[^0-9]*(\d+)\s+maps",
            )
            or self._metric_from_lines(lines, "Maps played"),
            "hs_pct": search(
                r"Headshot %\s*([0-9]+(?:\.[0-9]+)?)%",
                r"([0-9]+(?:\.[0-9]+)?)%\s+Headshot %",
            )
            or self._metric_from_lines(lines, "Headshot %"),
            "headshot_pct": search(
                r"Headshot %\s*([0-9]+(?:\.[0-9]+)?)%",
                r"([0-9]+(?:\.[0-9]+)?)%\s+Headshot %",
            )
            or self._metric_from_lines(lines, "Headshot %"),
            "clutch_win_pct": search(
                r"1on1 win percentage\s*([0-9]+(?:\.[0-9]+)?)%",
                r"([0-9]+(?:\.[0-9]+)?)%\s+1on1 win percentage",
            )
            or self._metric_from_lines(lines, "1on1 win percentage"),
            "opening_success": search(
                r"Opening success\s*([0-9]+(?:\.[0-9]+)?)%",
                r"([0-9]+(?:\.[0-9]+)?)%\s+Opening success",
            )
            or self._metric_from_lines(lines, "Opening success"),
            "opening_duel_win_pct": search(
                r"Opening success\s*([0-9]+(?:\.[0-9]+)?)%",
                r"([0-9]+(?:\.[0-9]+)?)%\s+Opening success",
            )
            or self._metric_from_lines(lines, "Opening success"),
            "opening_kill_win_pct": search(
                r"Win% after opening kill\s*([0-9]+(?:\.[0-9]+)?)%",
                r"([0-9]+(?:\.[0-9]+)?)%\s+Win% after opening kill",
            )
            or self._metric_from_lines(lines, "Win% after opening kill"),
            "utility_damage": search(
                r"Grenade dmg\s*/\s*Round\s*([0-9]+(?:\.[0-9]+)?)",
                r"Utility damage per round\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Grenade dmg / Round")
            or self._metric_from_lines(lines, "Utility damage per round"),
            "utility_damage_per_round": search(
                r"Grenade dmg\s*/\s*Round\s*([0-9]+(?:\.[0-9]+)?)",
                r"Utility damage per round\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Grenade dmg / Round")
            or self._metric_from_lines(lines, "Utility damage per round"),
            "udpr": search(
                r"Grenade dmg\s*/\s*Round\s*([0-9]+(?:\.[0-9]+)?)",
                r"Utility damage per round\s*([0-9]+(?:\.[0-9]+)?)",
            )
            or self._metric_from_lines(lines, "Grenade dmg / Round")
            or self._metric_from_lines(lines, "Utility damage per round"),
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        if "rating" not in payload:
            fallback_rating = next(
                (
                    payload.get(key)
                    for key in ("rating_3_0", "rating_2_1", "rating_2_0")
                    if payload.get(key) is not None
                ),
                None,
            )
            if fallback_rating is not None:
                payload["rating"] = fallback_rating
        if self._looks_like_empty_player_stats_page(page_text, payload):
            return self._empty_player_stats_payload(player_id, nickname)
        if not any(
            key in payload
            for key in (
                "rating",
                "rating_3_0",
                "rating_2_1",
                "rating_2_0",
                "adr",
                "kpr",
                "impact",
                "hs_pct",
            )
        ):
            raise ValueError(
                f"Unable to parse player stats page for {nickname} ({player_id})"
            )
        return payload

    @staticmethod
    def _derive_team_stats_from_players(
        players: list[dict[str, Any]],
        stats_key: str,
    ) -> dict[str, Any]:
        stat_rows = [
            player.get(stats_key)
            for player in players
            if isinstance(player, dict) and isinstance(player.get(stats_key), dict)
        ]
        if not stat_rows:
            return {}

        def average(*keys: str) -> float | None:
            values: list[float] = []
            for row in stat_rows:
                for key in keys:
                    value = _parse_numeric(row.get(key))
                    if isinstance(value, (int, float)):
                        values.append(float(value))
                        break
            if not values:
                return None
            return round(sum(values) / len(values), 4)

        rating = average("rating_3_0", "rating_2_1", "rating_2_0", "rating")
        adr = average("adr", "average_damage_per_round")
        kpr = average("kpr", "kills_per_round")
        dpr = average("dpr", "deaths_per_round")
        kd_ratio = round(kpr / dpr, 4) if isinstance(kpr, float) and isinstance(dpr, float) and dpr > 0 else average("k_d", "k_d_ratio", "kd")
        opening = average("opening_duel_win_pct", "opening_success")
        opening_kill_win_pct = average("opening_kill_win_pct")
        utility_damage = average(
            "utility_damage",
            "utility_damage_per_round",
            "grenade_damage_per_round",
            "udpr",
        )

        derived = {
            "rating": rating,
            "rating_3_0": rating,
            "rating_2_0": rating,
            "adr": adr,
            "k_d": kd_ratio,
            "k_d_ratio": kd_ratio,
            "kd": kd_ratio,
            "opening_duel_win_pct": opening,
            "opening_kill_win_pct": opening_kill_win_pct or opening,
            "opening_duels_won_pct": opening,
            "utility_damage": utility_damage,
            "utility_damage_per_round": utility_damage,
            "udpr": utility_damage,
        }
        return {key: value for key, value in derived.items() if value is not None}

    async def _wait_for_any_selector(
        self,
        page: Any,
        wait_selectors: tuple[str, ...],
    ) -> str | None:
        async def wait_one(selector: str) -> str | None:
            try:
                await page.wait_for_selector(
                    selector,
                    state="attached",
                    timeout=SELECTOR_WAIT_TIMEOUT_MS,
                )
            except PlaywrightTimeoutError:
                return None
            return selector

        tasks = [asyncio.create_task(wait_one(selector)) for selector in wait_selectors]
        try:
            for completed in asyncio.as_completed(
                tasks, timeout=max(1.0, SELECTOR_WAIT_TIMEOUT_MS / 1000 + 1.0)
            ):
                result = await completed
                if result is not None:
                    return result
        except asyncio.TimeoutError:
            return None
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        return None

    async def _fetch_text_http(
        self,
        url: str,
        expected_markers: tuple[str, ...] = (),
    ) -> str:
        async with self._http_semaphore:
            return await asyncio.to_thread(
                self._fetch_text_http_sync,
                url,
                expected_markers,
            )

    def _fetch_text_http_sync(
        self,
        url: str,
        expected_markers: tuple[str, ...] = (),
    ) -> str:
        request = Request(
            url,
            headers={
                "User-Agent": PLAYWRIGHT_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
                "Referer": HLTV_BASE_URL,
            },
        )
        try:
            with urlopen(request, timeout=HTTP_FETCH_TIMEOUT_SECONDS) as response:
                raw = response.read()
                content_encoding = _normalize_text(
                    response.headers.get("Content-Encoding")
                ).lower()
                charset = response.headers.get_content_charset() or "utf-8"
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"HTTP fetch failed for {url}: {exc}") from exc

        if content_encoding == "gzip":
            raw = gzip.decompress(raw)

        html = raw.decode(charset, errors="replace")
        if _is_cloudflare_block(html):
            raise RuntimeError(f"HTTP fetch got blocked content for {url}")
        if expected_markers:
            lowered = html.lower()
            if not any(marker.lower() in lowered for marker in expected_markers):
                raise RuntimeError(f"HTTP fetch returned unexpected content for {url}")
        return html

    async def _fetch_text(self, url: str, wait_selectors: tuple[str, ...] = ()) -> str:
        return await self._render(url=url, wait_selectors=wait_selectors)

    def _match_id(self, node: Any) -> int | None:
        match_id = _extract_id_from_href(node.get("href"), "match")
        if match_id is not None:
            return match_id
        for link in node.select('a[href*="/matches/"]'):
            match_id = _extract_id_from_href(link.get("href"), "match")
            if match_id is not None:
                return match_id
        return None

    def _listing_context_node(self, node: Any) -> Any:
        target_match_id = self._match_id(node)
        if target_match_id is None:
            return node
        best = node
        current = node
        for _ in range(5):
            parent = getattr(current, "parent", None)
            if parent is None or not hasattr(parent, "select"):
                break
            text = _normalize_text(parent.get_text(" ", strip=True))
            if not text or len(text) > 320:
                break
            if re.search(r"\b20\d{2}-\d{2}-\d{2}\b", text):
                break
            match_ids = {
                _extract_id_from_href(link.get("href"), "match")
                for link in parent.select('a[href*="/matches/"]')
            }
            match_ids.discard(None)
            if match_ids != {target_match_id}:
                break
            best = parent
            current = parent
        return best

    def _listing_day(self, node: Any) -> date | None:
        # First scan local ancestor text blocks; this is robust for grouped
        # match cards where day headers are within the same section container.
        current = node
        for _ in range(4):
            if current is None or not hasattr(current, "get_text"):
                break
            text = _normalize_text(current.get_text(" ", strip=True))
            if text:
                match = _LISTING_DAY_PATTERN.search(text)
                if match is not None:
                    try:
                        return date.fromisoformat(match.group(1))
                    except ValueError:
                        return None
            current = getattr(current, "parent", None)

        # Fallback: walk previous elements with a wider cap.
        for index, value in enumerate(node.previous_elements):
            if index >= 4000:
                break
            text = _normalize_text(value)
            if not text:
                continue
            match = _LISTING_DAY_PATTERN.search(text)
            if match is not None:
                try:
                    return date.fromisoformat(match.group(1))
                except ValueError:
                    return None
        return None

    def _match_listing_nodes(self, soup: Any) -> list[Any]:
        preferred = soup.select("a.upcomingMatch, a.match, a.match-row")
        if preferred:
            return preferred
        nodes: list[Any] = []
        seen_match_ids: set[int] = set()
        for node in soup.select('a[href*="/matches/"]'):
            match_id = _extract_id_from_href(node.get("href"), "match")
            if match_id is None or match_id in seen_match_ids:
                continue
            text = _normalize_text(node.get_text(" ", strip=True))
            classes = " ".join(node.get("class", [])).lower()
            if (
                node.select_one(".matchTime")
                or "match" in classes
                or re.search(r"\bbo\s*\d+\b", text, re.IGNORECASE)
            ):
                nodes.append(node)
                seen_match_ids.add(match_id)
        return nodes

    def _extract_match_time(self, node: Any) -> tuple[str | None, float | None]:
        time_node = node.select_one(".matchTime")
        raw_value = None
        if time_node is not None:
            raw_value = time_node.get("data-unix") or time_node.get("data-timestamp")
        raw_value = raw_value or node.get("data-unix") or node.get("data-timestamp")
        if raw_value:
            return str(raw_value), _coerce_unix_timestamp(raw_value)
        if time_node is not None:
            text = _normalize_text(time_node.get_text(" ", strip=True))
            if text:
                return text, None
        text = self._first_text(node, (".time", ".matchTime", ".countdown"))
        if text:
            return text, None
        raw_text = _normalize_text(node.get_text(" ", strip=True))
        match = re.search(r"\b(\d{1,2}:\d{2})\b", raw_text)
        if match is not None:
            return match.group(1), None
        return None, None

    def _listing_event_name(self, node: Any) -> str:
        event_name = self._first_text(
            node, (".matchEventName", ".matchEvent", ".event-name", ".eventName")
        )
        if event_name:
            return event_name
        event_link = node.select_one('a[href*="/events/"]')
        if event_link is not None:
            return _normalize_text(event_link.get_text(" ", strip=True))
        text_fragments = self._filtered_text_fragments(node)
        if text_fragments:
            return text_fragments[0]
        return ""

    def _listing_team_names(self, node: Any) -> list[str]:
        names = self._unique_texts(
            node,
            (
                ".matchTeamName",
                ".matchTeam",
                ".match-team",
                ".team",
                "[class*='teamName']",
            ),
        )
        if len(names) >= 2:
            return names[:2]
        names = self._team_names_from_links(node)
        if len(names) >= 2:
            return names[:2]
        event_name = _normalize_lookup(self._listing_event_name(node))
        label_names = [
            name
            for name in self._unique_labels(
                node,
                (
                    "[class*='team'] img",
                    "img[class*='team']",
                    "[class*='team'][title]",
                    "[class*='team'][aria-label]",
                ),
            )
            if name.lower() not in {"logo", "match", "stats", "vod"}
            and _normalize_lookup(name) != event_name
        ]
        if len(label_names) >= 2:
            return label_names[:2]

        filtered: list[str] = []
        for fragment in self._filtered_text_fragments(node):
            if event_name and _normalize_lookup(fragment) == event_name:
                continue
            if fragment.lower() in {"match", "stats", "vod"}:
                continue
            split_names = self._split_listing_team_fragment(fragment)
            if len(split_names) >= 2:
                return split_names[:2]
            if self._looks_like_stage_label(fragment):
                continue
            if fragment not in filtered:
                filtered.append(fragment)
        return filtered[-2:] if len(filtered) >= 2 else filtered

    def _listing_star_rating(self, node: Any, event_name: Any) -> int | None:
        explicit_rating = _extract_star_rating(node)
        if explicit_rating:
            return explicit_rating
        if not _normalize_text(event_name):
            return None
        event_tier = _classify_event_tier_name(event_name)
        if event_tier == 1:
            return 5
        if event_tier == 2:
            return 3
        return 1

    async def _enrich_upcoming_match(
        self, candidate: dict[str, Any]
    ) -> dict[str, Any] | None:
        match_id = candidate.get("match_id")
        if not match_id:
            return None
        try:
            html = await self._fetch_text(
                self._match_detail_url(int(match_id)),
                wait_selectors=('a[href*="/team/"]', 'a[href*="/events/"]'),
            )
            detail = self._parse_match_detail(html=html, candidate=candidate)
        except Exception as exc:
            LOGGER.warning(
                "Upcoming match detail fetch failed for %s: %s", match_id, exc
            )
            detail = dict(candidate)

        star_rating = _as_int(detail.get("star_rating")) or _as_int(
            candidate.get("star_rating")
        )
        if not star_rating:
            star_rating = self._infer_match_star_rating(
                rank1=detail.get("team1_rank"),
                rank2=detail.get("team2_rank"),
                event_name=detail.get("event_name"),
            )

        merged = {
            **candidate,
            **{key: value for key, value in detail.items() if value is not None},
            "star_rating": star_rating or 0,
            "source": "playwright_firefox",
        }
        return merged

    @staticmethod
    def _match_detail_url(match_id: int) -> str:
        return f"{MATCH_PAGE_URL}/{int(match_id)}/match"

    def _parse_match_detail(
        self, html: str, candidate: dict[str, Any]
    ) -> dict[str, Any]:
        _require_bs4()
        soup = BeautifulSoup(html, "html.parser")
        raw_text = soup.get_text("\n", strip=True)
        page_text = _normalize_text(soup.get_text(" ", strip=True))
        teams = self._match_page_teams(soup)
        rank_values = [
            int(value)
            for value in re.findall(
                r"world rank:\s*#?\s*(\d+)", page_text, flags=re.IGNORECASE
            )
        ]
        event_name = self._first_text(
            soup,
            (
                ".timeAndEvent .event a",
                ".event a",
                ".event-name",
                ".matchEventName",
            ),
        )
        if not event_name:
            event_link = soup.select_one('a[href*="/events/"]')
            if event_link is not None:
                event_name = _normalize_text(event_link.get_text(" ", strip=True))

        best_of = self._search_numeric(
            page_text,
            (
                r"best of\s*([0-9]+)",
                r"\bbo\s*([0-9]+)\b",
            ),
        )
        time_value = candidate.get("time")
        parsed_timestamp = _coerce_unix_timestamp(candidate.get("_timestamp"))
        if not time_value:
            time_node = soup.select_one("[data-unix], .time")
            if time_node is not None:
                raw_time_value = (
                    time_node.get("data-unix") or time_node.get("data-timestamp")
                )
                if raw_time_value:
                    parsed_timestamp = _coerce_unix_timestamp(raw_time_value)
                    time_value = raw_time_value
                else:
                    time_value = _normalize_text(time_node.get_text(" ", strip=True))
        if parsed_timestamp is None:
            parsed_timestamp = _coerce_unix_timestamp(time_value)

        match: dict[str, Any] = {
            "match_id": candidate.get("match_id"),
            "date": None,
            "time": time_value,
            "best_of": best_of or candidate.get("best_of"),
            "event_name": event_name or candidate.get("event_name"),
            "source": "playwright_firefox",
            "match_start_ts_utc": _timestamp_iso_utc(parsed_timestamp)
            or candidate.get("match_start_ts_utc"),
            "match_date_local": _match_date_local_iso(timestamp=parsed_timestamp)
            or candidate.get("match_date_local"),
        }
        projected_maps = self._match_page_projected_maps(
            soup=soup,
            raw_text=raw_text,
            best_of=_as_int(best_of or candidate.get("best_of")),
        )
        lineups = self._match_page_lineups(soup)
        if projected_maps:
            match["veto_maps"] = projected_maps
        if len(teams) >= 1:
            match["team1"] = teams[0]["name"]
            match["team1_id"] = teams[0]["id"]
        if len(teams) >= 2:
            match["team2"] = teams[1]["name"]
            match["team2_id"] = teams[1]["id"]
        if len(rank_values) >= 1:
            match["team1_rank"] = rank_values[0]
        if len(rank_values) >= 2:
            match["team2_rank"] = rank_values[1]
        if lineups:
            lineup_by_team = self._match_lineups_by_team(teams=teams, lineups=lineups)
            for index, team in enumerate(teams[:2], start=1):
                lineup = lineup_by_team.get(int(team["id"])) or []
                if lineup:
                    match[f"team{index}_lineup"] = lineup
                    match[f"team{index}_lineup_confirmed"] = len(lineup) >= 5
        rating_container = (
            soup.select_one(".matchRating")
            or soup.select_one(".stars")
            or soup.select_one(".timeAndEvent")
        )
        explicit_rating = (
            _extract_star_rating(rating_container)
            if rating_container is not None
            else 0
        )
        if explicit_rating:
            match["star_rating"] = explicit_rating
        return match

    def _match_page_projected_maps(
        self, soup: Any, raw_text: str, best_of: int | None
    ) -> list[str]:
        seen: set[str] = set()
        projected: list[str] = []

        for selector in (
            ".mapname",
            ".map-name",
            ".mapholder .mapname",
            ".pick-a-map",
        ):
            for node in soup.select(selector):
                map_name = _map_key(node.get_text(" ", strip=True))
                if map_name and map_name not in seen:
                    projected.append(map_name)
                    seen.add(map_name)

        if projected:
            if best_of:
                return projected[:best_of]
            return projected

        pattern = re.compile(
            r"\b("
            + "|".join(re.escape(name) for name in _MAP_NAME_ALIASES)
            + r")\b.*?\b(picked|left over|leftover|decider|remaining)\b"
            r"|\b(picked|left over|leftover|decider|remaining)\b.*?\b("
            + "|".join(re.escape(name) for name in _MAP_NAME_ALIASES)
            + r")\b",
            flags=re.IGNORECASE,
        )
        for line in raw_text.splitlines():
            normalized_line = _normalize_text(line)
            if not normalized_line:
                continue
            match = pattern.search(normalized_line)
            if not match:
                continue
            map_name = _map_key(match.group(1) or match.group(4))
            if map_name and map_name not in seen:
                projected.append(map_name)
                seen.add(map_name)

        if best_of:
            return projected[:best_of]
        return projected

    def _match_page_lineups(self, soup: Any) -> list[dict[str, Any]]:
        marker = soup.find(
            string=lambda value: _normalize_text(value).lower() == "lineups"
        )
        if marker is None:
            return []

        stop_markers = (
            "top player in match",
            "head to head",
            "past matches",
            "match stats",
            "streams",
            "odds",
            "betting analytics",
            "veto data",
        )
        team_sections: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None

        for element in marker.next_elements:
            if element is marker:
                continue
            if isinstance(element, str):
                text = _normalize_text(element).lower()
                if text and any(stop in text for stop in stop_markers):
                    break
                continue
            if getattr(element, "name", None) != "a":
                continue
            href = element.get("href") or ""
            if "/team/" in href:
                team_id = _extract_id_from_href(href, "team")
                team_name = _normalize_text(element.get_text(" ", strip=True))
                if team_id is None or not team_name:
                    continue
                existing = next(
                    (section for section in team_sections if section["id"] == int(team_id)),
                    None,
                )
                if existing is None:
                    existing = {"id": int(team_id), "name": team_name, "players": []}
                    team_sections.append(existing)
                current = existing
                continue
            if "/player/" in href and current is not None:
                player_id = _extract_id_from_href(href, "player")
                nickname = _normalize_text(element.get_text(" ", strip=True))
                if player_id is None or not nickname:
                    continue
                if any(player["id"] == int(player_id) for player in current["players"]):
                    continue
                current["players"].append({"id": int(player_id), "name": nickname})
                if len(current["players"]) >= 5 and len(team_sections) >= 2:
                    if all(len(section["players"]) >= 5 for section in team_sections[:2]):
                        break

        return [section for section in team_sections if section.get("players")]

    def _match_lineups_by_team(
        self, teams: list[dict[str, Any]], lineups: list[dict[str, Any]]
    ) -> dict[int, list[dict[str, Any]]]:
        by_team: dict[int, list[dict[str, Any]]] = {}
        unmatched = list(lineups)

        for team in teams[:2]:
            team_id = _as_int(team.get("id"))
            if team_id is None:
                continue
            exact = next((lineup for lineup in unmatched if lineup["id"] == team_id), None)
            if exact is not None:
                by_team[team_id] = exact.get("players") or []
                unmatched.remove(exact)
                continue
            team_key = _normalize_lookup(team.get("name"))
            fuzzy = next(
                (
                    lineup
                    for lineup in unmatched
                    if _normalize_lookup(lineup.get("name")) == team_key
                ),
                None,
            )
            if fuzzy is not None:
                by_team[team_id] = fuzzy.get("players") or []
                unmatched.remove(fuzzy)

        if len(by_team) < min(2, len(teams)) and len(unmatched) >= 1:
            remaining_team_ids = [
                int(team["id"])
                for team in teams[:2]
                if _as_int(team.get("id")) is not None and int(team["id"]) not in by_team
            ]
            for team_id, lineup in zip(remaining_team_ids, unmatched, strict=False):
                by_team[team_id] = lineup.get("players") or []

        return by_team

    def _match_page_teams(self, soup: Any) -> list[dict[str, Any]]:
        selectors = (
            ".team1-gradient a[href*='/team/']",
            ".team2-gradient a[href*='/team/']",
            ".team a[href*='/team/']",
            ".teamsBox a[href*='/team/']",
            ".teamName a[href*='/team/']",
            "a[href*='/team/']",
        )
        for selector in selectors:
            teams: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            for link in soup.select(selector):
                team_id = _extract_id_from_href(link.get("href"), "team")
                team_name = _normalize_text(link.get_text(" ", strip=True))
                if team_id is None or not team_name or team_id in seen_ids:
                    continue
                teams.append({"id": team_id, "name": team_name})
                seen_ids.add(team_id)
                if len(teams) >= 2:
                    return teams
        return []

    def _infer_match_star_rating(self, rank1: Any, rank2: Any, event_name: Any) -> int:
        ranks = [int(rank) for rank in (rank1, rank2) if isinstance(rank, (int, float))]
        event_text = _normalize_text(event_name).lower()
        if any(keyword in event_text for keyword in PREMIER_EVENT_KEYWORDS):
            if len(ranks) == 2 and max(ranks) <= 30:
                return 5
            return 4
        if len(ranks) < 2:
            return 0
        best_rank = min(ranks)
        worst_rank = max(ranks)
        if best_rank <= 5 and worst_rank <= 15:
            return 5
        if best_rank <= 10 and worst_rank <= 25:
            return 4
        if best_rank <= 20 and worst_rank <= 40:
            return 3
        if best_rank <= 30 and worst_rank <= 60:
            return 3
        if best_rank <= 50 and worst_rank <= 80:
            return 2
        return 1

    def _filtered_text_fragments(self, node: Any) -> list[str]:
        fragments: list[str] = []
        for value in node.stripped_strings:
            text = _normalize_text(value)
            if not text:
                continue
            text = re.sub(
                r"^\d{1,2}:\d{2}\s*(?:(?:bo|best of)\s*\d+)?\s*",
                "",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(
                r"^(?:bo|best of)\s*\d+\s*",
                "",
                text,
                flags=re.IGNORECASE,
            )
            text = _normalize_text(text)
            if not text:
                continue
            lowered = text.lower()
            if re.fullmatch(r"\d{1,2}:\d{2}", text):
                continue
            if re.fullmatch(r"(bo|best of)\s*\d+", lowered):
                continue
            if re.fullmatch(r"\d+(\.\d+)?", text):
                continue
            fragments.append(text)
        return fragments

    def _parse_map_stats_table(self, html: str) -> dict[str, dict[str, Any]]:
        """Parse HLTV team map stats page into {map_name: {win_pct, wins, total}} dict."""
        _require_bs4()
        soup = BeautifulSoup(html, "html.parser")
        table = soup.select_one("table.stats-table") or soup.select_one("table")
        if table is None:
            return self._parse_team_map_stats_summary_page(html)

        headers = [
            self._normalize_header(node.get_text(" ", strip=True))
            for node in table.select("thead th")
        ]

        result: dict[str, dict[str, Any]] = {}
        for row in table.select("tbody tr"):
            cells = row.find_all("td")
            if not cells:
                continue

            row_data: dict[str, Any] = {}
            for index, cell in enumerate(cells):
                key = headers[index] if index < len(headers) else f"col_{index}"
                row_data[key] = _parse_numeric(
                    cell.get("data-sort") or cell.get_text(" ", strip=True)
                )

            # Map name is typically in the first cell or a dedicated "map" column
            map_name_raw = None
            first_cell_text = _normalize_text(
                cells[0].get_text(" ", strip=True)
            ).lower()
            for candidate_key in ("map", "name", headers[0] if headers else ""):
                val = row_data.get(candidate_key)
                if val is not None and str(val).strip():
                    map_name_raw = str(val).strip().lower()
                    break
            map_name_raw = map_name_raw or first_cell_text
            if not map_name_raw:
                continue

            # Strip "de_" prefix (HLTV sometimes includes it)
            map_name = re.sub(r"^de_", "", map_name_raw).strip()
            if not map_name or map_name in ("total", "all", "overall"):
                continue

            # Win percentage — HLTV shows it as a % value (e.g. 62.5)
            win_pct: float | None = None
            for key in (
                "win_pct",
                "win_rate",
                "percentage",
                "win_percentage",
                "pct",
                "win_",
            ):
                val = row_data.get(key)
                if isinstance(val, (int, float)):
                    win_pct = float(val)
                    if win_pct > 1.0:
                        win_pct /= 100.0
                    break
            # Try to detect a % column by its position (often the last numeric column)
            if win_pct is None:
                for val in reversed(list(row_data.values())):
                    if isinstance(val, (int, float)) and 0.0 <= float(val) <= 100.0:
                        win_pct = float(val) / 100.0 if float(val) > 1.0 else float(val)
                        break

            wins: int = 0
            for key in ("wins", "win", "w", "maps_won"):
                val = row_data.get(key)
                if isinstance(val, (int, float)):
                    wins = int(val)
                    break
            if wins == 0:
                for key, val in row_data.items():
                    if "draw" in key or "loss" in key:
                        continue
                    if isinstance(val, str):
                        match = re.search(r"(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", val)
                        if match is not None:
                            wins = int(match.group(1))
                            break

            total: int = 0
            for key in ("total", "played", "maps_played", "maps"):
                val = row_data.get(key)
                if isinstance(val, (int, float)):
                    total = int(val)
                    break
            if total == 0:
                for val in row_data.values():
                    if isinstance(val, str):
                        match = re.search(r"(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", val)
                        if match is not None:
                            total = sum(int(group) for group in match.groups())
                            break
            if total == 0 and wins > 0 and win_pct and win_pct > 0:
                total = round(wins / win_pct)

            if win_pct is None and total > 0:
                win_pct = wins / total

            result[map_name] = {
                "win_pct": round(win_pct or 0.0, 4),
                "wins": wins,
                "total": total,
            }

        return result

    def _parse_team_map_stats_summary_page(self, html: str) -> dict[str, dict[str, Any]]:
        _require_bs4()
        soup = BeautifulSoup(html, "html.parser")
        lines = soup.get_text("\n", strip=True).splitlines()
        lines = [_normalize_text(line) for line in lines if _normalize_text(line)]
        map_positions = [
            (index, _map_key(line))
            for index, line in enumerate(lines)
            if _map_key(line) in CS2_MAPS
        ]
        result: dict[str, dict[str, Any]] = {}

        for pos, (index, map_name) in enumerate(map_positions):
            if map_name is None or map_name in result:
                continue
            next_index = len(lines)
            for candidate_index, candidate_name in map_positions[pos + 1 :]:
                if candidate_name and candidate_index > index:
                    next_index = candidate_index
                    break
            section_lines = lines[index:next_index]
            section_text = " ".join(section_lines)
            lowered_section = section_text.lower()
            if "wins / draws / losses" not in lowered_section and "win rate" not in lowered_section:
                continue

            stats: dict[str, Any] = {}
            wdl_match = re.search(
                r"wins\s*/\s*draws\s*/\s*losses\s+(\d+)\s*/\s*(\d+)\s*/\s*(\d+)",
                lowered_section,
                flags=re.IGNORECASE,
            )
            if wdl_match is not None:
                wins = int(wdl_match.group(1))
                draws = int(wdl_match.group(2))
                losses = int(wdl_match.group(3))
                stats["wins"] = wins
                stats["draws"] = draws
                stats["losses"] = losses
                stats["total"] = wins + draws + losses
                stats["games_played"] = stats["total"]

            metric_patterns: tuple[tuple[str, str, bool], ...] = (
                ("win_pct", r"win rate\s+([0-9]+(?:\.[0-9]+)?)%", True),
                ("pick_pct", r"pick %\s*([0-9]+(?:\.[0-9]+)?)%", True),
                ("ban_pct", r"ban %\s*([0-9]+(?:\.[0-9]+)?)%", True),
                (
                    "first_kill_round_win_pct",
                    r"after getting first kill\s+([0-9]+(?:\.[0-9]+)?)%",
                    True,
                ),
                (
                    "first_death_round_win_pct",
                    r"after receiving first death\s+([0-9]+(?:\.[0-9]+)?)%",
                    True,
                ),
                ("total_rounds", r"total rounds\s+([0-9]+)", False),
            )
            for key, pattern, is_pct in metric_patterns:
                match = re.search(pattern, lowered_section, flags=re.IGNORECASE)
                if match is None:
                    continue
                value = _parse_numeric(match.group(1))
                if not isinstance(value, (int, float)):
                    continue
                parsed = float(value)
                stats[key] = round(parsed / 100.0, 4) if is_pct else int(parsed)

            if "win_pct" not in stats and stats.get("total") and stats.get("wins") is not None:
                stats["win_pct"] = round(stats["wins"] / stats["total"], 4)
            if stats:
                result[map_name] = stats

        return result

    @staticmethod
    def _merge_map_stats(
        base_stats: dict[str, Any] | None, extra_stats: dict[str, Any] | None
    ) -> dict[str, dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        for source in (base_stats or {}, extra_stats or {}):
            if not isinstance(source, dict):
                continue
            for raw_name, stats in source.items():
                map_name = _map_key(raw_name)
                if map_name is None or not isinstance(stats, dict):
                    continue
                merged.setdefault(map_name, {}).update(stats)
        return merged

    def _parse_stats_table(self, html: str, entity: str) -> list[dict[str, Any]]:
        _require_bs4()
        soup = BeautifulSoup(html, "html.parser")
        table = self._stats_table_node(soup, entity)
        if table is None:
            fallback_rows = self._parse_stats_summary_rows(soup, entity)
            if fallback_rows:
                return fallback_rows
            raise ValueError(f"Unable to locate {entity} stats table on HLTV page")
        headers = [
            self._normalize_header(node.get_text(" ", strip=True))
            for node in table.select("thead th")
        ]
        if not headers:
            headers = [
                f"column_{index}"
                for index, _ in enumerate(table.select("tbody tr:first-of-type td"))
            ]
        rows: list[dict[str, Any]] = []
        for row in table.select("tbody tr"):
            parsed_row: dict[str, Any] = {}
            for index, cell in enumerate(row.find_all("td")):
                key = headers[index] if index < len(headers) else f"column_{index}"
                parsed_row[key] = _parse_numeric(
                    cell.get("data-sort") or cell.get_text(" ", strip=True)
                )
            link = row.select_one(
                'a[href*="/stats/teams/"], a[href*="/team/"], '
                'a[href*="/stats/players/"], a[href*="/player/"]'
            )
            if link is None:
                continue
            parsed_row["id"] = (
                _extract_id_from_href(link.get("href"), "team")
                if entity == "team"
                else _extract_id_from_href(link.get("href"), "player")
            )
            parsed_row["name"] = _normalize_text(link.get_text(" ", strip=True))
            parsed_row["entity_type"] = entity
            rows.append(parsed_row)
        return rows

    def _parse_stats_summary_rows(self, soup: Any, entity: str) -> list[dict[str, Any]]:
        if entity != "team":
            return []
        rows: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for link in soup.select('a[href*="/stats/teams/"], a[href*="/team/"]'):
            team_id = _extract_id_from_href(link.get("href"), "team")
            team_name = _normalize_text(link.get_text(" ", strip=True))
            if team_id is None or not team_name or team_id in seen_ids:
                continue
            row_node = self._stats_summary_row_node(link, entity=entity)
            if row_node is None:
                continue
            metrics = self._parse_team_stats_summary_metrics(
                row_text=_normalize_text(row_node.get_text(" ", strip=True)),
                team_name=team_name,
            )
            if not metrics:
                continue
            rows.append(
                {
                    "id": team_id,
                    "name": team_name,
                    "entity_type": entity,
                    **metrics,
                }
            )
            seen_ids.add(team_id)
        return rows

    def _stats_summary_row_node(self, link: Any, entity: str) -> Any | None:
        current = link
        pattern = (
            r"\d+\s+[+-]\d+\s+\d+(?:\.\d+)?\s+\d+(?:\.\d+)?$"
            if entity == "team"
            else r"\d+\s+\d+(?:\.\d+)?$"
        )
        link_selector = (
            'a[href*="/stats/teams/"], a[href*="/team/"]'
            if entity == "team"
            else 'a[href*="/stats/players/"], a[href*="/player/"]'
        )
        for _ in range(6):
            parent = getattr(current, "parent", None)
            if parent is None or not hasattr(parent, "select"):
                break
            text = _normalize_text(parent.get_text(" ", strip=True))
            if not text:
                break
            if len(text) <= 200 and re.search(pattern, text):
                link_count = len(parent.select(link_selector))
                if 1 <= link_count <= 2:
                    return parent
            current = parent
        return None

    @staticmethod
    def _parse_team_stats_summary_metrics(
        row_text: str,
        team_name: str,
    ) -> dict[str, Any]:
        match = re.search(
            r"(?P<maps>\d+)\s+(?P<kd_diff>[+-]\d+)\s+(?P<kd>\d+(?:\.\d+)?)\s+(?P<rating>\d+(?:\.\d+)?)$",
            row_text,
        )
        if match is None:
            return {}
        maps_played = int(match.group("maps"))
        kd_diff = int(match.group("kd_diff"))
        kd_ratio = float(match.group("kd"))
        rating = float(match.group("rating"))
        return {
            "name": team_name,
            "maps": maps_played,
            "maps_played": maps_played,
            "k_d_diff": kd_diff,
            "kd_diff": kd_diff,
            "k_d": kd_ratio,
            "k_d_ratio": kd_ratio,
            "kd": kd_ratio,
            "rating": rating,
            "rating_1_0": rating,
        }

    def _parse_results_page(self, html: str) -> list[dict[str, Any]]:
        _require_bs4()
        soup = BeautifulSoup(html, "html.parser")
        results: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for anchor in soup.select('a[href*="/matches/"]'):
            node = anchor.select_one(".result-con") or anchor
            match_id = _extract_id_from_href(anchor.get("href"), "match")
            if match_id is None or match_id in seen_ids:
                continue
            team_names = self._unique_texts(
                node, (".team", ".result-team", ".team1", ".team2")
            )
            scores = self._score_values(node)
            if len(team_names) < 2 or len(scores) < 2:
                continue
            results.append(
                {
                    "match_id": match_id,
                    "team1": team_names[0],
                    "team2": team_names[1],
                    "score1": scores[0],
                    "score2": scores[1],
                    "rating": _extract_star_rating(node),
                    "event_name": self._first_text(
                        node, (".event-name", ".event", ".eventName", ".result-event")
                    ),
                }
            )
            seen_ids.add(match_id)
        return results

    def _parse_team_context(
        self, html: str, team_id: int, team_name: str
    ) -> dict[str, Any]:
        _require_bs4()
        soup = BeautifulSoup(html, "html.parser")
        raw_text = soup.get_text("\n", strip=True)
        page_text = _normalize_text(soup.get_text(" ", strip=True))
        title = self._first_text(
            soup, (".profile-team-name", "h1", ".team-name")
        ) or _normalize_text(team_name)
        players, coach = self._team_roster(soup)
        recent_maps = self._team_recent_results(raw_text=raw_text, team_name=title)
        roster_stability_days = self._team_roster_stability_days(raw_text=raw_text)
        payload = {
            "id": int(team_id),
            "title": title,
            "rank": self._team_rank(soup, page_text),
            "players": players,
            "coach": coach,
            "recent_maps": recent_maps,
            "roster_stability_days": roster_stability_days,
            "map_overview": self._team_page_map_overview(raw_text=raw_text),
            "age": self._search_numeric(
                page_text, (r"average player age\s*([0-9]+(?:\.[0-9]+)?)",)
            ),
            "weeks_in_top_30": self._search_numeric(
                page_text,
                (r"weeks in top 30\s*([0-9]+)", r"([0-9]+)\s*weeks in top 30"),
            ),
            "last_trophy": None,
            "total_trophies": None,
        }
        return payload

    def _team_recent_results(
        self, raw_text: str, team_name: str
    ) -> list[dict[str, Any]]:
        lines = [_normalize_text(line) for line in raw_text.splitlines()]
        lines = [line for line in lines if line]
        anchor_index = next(
            (
                index
                for index, line in enumerate(lines)
                if "last 5 matches" in line.lower()
                and (
                    _normalize_lookup(team_name) in _normalize_lookup(line)
                    or "'" in line
                )
            ),
            None,
        )
        if anchor_index is None:
            return []

        results: list[dict[str, Any]] = []
        for line in lines[anchor_index + 1 : anchor_index + 40]:
            lowered = line.lower()
            if any(
                stop in lowered
                for stop in ("current win streak", "map win statistics", "veto data")
            ):
                break
            if lowered in {"won", "lost", "draw"}:
                results.append(
                    {
                        "result": (
                            "win" if lowered == "won" else "loss" if lowered == "lost" else "draw"
                        )
                    }
                )
                continue
            if " won " in f" {lowered} ":
                results.append({"result": "win"})
            elif " lost " in f" {lowered} ":
                results.append({"result": "loss"})
            elif " draw " in f" {lowered} ":
                results.append({"result": "draw"})
            if len(results) >= 10:
                break
        return results[:10]

    @staticmethod
    def _team_roster_stability_days(raw_text: str) -> int | None:
        day_values = [
            int(value)
            for value in re.findall(r"(\d{1,4})\s+Days in team\b", raw_text)
            if value.isdigit()
        ]
        return min(day_values) if day_values else None

    def _team_page_map_overview(self, raw_text: str) -> dict[str, dict[str, Any]]:
        lines = [_normalize_text(line) for line in raw_text.splitlines()]
        lines = [line for line in lines if line]
        map_positions = [
            (index, _map_key(line))
            for index, line in enumerate(lines)
            if _map_key(line) in CS2_MAPS and "stats history on" not in line.lower()
        ]
        result: dict[str, dict[str, Any]] = {}

        for pos, (index, map_name) in enumerate(map_positions):
            if map_name is None or map_name in result:
                continue
            next_index = len(lines)
            for candidate_index, candidate_name in map_positions[pos + 1 :]:
                if candidate_name and candidate_index > index:
                    next_index = candidate_index
                    break
            section_lines = lines[index : min(next_index, index + 40)]
            section_text = " ".join(section_lines)
            if "veto data" not in section_text.lower() and "general stats" not in section_text.lower():
                continue

            stats: dict[str, Any] = {}
            first_percent = next(
                (
                    _parse_pct_value(line)
                    for line in section_lines[1:6]
                    if _parse_pct_value(line) is not None
                ),
                None,
            )
            if first_percent is not None:
                stats["win_pct"] = round(first_percent, 4)

            patterns: tuple[tuple[str, str, bool], ...] = (
                ("pick_pct", r"picks?\s+([0-9]+(?:\.[0-9]+)?)%\s+of\s+([0-9]+)", True),
                ("ban_pct", r"bans?\s+([0-9]+(?:\.[0-9]+)?)%\s+of\s+([0-9]+)", True),
                (
                    "first_kill_round_win_pct",
                    r"after getting first kill\s+([0-9]+(?:\.[0-9]+)?)%",
                    True,
                ),
                (
                    "first_death_round_win_pct",
                    r"after getting first death\s+([0-9]+(?:\.[0-9]+)?)%",
                    True,
                ),
                ("pistol_round_win_pct", r"pistolround win%\s+([0-9]+(?:\.[0-9]+)?)%", True),
            )
            lowered_section = section_text.lower()
            for key, pattern, is_pct in patterns:
                match = re.search(pattern, lowered_section, flags=re.IGNORECASE)
                if not match:
                    continue
                value = _parse_numeric(match.group(1))
                if isinstance(value, (int, float)):
                    parsed = float(value)
                    stats[key] = round(parsed / 100.0, 4) if is_pct else parsed
                if key in {"pick_pct", "ban_pct"} and len(match.groups()) >= 2:
                    count = _parse_numeric(match.group(2))
                    if isinstance(count, (int, float)):
                        stats[f"{key.replace('_pct', '')}_count"] = int(count)

            if stats:
                result[map_name] = stats
        return result

    def _stats_table_node(self, soup: Any, entity: str) -> Any | None:
        link_selector = (
            'a[href*="/stats/teams/"], a[href*="/team/"]'
            if entity == "team"
            else 'a[href*="/stats/players/"], a[href*="/player/"]'
        )
        for table in soup.select("table"):
            if table.select_one("tbody tr") and table.select_one(link_selector):
                return table
        return soup.select_one("table.stats-table")

    def _team_roster(self, soup: Any) -> tuple[dict[str, int], str | None]:
        players: dict[str, int] = {}
        coach: str | None = None
        nodes = soup.select(
            "table.players-table tr, .players-table tr, .playersBox .player-holder, .bodyshot-team"
        )
        if not nodes:
            nodes = list(soup.select('a[href*="/player/"]'))
        for node in nodes:
            link = (
                node.select_one('a[href*="/player/"]')
                if hasattr(node, "select_one")
                else node
            )
            if link is None:
                continue
            player_id = _extract_id_from_href(link.get("href"), "player")
            nickname = _normalize_text(link.get_text(" ", strip=True))
            nickname = nickname or _normalize_text(
                link.get("title") or link.get("aria-label") or link.get("alt")
            )
            if player_id is None or not nickname:
                continue
            if "coach" in _normalize_lookup(node.get_text(" ", strip=True)):
                coach = coach or nickname
                continue
            if nickname not in players:
                players[nickname] = player_id
            if len(players) >= 5:
                break
        return players, coach

    def _team_rank(self, soup: Any, page_text: str) -> Any:
        for selector in (
            ".profile-team-stat .right",
            ".profile-team-stat .value",
            ".teamRanking",
            ".world-ranking",
            "[class*='rank']",
            "[class*='ranking']",
        ):
            for node in soup.select(selector):
                match = re.search(
                    r"#\s*(\d+)", _normalize_text(node.get_text(" ", strip=True))
                )
                if match:
                    return int(match.group(1))
        return self._search_numeric(
            page_text, (r"world ranking\s*#?\s*(\d+)", r"ranking\s*#?\s*(\d+)")
        )

    def _team_names_from_links(self, node: Any) -> list[str]:
        names: list[str] = []
        for link in node.select('a[href*="/team/"]'):
            name = _normalize_text(link.get_text(" ", strip=True))
            if name and name not in names:
                names.append(name)
            if len(names) >= 2:
                break
        return names

    def _match_team_ids(self, node: Any) -> tuple[int | None, int | None]:
        team1_id = _as_int(node.get("team1") or node.get("data-team1-id"))
        team2_id = _as_int(node.get("team2") or node.get("data-team2-id"))
        if team1_id is not None and team2_id is not None:
            return team1_id, team2_id
        ids: list[int] = []
        for link in node.select('a[href*="/team/"]'):
            team_id = _extract_id_from_href(link.get("href"), "team")
            if team_id is None or team_id in ids:
                continue
            ids.append(team_id)
            if len(ids) >= 2:
                break
        return ids[0] if len(ids) > 0 else None, ids[1] if len(ids) > 1 else None

    def _best_of(self, node: Any) -> Any:
        text = self._first_text(node, (".matchMeta", ".matchInfoEmpty", ".bestOf"))
        match = re.search(r"\bbo\s*(\d+)\b", text, flags=re.IGNORECASE)
        if match is None:
            match = re.search(r"\bbest\s*of\s*(\d+)\b", text, flags=re.IGNORECASE)
        return int(match.group(1)) if match else None

    def _score_values(self, node: Any) -> list[Any]:
        scores: list[Any] = []
        for selector in (
            ".result-score span",
            ".score span",
            ".team-score",
            ".resultScore span",
        ):
            for score_node in node.select(selector):
                numeric = _parse_numeric(score_node.get_text(" ", strip=True))
                if numeric is not None:
                    scores.append(numeric)
            if len(scores) >= 2:
                return scores[:2]
        combined = self._first_text(node, (".result-score", ".score", ".resultScore"))
        scores.extend([_parse_numeric(value) for value in re.findall(r"\d+", combined)])
        return [value for value in scores if value is not None][:2]

    @staticmethod
    def _first_text(container: Any, selectors: tuple[str, ...]) -> str:
        for selector in selectors:
            node = container.select_one(selector)
            if node is None:
                continue
            text = _normalize_text(node.get_text(" ", strip=True))
            if text:
                return text
            attr_text = _normalize_text(
                node.get("title") or node.get("alt") or node.get("aria-label")
            )
            if attr_text:
                return attr_text
        return ""

    @staticmethod
    def _unique_texts(container: Any, selectors: tuple[str, ...]) -> list[str]:
        values: list[str] = []
        seen: set[str] = set()
        for selector in selectors:
            for node in container.select(selector):
                text = _normalize_text(node.get_text(" ", strip=True))
                if text and text not in seen:
                    values.append(text)
                    seen.add(text)
        return values

    @staticmethod
    def _unique_labels(container: Any, selectors: tuple[str, ...]) -> list[str]:
        values: list[str] = []
        seen: set[str] = set()
        for selector in selectors:
            for node in container.select(selector):
                text = _normalize_text(
                    node.get("title")
                    or node.get("alt")
                    or node.get("aria-label")
                    or node.get_text(" ", strip=True)
                )
                if text and text not in seen:
                    values.append(text)
                    seen.add(text)
        return values

    @staticmethod
    def _looks_like_stage_label(text: str) -> bool:
        lowered = _normalize_text(text).lower()
        return any(marker in lowered for marker in _LISTING_STAGE_MARKERS)

    @classmethod
    def _team_name_side_score(cls, tokens: list[str]) -> int:
        if not tokens:
            return -999
        lowered = [token.lower() for token in tokens]
        score = 3
        if lowered[-1] in _LOWERCASE_NAME_CONNECTORS:
            score -= 4
        if lowered[0] in _LOWERCASE_NAME_CONNECTORS and lowered[0] not in {
            "las",
            "los",
            "the",
        }:
            score -= 3
        if len(tokens) == 1 and re.search(r"[0-9]|[A-Z]{2,}|[a-z][A-Z]", tokens[0]):
            score += 2
        if lowered[0] in {"las", "los", "the"} and len(tokens) >= 2:
            score += max(1, len(tokens) - 1)
        if any(token in _TEAM_NAME_SUFFIX_HINTS for token in lowered):
            score += 1
        if any(token in _LOWERCASE_NAME_CONNECTORS for token in lowered[1:-1]):
            score += 1
        if len(tokens) > 4:
            score -= len(tokens) - 4
        return score

    @classmethod
    def _split_listing_team_fragment(cls, fragment: str) -> list[str]:
        cleaned = _normalize_text(fragment)
        if not cleaned or cls._looks_like_stage_label(cleaned):
            return []
        versus = re.split(r"\b(?:vs\.?|versus|v)\b", cleaned, maxsplit=1, flags=re.I)
        if len(versus) == 2:
            left = _normalize_text(versus[0])
            right = _normalize_text(versus[1])
            if left and right:
                return [left, right]
        tokens = cleaned.split()
        if len(tokens) < 2:
            return []
        best_parts: list[str] = []
        best_score = -999
        for index in range(1, len(tokens)):
            left_tokens = tokens[:index]
            right_tokens = tokens[index:]
            score = (
                cls._team_name_side_score(left_tokens)
                + cls._team_name_side_score(right_tokens)
                - abs(len(left_tokens) - len(right_tokens))
            )
            if score > best_score:
                best_score = score
                best_parts = [
                    _normalize_text(" ".join(left_tokens)),
                    _normalize_text(" ".join(right_tokens)),
                ]
        return best_parts if len(best_parts) == 2 else []

    @staticmethod
    def _search_numeric(text: str, patterns: tuple[str, ...]) -> Any:
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return _parse_numeric(match.group(1))
        return None

    @staticmethod
    def _normalize_header(header: str) -> str:
        cleaned = header.lower().replace("%", "_pct").replace("/", "_per_")
        cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
        return cleaned.strip("_")

    def _remember_team_name(self, team_id: Any, team_name: Any) -> None:
        parsed_team_id = _as_int(team_id)
        normalized_name = _normalize_text(team_name)
        if parsed_team_id is not None and normalized_name:
            self._team_name_lookup[parsed_team_id] = normalized_name

    def _seed_player_contexts(
        self, team_id: int, team_name: str, players: dict[str, Any]
    ) -> None:
        for nickname, player_id in (players or {}).items():
            parsed_player_id = _as_int(player_id)
            if parsed_player_id is None:
                continue
            self._player_context_seeds[parsed_player_id] = {
                "nickname": _normalize_text(nickname),
                "team": _normalize_text(team_name),
                "team_id": int(team_id),
            }

    def _resolve_team_display_name(self, team: int | str | dict[str, Any]) -> str:
        if isinstance(team, dict):
            return _normalize_text(
                team.get("name") or team.get("team") or team.get("title")
            )
        if isinstance(team, int):
            return _normalize_text(self._team_name_lookup.get(int(team)))
        return _normalize_text(team)

    @staticmethod
    def _default_team_context(team_id: int, team_name: str) -> dict[str, Any]:
        return {
            "id": int(team_id),
            "title": _normalize_text(team_name),
            "rank": None,
            "players": {},
            "coach": None,
            "age": None,
            "weeks_in_top_30": None,
            "last_trophy": None,
            "total_trophies": None,
        }

    @staticmethod
    def _default_player_context(player_id: int, nickname: str) -> dict[str, Any]:
        return {
            "id": int(player_id),
            "nickname": _normalize_text(nickname),
            "team": None,
            "team_id": None,
            "rating": None,
            "kpr": None,
            "hs_pct": None,
        }

    @staticmethod
    def _empty_h2h(team1_name: str, team2_name: str) -> dict[str, Any]:
        return {
            "team1": team1_name,
            "team2": team2_name,
            "matches_played": 0,
            "team1_wins": 0,
            "team2_wins": 0,
            "team1_win_pct": 0.0,
            "team2_win_pct": 0.0,
            "recent_matches": [],
        }

    @staticmethod
    def _derive_ranking_tier(rank: Any) -> int:
        numeric_rank = _parse_numeric(rank)
        if numeric_rank is None:
            return 4
        if numeric_rank <= 5:
            return 1
        if numeric_rank <= 10:
            return 2
        if numeric_rank <= 20:
            return 3
        return 4


_DEFAULT_FETCHER: HLTVDataFetcher | None = None


def get_fetcher() -> HLTVDataFetcher:
    global _DEFAULT_FETCHER
    if _DEFAULT_FETCHER is None:
        _DEFAULT_FETCHER = HLTVDataFetcher()
    return _DEFAULT_FETCHER


async def get_upcoming_matches(
    days: int = 3,
    min_star_rating: int = MIN_EVENT_STAR_RATING,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    if pandascore_is_configured():
        try:
            matches = await get_pandascore_upcoming_matches(days=days)
            if matches:
                return matches
            LOGGER.warning(
                "PandaScore returned no upcoming matches; falling back to HLTV."
            )
        except Exception as exc:
            LOGGER.warning("PandaScore upcoming match fetch failed: %s", exc)

    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_upcoming_matches(
            days=days, min_star_rating=min_star_rating, use_cache=use_cache
        )
    )


async def get_match_detail(
    match_id: int,
    candidate: dict[str, Any] | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_match_detail(
            match_id=match_id,
            candidate=candidate,
            use_cache=use_cache,
        )
    )


async def get_team_stats(
    team_id: int,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
) -> dict[str, Any]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_team_stats(
            team_id=team_id,
            start_date=start_date,
            end_date=end_date,
            use_cache=use_cache,
        )
    )


async def get_player_stats(
    player_id: int,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
    nickname: str | None = None,
) -> dict[str, Any]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_player_stats(
            player_id=player_id,
            start_date=start_date,
            end_date=end_date,
            use_cache=use_cache,
            nickname=nickname,
        )
    )


async def get_h2h(
    team1: int | str | dict[str, Any],
    team2: int | str | dict[str, Any],
    days: int = 180,
    max_results: int = 200,
    use_cache: bool = True,
) -> dict[str, Any]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_h2h(
            team1=team1,
            team2=team2,
            days=days,
            max_results=max_results,
            use_cache=use_cache,
        )
    )


async def get_recent_results(
    days: int = 1,
    max_results: int = 200,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_recent_results(
            days=days, max_results=max_results, use_cache=use_cache
        )
    )


async def get_match_result(match_id: int | str) -> dict[str, Any] | None:
    if pandascore_is_configured():
        try:
            result = await get_pandascore_match_result(match_id=match_id)
            if result is not None:
                return result
        except Exception as exc:
            LOGGER.debug("PandaScore match result lookup failed for %s: %s", match_id, exc)

    fetcher = get_fetcher()
    return await fetcher.run_managed(fetcher.get_match_result(match_id=match_id))


async def get_team_context(
    team_id: int,
    team_name: str,
    use_cache: bool = True,
) -> dict[str, Any]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_team_context(
            team_id=team_id, team_name=team_name, use_cache=use_cache
        )
    )


async def get_player_context(
    player_id: int,
    nickname: str,
    use_cache: bool = True,
) -> dict[str, Any]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_player_context(
            player_id=player_id, nickname=nickname, use_cache=use_cache
        )
    )


async def get_team_map_stats(
    team_id: int,
    team_name: str,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
) -> dict[str, dict[str, Any]]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.get_team_map_stats(
            team_id=team_id,
            team_name=team_name,
            start_date=start_date,
            end_date=end_date,
            use_cache=use_cache,
        )
    )


async def build_team_bundle(
    team_id: int,
    team_name: str,
    start_date_3m: str,
    start_date_6m: str,
    end_date: str,
    lineup_players: list[dict[str, Any]] | None = None,
    lineup_confirmed: bool = False,
    use_cache: bool = True,
) -> dict[str, Any]:
    fetcher = get_fetcher()
    return await fetcher.run_managed(
        fetcher.build_team_bundle(
            team_id=team_id,
            team_name=team_name,
            start_date_3m=start_date_3m,
            start_date_6m=start_date_6m,
            end_date=end_date,
            lineup_players=lineup_players,
            lineup_confirmed=lineup_confirmed,
            use_cache=use_cache,
        )
    )


async def _smoke_test() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    matches = await get_upcoming_matches(days=1, use_cache=False)
    print(json.dumps(matches[:1], indent=2))


if __name__ == "__main__":
    asyncio.run(_smoke_test())
