from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency in some envs
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent
if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")
MODELS_DIR = PROJECT_ROOT / "models"
SQLITE_DB = str(PROJECT_ROOT / "database.db")
TEAM_RATING_SNAPSHOT_PATH = MODELS_DIR / "team_rating_snapshot.json"
TEAM_MAP_RATING_SNAPSHOT_PATH = MODELS_DIR / "team_map_rating_snapshot.json"
ODDS_SNAPSHOT_PATH = PROJECT_ROOT / "odds_snapshot.json"
VALVE_RANKINGS_SNAPSHOT_PATH = MODELS_DIR / "valve_rankings_snapshot.json"

TODAY = date.today()
TEAM_STATS_WINDOW_SHORT_DAYS = 90   # 3 months
TEAM_STATS_WINDOW_LONG_DAYS = 180   # 6 months
DATA_WINDOW_3M = (TODAY - timedelta(days=TEAM_STATS_WINDOW_SHORT_DAYS)).isoformat()
DATA_WINDOW_6M = (TODAY - timedelta(days=TEAM_STATS_WINDOW_LONG_DAYS)).isoformat()
TRAINING_LOOKBACK_DAYS = 365
CACHE_TTL_HOURS = 24
CONFIDENCE_THRESHOLD = 0.65
UNDERDOG_CONFIDENCE_THRESHOLD = 0.70


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# ── Paper-trade gates (bet selection only — does NOT limit prediction coverage) ─
# Predict all eligible matches (tier/rank filters below). Paper bets require
# market odds + edge; conf is a soft floor because the model is poorly calibrated
# at high confidence (raw 70% conf was not a reliable filter).
#
# Early live paper was all T1 underdogs (odds 2.0–2.75) with fake +edge → 0/5.
# Cap decimal odds and require higher conf on T1 so paper is not pure dog-hunting.
PAPER_MIN_CONFIDENCE = float(os.getenv("CS2_PAPER_MIN_CONFIDENCE", "0.55"))
# T1 (Majors/EWC) needs a stronger model opinion than the soft floor (if enabled).
PAPER_T1_MIN_CONFIDENCE = float(os.getenv("CS2_PAPER_T1_MIN_CONFIDENCE", "0.60"))
PAPER_UNIT_STAKE = float(os.getenv("CS2_PAPER_UNIT_STAKE", "1.0"))
PAPER_MAX_EVENT_TIER = int(os.getenv("CS2_PAPER_MAX_EVENT_TIER", "2"))
# Primary filter: model winner prob − de-vigged market fair on that side.
PAPER_MIN_EDGE = float(os.getenv("CS2_PAPER_MIN_EDGE", "0.03"))
# Skip long-shot paper sides (underdogs that drove early paper losses).
PAPER_MAX_DECIMAL_ODDS = float(os.getenv("CS2_PAPER_MAX_DECIMAL_ODDS", "2.00"))
# Optional floor (default off / 1.01). Useful to skip extreme chalk with no juice.
PAPER_MIN_DECIMAL_ODDS = float(os.getenv("CS2_PAPER_MIN_DECIMAL_ODDS", "1.01"))
# Live eval (2026-09): T2 ~65% / 30d while overall ~50% (T3-heavy) and early T1
# paper was dog-hunting. Default paper = T2 only; predict coverage stays broad.
# Set CS2_PAPER_ALLOW_TIER1=1 to include majors/EWC again.
PAPER_ALLOW_TIER1 = _env_flag("CS2_PAPER_ALLOW_TIER1", default=False)
# Focus slice used by weekly digests / ROI judgment (not a hard gate by itself).
PAPER_FOCUS_EVENT_TIER = int(os.getenv("CS2_PAPER_FOCUS_EVENT_TIER", "2"))
PAPER_FOCUS_MIN_CONFIDENCE = float(
    os.getenv("CS2_PAPER_FOCUS_MIN_CONFIDENCE", str(PAPER_MIN_CONFIDENCE))
)
# HLTV star filter for listing scrape (0 = no star cutoff).
MIN_EVENT_STAR_RATING = int(os.getenv("CS2_MIN_EVENT_STAR_RATING", "0"))
MAX_PIPELINE_MINUTES = int(os.getenv("MAX_PIPELINE_MINUTES", "90"))
MATCH_CONTEXT_TIMEOUT_SECONDS = int(os.getenv("MATCH_CONTEXT_TIMEOUT_SECONDS", "1200"))
PREDICTION_DAYS_AHEAD = 1  # how far ahead to fetch upcoming matches
# Prediction coverage (not paper): default = all pro tiers, no world-rank gate,
# so we can evaluate the model across the full slate before tightening again.
# Set CS2_MAX_EVENT_TIER=2 and CS2_MAX_TEAM_WORLD_RANK=50 to restore the old filter.
MAX_EVENT_TIER = int(os.getenv("CS2_MAX_EVENT_TIER", "99"))
MAX_TEAM_WORLD_RANK = int(os.getenv("CS2_MAX_TEAM_WORLD_RANK", "0"))  # 0 = disabled


PREDICTION_TIMEZONE = os.getenv("PREDICTION_TIMEZONE", "Europe/Helsinki")
PREDICTION_RUN_HOUR = int(os.getenv("PREDICTION_RUN_HOUR", "8"))
PREDICTION_RUN_MINUTE = int(os.getenv("PREDICTION_RUN_MINUTE", "0"))
# Second daily cycle so afternoon/evening slate (and late-posted odds) get a call.
PREDICTION_EVENING_ENABLED = _env_flag("PREDICTION_EVENING_ENABLED", default=True)
PREDICTION_EVENING_HOUR = int(os.getenv("PREDICTION_EVENING_HOUR", "18"))
PREDICTION_EVENING_MINUTE = int(os.getenv("PREDICTION_EVENING_MINUTE", "0"))
CAMOUFOX_PROXY = os.getenv("CAMOUFOX_PROXY", "").strip()
PANDASCORE_TOKEN = os.getenv("PANDASCORE_TOKEN", "").strip()
PANDASCORE_ENABLED = _env_flag("PANDASCORE_ENABLED", default=bool(PANDASCORE_TOKEN))
PANDASCORE_BASE_URL = os.getenv(
    "PANDASCORE_BASE_URL", "https://api.pandascore.co"
).rstrip("/")
ODDS_API_IO_API_KEY = os.getenv("ODDS_API_IO_API_KEY", "").strip()
ODDS_API_IO_ENABLED = _env_flag("ODDS_API_IO_ENABLED", default=bool(ODDS_API_IO_API_KEY))
ODDS_API_IO_BASE_URL = os.getenv(
    "ODDS_API_IO_BASE_URL", "https://api.odds-api.io/v3"
).rstrip("/")
ODDS_API_IO_SPORT = os.getenv("ODDS_API_IO_SPORT", "esports").strip()
ODDS_API_IO_BOOKMAKERS = os.getenv(
    "ODDS_API_IO_BOOKMAKERS", "Thunderpick,GG.bet,Betway,1xbet"
).strip()
ODDS_API_IO_EVENT_WINDOW_HOURS = int(os.getenv("ODDS_API_IO_EVENT_WINDOW_HOURS", "36"))
# Closer-to-start odds (CLV). Does not change paper gates or stakes.
CLOSE_ODDS_ENABLED = _env_flag("CS2_CLOSE_ODDS_ENABLED", default=True)
CLOSE_ODDS_INTERVAL_MINUTES = int(os.getenv("CS2_CLOSE_ODDS_INTERVAL_MINUTES", "15"))
CLOSE_ODDS_MAX_HOURS_BEFORE = float(os.getenv("CS2_CLOSE_ODDS_MAX_HOURS_BEFORE", "2"))
CLOSE_ODDS_GRACE_MINUTES_AFTER = float(os.getenv("CS2_CLOSE_ODDS_GRACE_MINUTES_AFTER", "5"))
CLOSE_ODDS_MAX_LOOKUPS = int(os.getenv("CS2_CLOSE_ODDS_MAX_LOOKUPS", "12"))
# First market on an unpriced row becomes the paper take; then evaluate_paper_bet.
LATE_ODDS_ENABLED = _env_flag("CS2_LATE_ODDS_ENABLED", default=True)
LATE_ODDS_MAX_LOOKUPS = int(os.getenv("CS2_LATE_ODDS_MAX_LOOKUPS", "12"))
LATE_ODDS_RETRY_MINUTES = float(os.getenv("CS2_LATE_ODDS_RETRY_MINUTES", "45"))
VALVE_RANKINGS_ENABLED = _env_flag("VALVE_RANKINGS_ENABLED", default=True)
VALVE_RANKINGS_REPO_API_URL = os.getenv(
    "VALVE_RANKINGS_REPO_API_URL",
    "https://api.github.com/repos/ValveSoftware/counter-strike_regional_standings/contents/live",
).rstrip("/")
VALVE_RANKINGS_CACHE_TTL_HOURS = int(os.getenv("VALVE_RANKINGS_CACHE_TTL_HOURS", "24"))

# Telegram bot integration (optional)
TELEGRAM_ENABLED = _env_flag("TELEGRAM_ENABLED", default=False)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_DISABLE_NOTIFICATIONS = _env_flag(
    "TELEGRAM_DISABLE_NOTIFICATIONS", default=False
)
TELEGRAM_REPORTS_ENABLED = _env_flag("TELEGRAM_REPORTS_ENABLED", default=True)
TELEGRAM_REPORT_HOUR = int(os.getenv("TELEGRAM_REPORT_HOUR", "2"))
TELEGRAM_REPORT_MINUTE = int(os.getenv("TELEGRAM_REPORT_MINUTE", "10"))

# ── CS2 active map pool ───────────────────────────────────────────────────────
CS2_MAPS: tuple[str, ...] = (
    "mirage",
    "inferno",
    "nuke",
    "dust2",
    "ancient",
    "anubis",
    "overpass",
)
MAP_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CS2_MAPS)}

# ── Event tier classification (checked highest-priority tier first) ───────────
EVENT_TIER_KEYWORDS: dict[int, tuple[str, ...]] = {
    1: (
        "major",
        "blast premier world final",
        "iem katowice",
        "iem cologne",
        "world championship",
        "world final",
        # Esports World Cup (Riyadh) — top-tier invitational, same band as Majors.
        "esports world cup",
        "ewc 202",
        "ewc202",
    ),
    2: (
        "blast",
        "iem",
        "esl pro league",
        "pgl",
        "esl challenger",
        "thunderpick",
        "masters",
        "esl",
    ),
}

# ── Match-level feature columns (used by CS2BettingModel) ────────────────────
FEATURE_COLUMNS: list[str] = [
    "team_rating_diff_3m",
    "top2_player_rating_diff_3m",
    "adr_diff_3m",
    "adr_diff_6m",
    "kd_diff_3m",
    "map_win_pct_diff_veto",
    "recent_form_win_pct_diff",
    "opening_duel_win_pct_diff",
    "utility_damage_diff",
    "h2h_map_pool_win_pct_diff",
    "ranking_tier_diff",
    "roster_stability_diff_days",
    "player_kpr_diff",
    "player_hs_pct_diff",
    "player_clutch_win_pct_diff",
    "player_impact_diff",
    "player_rating_depth_diff",
    "lineup_balance_diff",
    "team_elo_diff",
    "team_elo_form_diff",
    "team_rating_ratio_3m",
    "adr_ratio_3m",
    "firepower_interaction",
    "map_edge_interaction",
]

# ── Per-map feature columns (superset of FEATURE_COLUMNS) ────────────────────
MAP_FEATURE_COLUMNS: list[str] = FEATURE_COLUMNS + [
    "map_id",
    "team_a_map_win_pct",
    "team_b_map_win_pct",
    "map_win_pct_diff",
    "map_win_pct_ratio",
    "team_a_map_games_played",
    "team_b_map_games_played",
    "team_a_map_elo",
    "team_b_map_elo",
    "map_elo_diff",
]

MODELS_DIR.mkdir(parents=True, exist_ok=True)
