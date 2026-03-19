from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
SQLITE_DB = str(PROJECT_ROOT / "database.db")
TEAM_RATING_SNAPSHOT_PATH = MODELS_DIR / "team_rating_snapshot.json"
TEAM_MAP_RATING_SNAPSHOT_PATH = MODELS_DIR / "team_map_rating_snapshot.json"
ODDS_SNAPSHOT_PATH = PROJECT_ROOT / "odds_snapshot.json"

TODAY = date.today()
TEAM_STATS_WINDOW_SHORT_DAYS = 90   # 3 months
TEAM_STATS_WINDOW_LONG_DAYS = 180   # 6 months
DATA_WINDOW_3M = (TODAY - timedelta(days=TEAM_STATS_WINDOW_SHORT_DAYS)).isoformat()
DATA_WINDOW_6M = (TODAY - timedelta(days=TEAM_STATS_WINDOW_LONG_DAYS)).isoformat()
TRAINING_LOOKBACK_DAYS = 365
CACHE_TTL_HOURS = 24
CONFIDENCE_THRESHOLD = 0.70
UNDERDOG_CONFIDENCE_THRESHOLD = 0.62
MIN_EVENT_STAR_RATING = 3
MAX_PIPELINE_MINUTES = 3
PREDICTION_DAYS_AHEAD = 1  # how far ahead to fetch upcoming matches
MAX_EVENT_TIER = 2  # only predict Tier 1 and Tier 2 events
MAX_TEAM_WORLD_RANK = 50  # only predict matches where both teams are top 50
PREDICTION_INTERVAL_HOURS = 6  # scheduler prediction cadence in continuous mode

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
