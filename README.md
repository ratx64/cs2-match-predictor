# CS2 Match Prediction Engine

A fully local CS2 match prediction system. It scrapes live data from HLTV using a stealth browser, engineers 20+ match-level features, trains a calibrated LightGBM model, predicts match win probabilities, and tracks accuracy over time in SQLite. A per-map model is included and can produce series probabilities when veto / map information is available.

Recent upgrades add a dynamic team-rating backbone (pre-match Elo-style ratings derived from your local historical datasets), map-specific dynamic ratings for the per-map model, confirmed lineup / stand-in detection from HLTV match pages, lineup depth / balance features from player stats, and an optional local odds snapshot hook for market-implied probabilities.

---

## Requirements

- Python 3.11+
- Linux, macOS, or Windows
- ~500 MB disk (Camoufox browser binary + model artifacts)
- Internet access (for HLTV scraping)

---

## Installation

```bash
# 1. Install all Python dependencies
pip install -r requirements.txt

# 2. Download the Camoufox stealth browser binary (once, ~100 MB)
python -m camoufox fetch
```

To verify the browser works before doing anything else:

```bash
python -c "
import asyncio
from camoufox.async_api import AsyncCamoufox
async def test():
    async with AsyncCamoufox(headless=True, block_images=True) as browser:
        page = await browser.new_page()
        await page.goto('https://httpbin.org/headers')
        print('Browser OK:', 'User-Agent' in await page.content())
asyncio.run(test())
"
```

---

## One-time setup: training data

The model requires historical CS2 match data before it can predict anything. Download these two free Kaggle datasets and place the CSV files inside the `datasets/` folder:

| Dataset                                      | URL                                                                                             |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| CS2 HLTV Professional Match Statistics       | https://www.kaggle.com/datasets/griffindesroches/cs2-hltv-professional-match-statistics-dataset |
| CS2 Professional HLTV Match Data Time Series | https://www.kaggle.com/datasets/griffindesroches/cs2-professional-hltv-match-data-time-series   |

Expected filenames (the code accepts any CSV in `datasets/`):

```
datasets/cs2_newestcombinedmatches_team1_reference_reduced.csv
datasets/newest_ts_ds.csv
```

Then train:

```bash
python main.py --retrain
```

If you pull feature changes from the repo later, retrain again so the saved model artifact matches the current feature set.

### VPS retrain workflow (without committing datasets to Git)

Keep large dataset CSVs out of the repo and download them directly on the VPS with Kaggle API:

```bash
# 1) Add Kaggle API token on VPS
mkdir -p ~/.kaggle
cp /path/to/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# 2) Download both required datasets into datasets/
bash scripts/download_kaggle_datasets.sh

# 3) Retrain
python main.py --retrain
```

---

## Commands

### Predict upcoming matches (one-off)

Fetches upcoming matches from HLTV, enriches the shortlisted matches with match/team details, runs match-level predictions, logs everything to the database, and prints results. Per-map / series output appears only when map information is available for the match.

```bash
python main.py --predict
```

Limit to the first N matches (useful for testing):

```bash
python main.py --predict --limit 5
```

Skip the cache and force a fresh scrape:

```bash
python main.py --predict --no-cache
```

Optional: if you create an `odds_snapshot.json` file in the project root, the engine will use those market-implied probabilities for edge / bet logic. See `odds_snapshot.example.json` for the supported shapes.

---

### Run continuously (production mode)

Starts the scheduler. Runs a prediction cycle every `PREDICTION_INTERVAL_HOURS` (default `6`) and nightly maintenance at 02:00 Helsinki time.

```bash
python main.py
```

Run with logging to a file:

```bash
python main.py 2>&1 | tee logs/engine.log
```

---

### Retrain the model

Fetches the latest results from HLTV, updates predictions in the database, then retrains both the match-level and per-map models from scratch using your datasets. The retrain report now includes a chronological walk-forward backtest summary so you can compare realistic out-of-sample performance, not just a single holdout split.

```bash
python main.py --retrain
```

Run this manually whenever you want a fresh model, or let it run automatically each night in continuous mode.

---

### Show the accuracy dashboard

Prints rolling accuracy, Brier scores, and breakdowns by event tier, team, and map — no scraping or model inference involved.

```bash
python main.py --dashboard
```

---

### Smoke test the scraper

Fetch one upcoming match directly without the full prediction pipeline. Good for confirming the browser and HLTV scraping work before a full run.

```bash
python -c "
import asyncio, json
from data_fetcher import get_upcoming_matches
async def main():
    matches = await get_upcoming_matches(days=1, use_cache=False)
    print(f'Fetched {len(matches)} matches')
    if matches:
        print(json.dumps(matches[0], indent=2, default=str))
asyncio.run(main())
"
```

---

### Smoke test map stats fetching

Verify that per-map win rates are being scraped correctly for a specific team. NaVi (ID 4608) is a reliable test case.

```bash
python -c "
import asyncio, json
from data_fetcher import get_team_map_stats
from config import DATA_WINDOW_3M
import datetime
async def main():
    stats = await get_team_map_stats(
        team_id=4608,
        team_name='natus-vincere',
        start_date=DATA_WINDOW_3M,
        end_date=datetime.date.today().isoformat(),
        use_cache=False,
    )
    print(json.dumps(stats, indent=2))
asyncio.run(main())
"
```

---

## Current Status vs Roadmap

### Implemented

- Upcoming-match scraping from HLTV with Cloudflare-aware browser rendering and SQLite response caching.
- Late match-detail enrichment for only the matches that actually reach prediction.
- Tier 1 / Tier 2 filtering in the prediction engine.
- Current team rosters from team pages, plus team/player stats over 90-day and 180-day windows ending at `today - 1 day`.
- Team-page enrichment for recent results, roster-stability hints (`Days in team` when available), and map-level overview data.
- Dynamic pre-match team ratings computed locally from your historical datasets and reused during live prediction.
- Map-specific dynamic rating snapshots blended into the per-map model alongside live HLTV map win-rate data.
- Lineup depth / balance features derived from player-level ratings in both training and live scoring paths.
- Confirmed lineup parsing from HLTV match pages, including stand-in / coach-stand-in detection and light probability adjustments at prediction time.
- Match-level LightGBM + isotonic calibration + SHAP logging.
- SQLite prediction logging and a CLI dashboard with rolling accuracy, Brier score, and event/team/map breakdowns.
- Nightly retraining over the last 12 months of local training data.
- Chronological walk-forward backtest summaries stored in model metadata and printed during retrain.

### Partial

- Live per-map / series prediction only runs when veto / map data is available for a match.
- Several feature hooks exist in `feature_engineering.py`, but some live values still fall back to `0.0` because the current HLTV fetch path does not populate them explicitly.
  The biggest remaining gaps are richer utility-damage style team signals and deeper H2H map-pool detail.

### Missing

- Event prize-pool tier / high-prize filtering.
- Automatic appending of newly scraped live results into the retraining dataset.
- A real calibration plot and "top improving features" dashboard view.
- Automatic live odds ingestion from a stable free source. For now, the repo supports an optional local `odds_snapshot.json` file instead.

---

### Inspect the database

View the 10 most recent predictions:

```bash
sqlite3 database.db "
SELECT timestamp, team_a, team_b,
       round(pred_prob*100,1) || '%' as match_prob,
       round(series_prob*100,1) || '%' as series_prob,
       actual_winner,
       event_tier
FROM predictions
ORDER BY timestamp DESC
LIMIT 10;
"
```

Check overall accuracy:

```bash
sqlite3 database.db "
SELECT
    COUNT(*) as total,
    SUM(CASE WHEN
        (pred_prob >= 0.5 AND actual_winner = team_a) OR
        (pred_prob <  0.5 AND actual_winner = team_b)
    THEN 1 ELSE 0 END) as correct,
    ROUND(100.0 * SUM(CASE WHEN
        (pred_prob >= 0.5 AND actual_winner = team_a) OR
        (pred_prob <  0.5 AND actual_winner = team_b)
    THEN 1 ELSE 0 END) / COUNT(*), 1) || '%' as accuracy
FROM predictions
WHERE actual_winner IS NOT NULL;
"
```

Wipe the prediction cache (keeps predictions, clears HLTV fetch cache):

```bash
sqlite3 database.db "DELETE FROM fetch_cache;"
```

---

### Force a fresh fingerprint

If HLTV starts blocking requests consistently, restart the engine — Camoufox generates a new browser fingerprint on each launch. For persistent blocks from a static IP, add a residential proxy:

```bash
# Set this env var before running any command
export CAMOUFOX_PROXY="http://user:pass@proxy-host:port"
python main.py --predict
```

---

## Project structure

```
cs2_predictor/
├── main.py                 Entry point, CLI, PredictionEngine, scheduler
├── data_fetcher.py         HLTV scraper (Camoufox + BeautifulSoup + SQLite cache)
├── feature_engineering.py  Build match-level and per-map feature vectors
├── model.py                LightGBM training, calibration, SHAP, series prediction
├── tracker.py              SQLite prediction logger and accuracy dashboard
├── config.py               All constants (thresholds, windows, map pool, tiers)
├── fake_useragent.py       Minimal local UA list (no external dep needed)
├── requirements.txt        pip dependencies
├── setup.sh                One-shot install + browser fetch script
├── datasets/               ← place Kaggle CSVs here
├── models/                 ← trained model artifacts saved here
│   ├── cs2_match_predictor.joblib
│   ├── cs2_match_predictor_metadata.json
│   ├── cs2_map_predictor.joblib
│   └── cs2_map_predictor_metadata.json
└── database.db             SQLite — predictions + HLTV fetch cache
```

---

## How it works

### 1. Data fetching (`data_fetcher.py`)

Uses **Camoufox** — a stealth Firefox build that injects realistic browser fingerprints at the C++ level, making it undetectable by Cloudflare. Falls back to plain Playwright with a warning if Camoufox is not installed.

Every fetch goes through `_render()` which:

- Detects Cloudflare challenge pages by content size + known phrases
- Retries up to 3 times with exponential back-off (4s → 8s → 16s)
- Resets the browser context on the penultimate retry to get a fresh fingerprint

Upcoming-match discovery now stays on the `/matches` listing page first, and match-detail pages are fetched later only for the shortlist that reaches prediction. All responses are cached in SQLite with a 24-hour TTL. `build_team_bundle()` fetches three things concurrently per team: 3-month stats, 6-month stats, and per-map win rates.

### 2. Feature engineering (`feature_engineering.py`)

Computes 20 match-level features and 7 additional per-map features:

| Feature                                 | Description                                   |
| --------------------------------------- | --------------------------------------------- |
| `team_rating_diff_3m`                   | HLTV 2.0 rating differential (3-month)        |
| `top2_player_rating_diff_3m`            | Average of top-2 players by rating            |
| `adr_diff_3m` / `adr_diff_6m`           | Average damage per round, two windows         |
| `kd_diff_3m`                            | Kill/death ratio differential                 |
| `map_win_pct_diff_veto`                 | Win rate on vetoed maps specifically          |
| `recent_form_win_pct_diff`              | Win % over last 10 maps                       |
| `opening_duel_win_pct_diff`             | First-kill advantage                          |
| `utility_damage_diff`                   | Grenade/utility damage differential           |
| `h2h_map_pool_win_pct_diff`             | Head-to-head on the specific map pool         |
| `ranking_tier_diff`                     | World ranking tier gap                        |
| `roster_stability_diff_days`            | Days since last roster change                 |
| `player_kpr/hs_pct/clutch/impact_diff`  | Per-player stat differentials                 |
| `team_rating_ratio_3m` / `adr_ratio_3m` | Ratio features                                |
| `firepower_interaction`                 | Combined player skill interaction term        |
| `map_edge_interaction`                  | Combined map pool + form interaction          |
| `map_id`                                | Numeric map identity (per-map model only)     |
| `team_a/b_map_win_pct`                  | Individual map win rates (per-map model only) |
| `map_win_pct_diff/ratio`                | Map-specific differential and ratio           |

Note: the feature schema is broader than the current live scraper payload. Some features are fully populated from historical datasets during training but are still only partially populated during live inference.

### 3. Model (`model.py`)

Two models trained independently:

**Match-level model** (`CS2BettingModel`) — predicts binary match winner from the 20 match-level features. Uses LightGBM with isotonic calibration (`CalibratedClassifierCV`). SHAP feature contributions are recorded per prediction.

**Per-map model** (`MapLevelModel`) — trained on the same data expanded to one row per map per match, with the 7 extra map features added. Predicts win probability on each individual map when map inputs are available.

**Series aggregation** (`series_win_probability`) — takes the list of per-map probabilities and uses exact combinatorial DP to compute the Bo1/Bo3/Bo5 series win probability. For example, [0.70, 0.70, 0.70] on a Bo3 → 78.4% series win probability.

Nightly retraining currently uses local datasets in `datasets/` plus refreshed HLTV results for tracker resolution. It does not yet auto-append freshly scraped live features back into the training corpus.

### 4. Tracker (`tracker.py`)

Every prediction is written to SQLite with: match ID, teams, match probability, series probability, per-map predictions, features snapshot, SHAP values, event name, and event tier (auto-classified). The schema migrates non-destructively so existing databases are never wiped.

Dashboard breakdowns:

- Rolling accuracy at 30 / 90 / 365 days
- Brier score trend (calibration quality — lower is better, 0.25 = random)
- Accuracy by event tier (T1 Major/Premier / T2 IEM-ESL-BLAST / T3+)
- Accuracy by team (top 15, min 3 predictions)
- Accuracy by map (from per-map prediction log, when map predictions exist)

---

## Configuration (`config.py`)

| Constant                        | Default  | Description                                   |
| ------------------------------- | -------- | --------------------------------------------- |
| `CONFIDENCE_THRESHOLD`          | `0.70`   | Minimum probability to flag `should_bet=True` |
| `UNDERDOG_CONFIDENCE_THRESHOLD` | `0.62`   | Lower threshold for big underdogs             |
| `MIN_EVENT_STAR_RATING`         | `3`      | Skip matches below this HLTV star rating      |
| `DATA_WINDOW_3M`                | 90 days  | Rolling stat window for recent form           |
| `DATA_WINDOW_6M`                | 180 days | Rolling stat window for baseline              |
| `CACHE_TTL_HOURS`               | `24`     | SQLite cache TTL for HLTV responses           |
| `TRAINING_LOOKBACK_DAYS`        | `365`    | How far back to use training data             |
| `MAX_PIPELINE_MINUTES`          | `3`      | Target ceiling for a full prediction cycle    |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'camoufox'`**
→ `pip install camoufox[geoip] && python -m camoufox fetch`

**`FileNotFoundError: No trained model artifact found`**
→ Place Kaggle CSVs in `datasets/` then run `python main.py --retrain`

**Predictions returning `probability ≈ 0.50` for everything**
→ Model trained on too little data. Make sure both Kaggle datasets are in `datasets/`.

**HLTV returns empty match lists**
→ Run the scraper smoke test above. If it fails, run `python main.py --predict --no-cache` — the existing cache may have a stale CF block page stored in it. Wipe with: `sqlite3 database.db "DELETE FROM fetch_cache;"`

**Cloudflare blocking consistently from a VPS**
→ Set `CAMOUFOX_PROXY` to a residential proxy endpoint before running. Datacenter IP ranges are increasingly flagged by Cloudflare's ML model regardless of browser fingerprint.

**`sqlite3.OperationalError: no such column`**
→ Schema migration runs automatically on startup. If you see this, it means the DB was opened before the migration ran — just restart the engine.
