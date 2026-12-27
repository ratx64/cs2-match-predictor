# CS2 Match Prediction Engine

> **Archived 28 December 2026.** Portfolio / research example. Live prediction, paper trading, and systemd jobs are stopped.
>
> Independent evaluation found **no durable edge versus bookmaker markets**. On 836 priced live matches the multiplicative-devig market scored Brier **0.213** / acc **65.4%**; the production LightGBM scored Brier **0.245** / acc **56.8%**. Paper n=25, ROI −8.9%, bootstrap CI includes 0. The advertised ~92% training accuracy is this-match box-score leakage, not a pre-match forecast. Full write-up: [`research/`](research/).

A local CS2 match prediction system. It scrapes live data from HLTV (Camoufox) and/or PandaScore, engineers match-level features, trains a calibrated LightGBM model, predicts match win probabilities, attaches live bookmaker odds when available, and tracks accuracy + **paper P&amp;L** in SQLite. A per-map model can produce series probabilities when veto / map information is available.

**Former production posture:** 24/7 `cs2-predictor.service`, predictions at `08:00` and `18:00 Europe/Helsinki`, 15-minute opening-odds attach + CLV snapshots, nightly maintenance, weekly Kaggle refresh + retrain, daily SQLite backup, weekly paper ROI report (Telegram/email). Those units are disabled.

### Predict vs paper (important)

| Layer | Policy |
|-------|--------|
| **Predict** | **Broad slate (default):** all event tiers, no world-rank gate, no HLTV star cutoff — so we can measure the model on every pro match we can fetch. Narrow again with `CS2_MAX_EVENT_TIER=2` + `CS2_MAX_TEAM_WORLD_RANK=50`. EWC still classified as T1 for reporting. |
| **Paper bet** | Still **stricter** than predict: live odds + **edge ≥ 3%**; conf ≥ **55%** (T2+) / ≥ **60%** (T1); decimal odds **≤ 2.00**; paper max tier **2**. Flat 1u. See [docs/PAPER_TRADE.md](docs/PAPER_TRADE.md). |

Do **not** min-max paper gates until ~100+ settled paper bets with real odds (typically 6–8 weeks of clean odds logging).

---

## Requirements

- Python 3.11+
- Linux, macOS, or Windows (production path is Linux + systemd)
- ~500 MB disk (Camoufox browser binary + model artifacts); more if you keep large Kaggle CSVs
- Internet access for HLTV (Camoufox), optional **PandaScore**, **Valve rankings**, and **odds-api.io**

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

The model requires historical CS2 match data before it can predict anything. Download these free Kaggle datasets and place the CSV files inside the `datasets/` folder:

| Dataset                                      | URL                                                                                             |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| CS2 HLTV Professional Match Statistics       | https://www.kaggle.com/datasets/griffindesroches/cs2-hltv-professional-match-statistics-dataset |
| CS2 Professional HLTV Match Data Time Series | https://www.kaggle.com/datasets/griffindesroches/cs2-professional-hltv-match-data-time-series   |
| Counter-Strike Pro Matches                   | https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches                               |

The first two datasets are the canonical model-training sources because they carry the team/player rolling stats that match live inference. The pro-match dataset is a supplemental CSV source; unknown schemas are skipped by the trainer until a dedicated adapter maps them into leak-free pre-match features.

**Do not keep the multi‑GB Kaggle telemetry dump (`billpureskillgg/cs2-2023-11-23`) on a small VPS.** The trainer only loads `datasets/*.{csv,parquet}`, so that extract is unused and previously filled the disk (~85G with zip + unpack). Weekly refresh skips it by default; only opt in with `CS2_KAGGLE_INCLUDE_TELEMETRY=1` if you have ample free space.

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

Target an explicit local match day (Europe/Helsinki unless overridden):

```bash
python main.py --predict --date 2026-03-20
```

Limit to the first N matches (useful for testing):

```bash
python main.py --predict --limit 5
```

Skip the cache and force a fresh scrape:

```bash
python main.py --predict --no-cache
```

**Live odds (preferred):** set `ODDS_API_IO_ENABLED=1` and `ODDS_API_IO_API_KEY` in `.env` (see [Live odds](#live-odds-odds-apiio) below).  
**Fallback:** optional local `odds_snapshot.json` — see `odds_snapshot.example.json`.

Send Telegram immediately after a manual prediction run:

```bash
python main.py --predict --date 2026-03-20 --send-telegram-now
```

Or send a standalone Telegram connectivity ping:

```bash
python main.py --send-telegram-now
```

---

### Run continuously (production mode)

Starts the scheduler. Runs a prediction cycle daily at `PREDICTION_RUN_HOUR:PREDICTION_RUN_MINUTE` (default `08:00`) in `PREDICTION_TIMEZONE` (default `Europe/Helsinki`), a second cycle at `PREDICTION_EVENING_HOUR` (default `18:00`) that skips already-logged matches, and nightly maintenance at `02:00` in the same timezone. A 15-minute job attaches the first available market on unpriced rows (paper take) and snapshots closer-to-start odds (CLV). If Telegram is configured, the scheduler sends a daily bet summary message after the morning prediction cycle.

```bash
python main.py
```

Run with logging to a file:

```bash
python main.py 2>&1 | tee logs/engine.log
```

Key environment variables (see `.env.example` for the full set):

```bash
# Schedule
PREDICTION_TIMEZONE=Europe/Helsinki
PREDICTION_RUN_HOUR=8
PREDICTION_RUN_MINUTE=0
PREDICTION_EVENING_ENABLED=1
PREDICTION_EVENING_HOUR=18

# Fixtures / ranks (optional but recommended in production)
PANDASCORE_ENABLED=1
PANDASCORE_TOKEN=...
VALVE_RANKINGS_ENABLED=1

# Live odds → paper gates
ODDS_API_IO_ENABLED=1
ODDS_API_IO_API_KEY=...
ODDS_API_IO_SPORT=esports
ODDS_API_IO_BOOKMAKERS=Thunderpick,GG.bet,Betway,1xbet
ODDS_API_IO_EVENT_WINDOW_HOURS=36
CS2_LATE_ODDS_ENABLED=1
CS2_PAPER_MIN_CONFIDENCE=0.55
CS2_PAPER_T1_MIN_CONFIDENCE=0.60
CS2_PAPER_MIN_EDGE=0.03
CS2_PAPER_MAX_DECIMAL_ODDS=2.00
CS2_PAPER_ALLOW_TIER1=0

# Telegram (optional)
TELEGRAM_ENABLED=1
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
TELEGRAM_REPORTS_ENABLED=1
```

Quick setup:

```bash
cp .env.example .env
# then edit .env with your real values
```

---

### Fully autonomous 24/7 VPS mode (systemd)

Target: Ubuntu / Debian with systemd. The stack is designed to run hands-off on a 2–8 GB VPS.

What runs, once installed:

| Unit | Trigger | Purpose |
| --- | --- | --- |
| `cs2-predictor.service` | always-on | Morning + evening prediction cycles, 15-minute odds attach/CLV, nightly maintenance (APScheduler inside `main.py`). Restarts on crash with backoff. |
| `cs2-kaggle-refresh.timer` | weekly (e.g. Sun ~03:15) | Kicks `cs2-kaggle-refresh.service` — pull Kaggle datasets + retrain. |
| `cs2-backup.timer` | daily (~02:30) | Kicks `cs2-backup.service` — crash-consistent SQLite snapshot to `backups/` (default retain 14 days). |
| `cs2-weekly-roi.timer` | weekly Mon ~09:15 | Kicks `cs2-weekly-roi.service` — paper ROI / accuracy report (Telegram if configured). Units live in `deploy/systemd/`; enable if not installed by the autonomous installer yet. |
| `cs2-failure-notify@.service` | `OnFailure=` from any `cs2-*` unit | Telegram alert with `systemctl status` output. No-ops if Telegram isn't configured. |

Production hardening already baked into the unit files:

- `Restart=always` with `StartLimitIntervalSec=600` / `StartLimitBurst=5` (prevents tight restart loops).
- `EnvironmentFile=-__WORKDIR__/.env` (Telegram + timezone settings live in one place).
- `After=network-online.target time-sync.target` so clocks/DNS are ready before the engine starts.
- `MemoryMax=4G`, `CPUQuota=200%`, `TasksMax=512` — caps a runaway retrain.
- `ProtectSystem=strict`, `ReadWritePaths=__WORKDIR__`, `ProtectHome=read-only`, `NoNewPrivileges=true`, `PrivateTmp=true`, plus the standard `Protect*` sandbox set.
- `CAMOUFOX_HOME` / `XDG_CACHE_HOME` pinned inside the project dir so the sandbox doesn't block the browser cache.
- Output goes to `journalctl` (`SyslogIdentifier=cs2-predictor`) — rotated automatically by journald.

#### Install

One command installs everything. Prereqs on the VPS:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv sqlite3 curl
```

Then, as the user that will own the service:

```bash
cd "$HOME/cs2-match-predictor"

# 1. virtualenv + deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m camoufox fetch

# 2. training data (either place CSVs in datasets/ manually, or use Kaggle API)
mkdir -p ~/.kaggle && cp /path/to/kaggle.json ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json
bash scripts/download_kaggle_datasets.sh
python main.py --retrain

# 3. environment vars (Telegram, timezone)
cp .env.example .env
$EDITOR .env

# 4. install + enable all systemd units
bash scripts/install_systemd_autonomous.sh "$USER" "$HOME/cs2-match-predictor"
```

The installer performs pre-flight checks (`.venv/bin/python` exists, `sqlite3` / `curl` installed, unit files present), runs `systemd-analyze verify` on every installed unit, then enables:

- `cs2-predictor.service`
- `cs2-kaggle-refresh.timer`
- `cs2-backup.timer`

Weekly paper ROI units (`cs2-weekly-roi.service` / `.timer`) are under `deploy/systemd/`. Install/enable them if you want Monday ROI digests:

```bash
sudo cp deploy/systemd/cs2-weekly-roi.* /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now cs2-weekly-roi.timer
```

#### Operate

```bash
# live status
systemctl status cs2-predictor.service --no-pager
journalctl -u cs2-predictor.service -f

# all cs2- timers and when they next fire
systemctl list-timers --all | grep cs2-

# one-shot: force a backup / refresh / ROI report now
sudo systemctl start cs2-backup.service
sudo systemctl start cs2-kaggle-refresh.service
sudo systemctl start cs2-weekly-roi.service

# end-to-end health snapshot (service active, DB integrity, last prediction age, timers, backups)
bash scripts/healthcheck.sh
```

Exit code of `scripts/healthcheck.sh` is 0/1, so you can wire it into cron, Uptime Kuma, or a separate heartbeat service if desired.

#### Failure alerts

Every `cs2-*` unit has `OnFailure=cs2-failure-notify@%n.service`. When a unit enters the `failed` state (exhausted its restart budget, or a oneshot returned non-zero), the template fires `scripts/notify_failure.sh <unit>`, which:

1. Reads `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` from `.env`.
2. Grabs 15 lines of `systemctl status <unit>` for context.
3. Posts to the Telegram Bot API via `curl`.

If Telegram isn't configured the notifier silently exits 0 — the failure is still visible in the journal.

#### Backups

`scripts/backup_database.sh` runs nightly via `cs2-backup.timer`:

- Uses `sqlite3 .backup` for a crash-consistent copy even while the predictor is writing.
- Compresses with `zstd` if available, otherwise `gzip`.
- Prunes files older than 14 days (override with `CS2_BACKUP_RETENTION_DAYS` in `.env`).
- Stores snapshots in `backups/` (already `.gitignore`d).

Restore is a plain copy:

```bash
sudo systemctl stop cs2-predictor.service
zstd -d backups/database-2026-04-19T02-30-00Z.db.zst -o database.db   # or gunzip, depending
sudo systemctl start cs2-predictor.service
```

#### Log retention

journald handles rotation for unit logs. To cap disk usage, set once:

```bash
sudo sed -i 's/^#\?SystemMaxUse=.*/SystemMaxUse=1G/' /etc/systemd/journald.conf
sudo systemctl restart systemd-journald
```

If you additionally pipe output to `logs/engine.log` manually (`python main.py 2>&1 | tee logs/engine.log`), the installer drops a matching logrotate config at `/etc/logrotate.d/cs2-predictor` (daily, keep 14, compressed).

#### Kaggle API credentials

The weekly refresh still needs `~/.kaggle/kaggle.json` on the VPS. The systemd unit runs with `ProtectHome=read-only`, which is sufficient — the Kaggle CLI only needs to read the token, and downloads land in `datasets/` (inside `ReadWritePaths=`).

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
- Live odds-api.io moneyline attach + paper gates (`should_bet`, unit P&amp;L) and weekly ROI reports.
- Second daily predict cycle at 18:00 (new matches only) and a 15-minute job that attaches the first market on unpriced rows (paper take) plus closer-to-start CLV.
- EWC / Major keyword tiering (T1) with PandaScore low-tier override protection.
- Nightly retraining over the last 12 months of local training data.
- Chronological walk-forward / pre-match-only backtest scripts under `scripts/`.

### Partial

- Live per-map / series prediction only runs when veto / map data is available for a match.
- Several feature hooks exist in `feature_engineering.py`, but some live values still fall back to `0.0` because the current HLTV fetch path does not populate them explicitly.
  The biggest remaining gaps are richer utility-damage style team signals and deeper H2H map-pool detail.
- Paper volume still depends on books listing the match. Evening cycle + late attach catch later lines; regional T2 (e.g. ECL Asia) stays unpriced if the odds plan’s books do not list them.

### Missing / next

- Automatic appending of newly scraped live results into the retraining dataset.
- Calibration plots and richer feature-importance dashboard.
- Min-max of paper gates after ≥100 settled paper bets (edge / tier grid on holdout).

---

## Live odds (Odds-API.io)

With `ODDS_API_IO_ENABLED=1` and `ODDS_API_IO_API_KEY` set, each prediction looks up a moneyline snapshot (default sport slug `esports`, bookmakers default `Thunderpick,GG.bet,Betway,1xbet`, event window **36h**).

A 15-minute job then:

- **Opening / late odds:** unresolved rows with no `winner_decimal_odds` get a lookup. The **first** market that appears is the paper take (`winner_decimal_odds` / `edge` / `should_bet`). Already-priced rows are never overwritten.
- **Closer odds / CLV:** unresolved *priced* rows in the 2-hour pre-start window. Paper P&amp;L still uses the call-time / first-price take.

If the plan rejects extra books (this key is **max 2: Thunderpick + GG.bet**), the process caches the allowed list after the first 403. Names like `GG.bet` are parsed correctly. Adding Betway/1xbet in `.env` does not expand coverage until the plan allows more books.

- Event list is **TTL-cached (~5 min)** — not forever — so a long-running process does not serve a stale catalog.
- Counter-Strike leagues are preferred when the same org names appear in other esports titles.
- Optional fallback: local `odds_snapshot.json` (see `odds_snapshot.example.json`).
- Stored on the prediction row: `team_a/b_decimal_odds`, `winner_decimal_odds`, `edge`, `should_bet`, `paper_stake_units`; settled later as `paper_pnl_units`.

```bash
# Paper / accuracy reports
.venv/bin/python scripts/accuracy_pnl_report.py
.venv/bin/python scripts/weekly_roi_report.py --print-only
.venv/bin/python scripts/simulate_paper.py --odds-mode both --label hist_default
.venv/bin/python scripts/backtest_prematch.py   # live-aligned historical features
```

### Event tier keywords

Tier‑1 name keywords include majors-style events and **Esports World Cup** (`esports world cup`, `ewc 202`, `ewc202`). Name-based T1 **overrides** a low PandaScore tournament label so EWC is not dropped or mis-tiered.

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
cs2-match-predictor/
├── main.py                   Entry point, CLI, PredictionEngine, scheduler
├── data_fetcher.py           HLTV scraper (Camoufox + BeautifulSoup + SQLite cache)
├── pandascore_provider.py    Optional PandaScore fixtures / results
├── valve_rankings_provider.py Optional Valve regional standings
├── feature_engineering.py    Match-level and per-map feature vectors
├── model.py                  LightGBM training, calibration, SHAP, series prediction
├── ratings.py                Dynamic team / map rating helpers
├── tracker.py                SQLite logger, paper gates, accuracy dashboard
├── odds_api_io_provider.py   Live odds-api.io moneyline (TTL event cache)
├── odds_provider.py          File snapshot + live odds facade
├── telegram_notifier.py      Telegram send helpers
├── config.py                 Thresholds, paper gates, map pool, event tiers
├── docs/PAPER_TRADE.md        Paper trade policy and success criteria
├── deploy/systemd/           Unit files (predictor, kaggle, backup, weekly ROI)
├── scripts/                  Ops + paper/backtest/ROI tooling
├── requirements.txt
├── setup.sh
├── datasets/                 Kaggle CSVs (not committed)
├── models/                   Trained artifacts + rating snapshots
└── database.db               Predictions + fetch cache (local / VPS)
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

Every prediction is written to SQLite with: match ID, teams, match/series probability, per-map predictions, features snapshot, SHAP values, event name, event tier, and when available **market odds / edge / paper flags** (`winner_decimal_odds`, `edge`, `should_bet`, `paper_stake_units`, later `paper_pnl_units`). The schema migrates non-destructively so existing databases are never wiped.

Dashboard breakdowns:

- Rolling accuracy at 30 / 90 / 365 days
- Brier score trend (calibration quality — lower is better, 0.25 = random)
- Accuracy by event tier (T1 Major/Premier/EWC / T2 IEM-ESL-BLAST / T3+)
- Accuracy by team (top 15, min 3 predictions)
- Accuracy by map (from per-map prediction log, when map predictions exist)
- Paper P&amp;L when `should_bet=1` rows settle with odds

---

## Configuration (`config.py` / env)

| Constant / env | Default | Description |
| -------------- | ------- | ----------- |
| `CS2_MAX_EVENT_TIER` | `99` | Predict up to this tier (`99` ≈ all) |
| `CS2_MAX_TEAM_WORLD_RANK` | `0` | Top-N rank gate (`0` = disabled) |
| `CS2_MIN_EVENT_STAR_RATING` | `0` | HLTV star cutoff (`0` = none) |
| `CONFIDENCE_THRESHOLD` | `0.65` | Legacy display “recommend” (not paper) |
| `UNDERDOG_CONFIDENCE_THRESHOLD` | `0.70` | Legacy underdog recommend path |
| `CS2_PAPER_MIN_CONFIDENCE` | `0.55` | Soft paper conf floor (T2+) |
| `CS2_PAPER_T1_MIN_CONFIDENCE` | `0.60` | Higher bar for T1 majors/EWC paper |
| `CS2_PAPER_MIN_EDGE` | `0.03` | **Primary** paper gate (model − market fair) |
| `CS2_PAPER_MAX_DECIMAL_ODDS` | `2.00` | No long-shot underdog paper sides |
| `CS2_PAPER_MIN_DECIMAL_ODDS` | `1.01` | Optional chalk floor |
| `CS2_PAPER_ALLOW_TIER1` | `0` | Include Majors / EWC in paper (off — T2 focus) |
| `CS2_PAPER_MAX_EVENT_TIER` | `2` | Max event tier for paper |
| `CS2_PAPER_UNIT_STAKE` | `1.0` | Flat units per paper bet |
| `ODDS_API_IO_BOOKMAKERS` | `Thunderpick,GG.bet,Betway,1xbet` | Requested books; plan may cap at 2 |
| `ODDS_API_IO_EVENT_WINDOW_HOURS` | `36` | Event-match window for odds lookup |
| `CS2_LATE_ODDS_ENABLED` | `1` | Attach first market on unpriced rows |
| `CS2_LATE_ODDS_MAX_LOOKUPS` | `12` | Unpriced-row lookups per 15-minute cycle |
| `CS2_LATE_ODDS_RETRY_MINUTES` | `45` | Backoff before retrying an unpriced row |
| `CS2_CLOSE_ODDS_ENABLED` | `1` | Closer-to-start CLV snapshots |
| `PANDASCORE_*` | optional | Fixture/results API |
| `DATA_WINDOW_3M` / `6M` | 90 / 180 days | Rolling stat windows |
| `CACHE_TTL_HOURS` | `24` | SQLite HLTV response cache TTL |
| `TRAINING_LOOKBACK_DAYS` | `365` | Retrain lookback |
| `MAX_PIPELINE_MINUTES` | `90` | Scheduled run timeout ceiling |
| `PREDICTION_TIMEZONE` | `Europe/Helsinki` | Local schedule timezone |
| `PREDICTION_RUN_HOUR` / `_MINUTE` | `8` / `0` | Morning prediction clock |
| `PREDICTION_EVENING_ENABLED` | `1` | Second daily predict cycle |
| `PREDICTION_EVENING_HOUR` / `_MINUTE` | `18` / `0` | Evening cycle (skips already-logged matches) |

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
