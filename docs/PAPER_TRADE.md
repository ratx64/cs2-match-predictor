# CS2 paper trade / accuracy tracking

**Archived 28 December 2026.** Paper trading is stopped. This page documents the gates that were live. The market beat the model on priced matches; see [`research/independent-audit-2026-12-21.md`](../research/independent-audit-2026-12-21.md).

## Predict vs paper

| Layer | Policy |
|-------|--------|
| **Predict** | Broad pro slate by default (all tiers; rank/star gates off). See `CS2_MAX_EVENT_TIER` / `CS2_MAX_TEAM_WORLD_RANK`. |
| **Paper bet** | Subset with **market odds + edge**. Soft conf floor. **Focus = T2** (T1 off by default; T3 never paper). Judge ROI on the focus slice, not overall T3-heavy accuracy. |

## What we log

Each prediction can store:

- Opening market odds (`team_a/b_decimal_odds`, `winner_decimal_odds`)
- Edge vs market (`edge`, `market_implied_winner`)
- `should_bet` only when **all** paper gates pass:
  - conf ≥ `CS2_PAPER_MIN_CONFIDENCE` (default **0.55** — soft floor)
  - **T1 conf** ≥ `CS2_PAPER_T1_MIN_CONFIDENCE` (default **0.60** — majors/EWC need a stronger pick)
  - event tier ≤ `CS2_PAPER_MAX_EVENT_TIER` (default **2**)
  - **T1 excluded** by default (`CS2_PAPER_ALLOW_TIER1=0`) — early T1 paper was dog-hunting; set `=1` to re-include majors/EWC
  - market **edge** ≥ `CS2_PAPER_MIN_EDGE` (default **0.03**) — primary filter
  - decimal odds on predicted side in **[`CS2_PAPER_MIN_DECIMAL_ODDS`, `CS2_PAPER_MAX_DECIMAL_ODDS`]** (default **1.01–2.00** — blocks long-shot underdogs that drove early 0/5 paper)
- Flat unit paper stake (`paper_stake_units`, default **1.0**)
- On result: `paper_pnl_units` and `paper_settled_at`
- Closer-to-start odds (`closing_decimal_odds`, `clv`) when a snapshot lands in the 2-hour pre-start window. **Diagnostic only** — paper P&L and `should_bet` still use the call-time `winner_decimal_odds`.

## Report

```bash
cd /path/to/cs2-match-predictor
.venv/bin/python scripts/accuracy_pnl_report.py
.venv/bin/python scripts/accuracy_pnl_report.py --export logs/paper_ledger.csv --json
.venv/bin/python scripts/weekly_roi_report.py --print-only
```

Weekly Telegram/email (timer Mon 09:15):

```bash
systemctl status cs2-weekly-roi.timer
```

### Full global history backtest (not just live bot picks)

**A) Dataset features (may be optimistic / leaky):**
```bash
.venv/bin/python scripts/backtest_historical.py
# ~93% historically — upper bound only
```

**B) Pre-match-only features (live-aligned — preferred truth):**
```bash
.venv/bin/python scripts/backtest_prematch.py
# Elo/form/H2H/rest from prior results only
# Outputs: logs/prematch_backtest/prematch_summary.json
#          logs/prematch_backtest/prematch_predictions.csv
```

### Historical paper simulation (fast — past resolved predictions)

```bash
# Prefer real odds when present; else synthetic book price from model conf
.venv/bin/python scripts/simulate_paper.py --odds-mode both --label hist_default

# Date window + stricter gates
.venv/bin/python scripts/simulate_paper.py \
  --from 2025-01-01 --to 2026-08-10 \
  --min-conf 0.75 --min-edge 0.05 --odds-mode synthetic --label conf75

# Real odds only (empty until live logging fills history)
.venv/bin/python scripts/simulate_paper.py --odds-mode real --label real_only

# Outputs: logs/paper_sims/<label>_ledger.csv | _equity.csv | _summary.json
```

**Note:** Most historical rows currently have **no book odds**. `synthetic` invents prices from model confidence with juice — useful for accuracy×price stress tests, **not** true CLV. Live paper still needed for market truth.

## Closer odds / CLV

The morning predict run is ~08:00 Helsinki. A second cycle at **18:00** logs only **new** matches (already-logged match IDs are skipped). Call-time odds are still usually not close.

A 15-minute job:

- **Late / opening odds:** unresolved rows with no `winner_decimal_odds` get a lookup. The **first** market that appears is the paper take (`winner_decimal_odds` / `edge` / `should_bet`). Already-priced rows are never overwritten.
- **Closer odds / CLV:** unresolved *priced* rows whose `match_start_ts_utc` is within **2 hours before start** (plus 5 minutes grace). It overwrites only when the new capture is closer to start.

- `clv = (taken / close) - 1` on the **predicted side** (`team_a` if `pred_prob >= 0.5`, else `team_b`)
- Paper settlement still uses `winner_decimal_odds` at call
- Cap 12 Odds-API.io lookups per cycle; paper rows first
- Rows logged without a start get one recent-date lookup so the event start can be stored; leftover unresolved rows from older days are skipped

Do not retune gates or raise stakes from CLV until the T2 paper sample is large enough.

## Success criteria (before real money / paid picks)

- ≥ **100** resolved paper bets (`should_bet=1` with odds)
- Paper **ROI > 0** after juice (unit P&L)
- Brier on that slice **&lt; ~0.22**
- Track for **4–8 weeks** of live slate

## Env knobs

| Variable | Default | Meaning |
|----------|---------|---------|
| `CS2_PAPER_MIN_CONFIDENCE` | `0.55` | Soft min conf (T2+) |
| `CS2_PAPER_T1_MIN_CONFIDENCE` | `0.60` | Min conf for T1 majors/EWC |
| `CS2_PAPER_MIN_EDGE` | `0.03` | **Primary** gate: model − market fair edge |
| `CS2_PAPER_MAX_DECIMAL_ODDS` | `2.00` | No long-shot paper sides |
| `CS2_PAPER_MIN_DECIMAL_ODDS` | `1.01` | Optional chalk floor |
| `CS2_PAPER_ALLOW_TIER1` | `0` | Allow T1 majors/EWC in paper (off — focus T2) |
| `CS2_PAPER_FOCUS_EVENT_TIER` | `2` | Tier used for weekly “focus slice” judgment |
| `CS2_PAPER_FOCUS_MIN_CONFIDENCE` | `0.55` | Conf floor for focus-slice accuracy |
| `CS2_PAPER_UNIT_STAKE` | `1.0` | Units per paper bet |
| `CS2_PAPER_MAX_EVENT_TIER` | `2` | Max event tier for paper |
| `CS2_CLOSE_ODDS_ENABLED` | `1` | Snapshot closer-to-start odds (CLV) |
| `CS2_CLOSE_ODDS_INTERVAL_MINUTES` | `15` | Snapshot job interval |
| `CS2_CLOSE_ODDS_MAX_HOURS_BEFORE` | `2` | Start of the closer-odds window |
| `CS2_CLOSE_ODDS_GRACE_MINUTES_AFTER` | `5` | Keep capturing this long after start |
| `CS2_CLOSE_ODDS_MAX_LOOKUPS` | `12` | Odds-API.io lookups per close-odds cycle |
| `CS2_LATE_ODDS_ENABLED` | `1` | Attach first market on unpriced rows + paper re-eval |
| `CS2_LATE_ODDS_MAX_LOOKUPS` | `12` | Unpriced-row lookups per cycle |
| `CS2_LATE_ODDS_RETRY_MINUTES` | `45` | Backoff before retrying an unpriced row |
| `PREDICTION_EVENING_ENABLED` | `1` | Second daily predict cycle |
| `PREDICTION_EVENING_HOUR` | `18` | Evening cycle hour (prediction timezone) |

Historical rows without odds contribute to **accuracy only**, not paper P&L.
