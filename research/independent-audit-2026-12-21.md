# Independent investigation of the CS2 Match Prediction Engine

**Audit date:** 2026-12-21  
**Code under audit:** git `7d23a01e04a690e3f475ae02a75d05c4980b3c7a` (`main`)  
**Materials inspected:** repository source, `datasets/*.csv`, live `database.db`, `models/*`, `logs/*`, systemd units, README / PAPER_TRADE  
**Materials not claimed:** HLTV HTML at scrape time, Odds-API.io historical ticks, Pinnacle closing books, PandaScore historical plan data, independent sealed holdout  
**Recompute:** `.venv/bin/python research/recompute_audit_stats.py` → `research/audit_metrics_2026-12-21.json`  
**External literature (partial, cited):** [`research/external-literature-2026-12-21.md`](external-literature-2026-12-21.md) — 23/24 claims retained after verification; no CS2-era peer-reviewed winner-market efficiency paper and no esports Shin study were found.

This is an adversarial audit. Documentation is treated as a hypothesis. Published model metrics are treated as a hypothesis. Positive paper ROI is treated as a hypothesis. Numbers below are from direct recomputation unless labelled otherwise.

---

## Deliverable 1 — Executive research conclusion

### What is actually known

1. **The saved LightGBM “92% accuracy” is not a pre-match forecast.** The preferred training pair is `cs2_newestcombinedmatches_team1_reference_reduced.csv` + `newest_ts_ds.csv`. The timeseries adapter maps **this-match** HLTV box score (`team1_rating_3`, `team1_adr`, `team1_kills`, opening kills, clutches) into columns named as if they were 3-month pre-match features. On 8,226 rows, sign-of-`rating_3`-diff predicts the winner at **94.7%** (corr 0.78). Same-match ADR 90.5%, kills 92.1%. The 5-game rolling columns in the same file are approximately pre-match (sign-acc ~54–55%) and are **not** what the trainer prefers.

2. **The reference Kaggle file is a scrape-time snapshot, not a point-in-time 3-month window.** The dataset author warns that team ADR/rating columns are **current** team statistics applied to matches from May 2024–October 2025. Empirically, 99 of 176 teams with ≥5 appearances have a **single constant** `team1_avg_RATING`. Sign-acc of `diff_avg_RATING` is 55.6% (corr 0.12) — a weak leaked ranking, not a box score.

3. **The two files are not de-duplicated.** Match IDs live in different namespaces (`hltv_match_*` vs stats URLs). About 2,050 date+pair matches appear twice. Training rows 11,625 ≈ both sources after lookback. LightGBM can latch onto the leaky timeseries copy.

4. **The map model is not trained on map results.** `_expand_to_map_rows` copies each match onto all 7 maps in `CS2_MAPS` and keeps the **match** winner label. `cs2_all_tiers_games.csv` has real map outcomes through 2026-12-19 and is ignored whenever the preferred pair exists.

5. **Live serving does not produce the features the model was trained on.** With PandaScore configured, `get_upcoming_matches` returns PandaScore fixtures and `_minimal_team_bundle` fills empty `stats_3m`, `players_*`, `map_stats`, `h2h`. Last 400 unique resolved live rows: **0%** nonzero for rating/ADR/KD/form/opening/H2H. `team_elo_diff` is nonzero on 47.8%. `market_implied_prob` is often stored (70.8%) and is **not** in `FEATURE_COLUMNS`.

6. **Live forecasts are worse than a coin flip over the full log, and worse than the book on priced matches.** Unique resolved named matches n=3,476: accuracy **48.85%**, Brier **0.262**, log loss **0.720** (constant-0.5 is Brier 0.25 / log loss 0.693). On 836 priced matches, multiplicative-devig market: acc **65.43%**, Brier **0.213**; model on the same rows: acc **56.82%**, Brier **0.245**. Last 30 days: model 57.0% overall, 60.1% on priced; market **65.6%**.

7. **A chronological Elo on unused map/series results already matches the honest historical backtest.** On `cs2_all_tiers_games.csv` series (`is_total=1`), Elo K=24, n=6,971, 2023-01-10 → 2026-12-19: acc **58.3%**, Brier **0.236**, AUC **0.618**. The repo’s own prematch-only backtest is 62.75% / Brier 0.229. Those numbers are the live-aligned ceiling of the current feature philosophy.

8. **Paper betting is not evidence of an edge.** n=25 settled, 13–12, −2.22u, ROI **−8.9%**, bootstrap 90% CI **[−38%, +20%]** includes 0. T2 subset n=17, +15% ROI, CI includes 0. CLV n=4, mean −0.36%. Go-live bar of ~100 T2 settled bets is not met.

9. **Operational logging works.** systemd, SQLite WAL, nightly backup, paper settlement arithmetic, and weekly ROI JSON are consistent with the database. That is application reliability, not forecast validity.

### What remains unproven

- Whether a **leak-free** player/map/veto feature set beats Elo + market on a sealed chronological test.
- Whether T2 CS2 books contain a **repeatable** inefficiency after vig, execution, and selection bias.
- Whether HLTV player pages, as currently parsed, can populate opening/utility/HS/clutch **pre-match**. Apr–May 2026 HLTV-path logs still had those columns at 0.
- Glicko-2, Bradley–Terry, CatBoost, and hierarchical Bayes were **not** fitted in this audit. They are not assumed better.

### Most consequential risks

1. Acting on 92% / 0.05 Brier as if they were live skill.
2. Treating model−market “edge” as expected value while live probabilities are overconfident (80%+ band: mean p 0.83, empirical 0.50, n=76).
3. Raising stakes or loosening paper gates on n=17 T2 bets.
4. Nightly retrain on the same leaked CSVs through 2025-10-16, with live 2026 results never entering training.

### Is the current approach worth continuing?

**The application layer (schedule, odds attach, ledger, backups) is worth keeping. The trained LightGBM stack is not.** An independent researcher would not rebuild this feature mapper, this map model, or this calibration. They would start from match results + a rating system + contemporaneous odds, and would refuse to deploy until the model beat a market baseline on a sealed walk-forward.

---

## Deliverable 2 — Evidence and source register

Evidence quality: **A** = recomputed from local files; **B** = source code as executed; **C** = vendor/author documentation; **D** = external research (may not transfer to this CS2 book).

| # | Claim | Primary source | Date | Quality | Corroboration | Contradictory evidence | Remaining uncertainty |
|---|---|---|---|---|---|---|---|
| 1 | Timeseries `team1_rating_3` / ADR / kills are this-match box scores | `datasets/newest_ts_ds.csv`; mapping in `model.py` `_prepare_timeseries_dataset` | file through 2025-10-16; code `7d23a01` | A+B | Sign-acc 94.7/90.5/92.1%; dataset agent reconstruction of roll5 **excludes** current | Roll5 columns are pre-match | Exact HLTV page those columns were scraped from |
| 2 | Trainer prefers leaky timeseries + snapshot reference | `model.py` `_resolve_dataset_paths` preferred_pairs | 2026-12-21 | B | Metadata training_rows=11625 | README says rolling stats “match live inference” | — |
| 3 | Reference ratings are scrape-time, not PIT | [Kaggle dataset page](https://www.kaggle.com/datasets/griffindesroches/cs2-hltv-professional-match-statistics-dataset) author warning; 65.8% of frequent teams have one rating | 2025-11-17 warning | A+C | Mean rating 1.071 vs 1.066 on win/loss | Weak 55.6% sign-acc could still be a noisy pre-match rank | Career vs 3-month HLTV window unknown |
| 4 | Reference `team1_reference_reduced` has swapped teams + inverted labels on 3,192/7,033 rows | comparison to `cs2_newestcombinedmatches.csv` | local files | A | `score_team1>score_team2` on every reduced row including `team1_win_flag=0` | Unverified whether original file is itself winner-oriented | Need original scrape notebook |
| 5 | Live features are zeros except Elo | `features_json` in `database.db`; `main.py` `_minimal_team_bundle`; `data_fetcher.py` PandaScore short-circuit | 2026-06+ | A+B | Last 400 unique: 0% rating/ADR/KD | Apr–May 2026 had some HLTV rating diffs | Whether disabling PandaScore would populate HLTV stats today |
| 6 | Saved eval acc 0.9204 / WF 0.9289 | `models/cs2_match_predictor_metadata.json` | trained 2026-12-21 | A | historical_backtest 0.9328 | prematch_backtest 0.6275; live 0.4885 | WF still uses leaked features |
| 7 | Live model < market on Brier | SQLite priced unique n=836 | 2026-12-21 recompute | A | 30d priced n=489 same ranking | Priced subset is selected (24% coverage; Oct 2026 zero odds) | Shin vs multiplicative vig; only Thunderpick+GG.bet |
| 8 | Paper ROI CI includes 0 | `should_bet=1` rows; 20k bootstrap seed 42 | 2026-12-21 | A | weekly_roi_report.json matches | T2 +15% point estimate | True long-run ROI unknown |
| 9 | HLTV Rating 2.1/3.0 is a descriptive index | [HLTV Rating 2.1](https://www.hltv.org/news/40051/introducing-rating-21) 2024-10-14; [Rating 3.0](https://www.hltv.org/news/42485/introducing-rating-30) 2025-08-20 | 2024–2025 | C | No HLTV claim that rating is a pre-match win model | Using lagged rating as a feature can still have value | Transfer to betting unproven |
| 10 | Honest CS2 pre-match ML ~60–63% | Rocha 2026 holdout acc 0.6293 AUC 0.6828; Bezvoda 66% logit; UCT 2024 XGB 62.7%; Esports Oracle leak-free ~59% | 2024–2026 | D | Repo prematch 62.75%; Elo 58.3% | IEEE 2025 92% and COMSYS RF 85% look like in-match leakage analogues | Different slates/tiers |
| 11 | CLV is a skill metric; T2/T3 close is weak | [SkinBetHub CS2 CLV](https://www.skinbethub.com/blog/closing-line-value-cs2) 2026-10; StatPair football CLV 25,007 matches; Cito Pinnacle CS2 h2h close vig ~5.12% | 2025–2026 | D | Standard betting practice | T2/T3 thin liquidity explicitly weakens CLV | This project has n=4 paper CLV |
| 12 | Proper scores: Brier and log loss | Gneiting & Raftery, JASA 2007, [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437) | 2007 | D | Used in this audit | Accuracy is not a proper score | — |
| 13 | PandaScore historical stats from €400/game/month; betting via sales | [pandascore pricing](https://www.pandascore.co/pricing); [plan reference](https://developers.pandascore.co/docs/plan-reference) | 2026 | C | Free plan is fixtures | Competitor pricing pages | Exact contract of this VPS token unknown |
| 14 | ektarr games CSV is CC BY-SA 4.0, through 2026-12-19 | [Kaggle ektarr](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches) | 2026-12-19 | C | Local file 24,995 rows | Player box scores are post-map | Entity IDs unstable (`teams.csv` 23,624 IDs / 1,009 names) |
| 15 | Extra CS stats add little vs a rating | UCT 2024: TrueSkill 57.0% AUC 0.60; XGB 62.7% LAN; ~100 extra stats +0.5pp vs 7 features ([hdl.handle.net/11427/40887](https://hdl.handle.net/11427/40887)) | 2024 | D | Hugging Face CS2 map XGB 58.8% vs map Elo 59.2% on 2026-11-06…12-01 (n=1,411); VRS-points logistic AUC 0.627 vs XGB 0.620 | Gain share ≠ ablation | Different maps vs series grain |
| 16 | Walk-forward CS2 logit ≈ GBM | [loporlp/cs2-predictor](https://github.com/loporlp/cs2-predictor): logistic mean log-loss 0.621 / acc 0.656 vs XGB 0.622 / 0.653 (12,809 test rows, 5×60-day folds) | 2026 | D | Repo prematch 62.8% | No Elo-only ablation in that README | Selection of folds not independently rerun here |
| 17 | HLTV ToS bar scrape and ML training without consent | [HLTV Terms](https://www.hltv.org/terms) effective 2026-11-25 | 2026-11-25 | C | Matches Camoufox use in this repo | CC0 Kaggle wrapper does not waive HLTV database rights | Enforcement and personal-use scope untested |
| 18 | PandaScore stats plans are non-betting | [PandaScore pricing / T&Cs](https://www.pandascore.co/pricing) | 2026 | C | Free fixtures 1k req/h; historical from €400/game/month | Betting products via sales | This VPS token’s plan not inspected |
| 19 | Valve VRS is an open 180-day Glicko pipeline | [ValveSoftware/counter-strike_regional_standings](https://github.com/ValveSoftware/counter-strike_regional_standings) | 2026 | C | Seeds from prize money / opponents / LAN, then Glicko | No LICENSE file on the repo | Official cadence only “periodic” |
| 20 | ~100 paper bets cannot prove a small edge | Chance null: 54% of 100 is p≈0.21; 2% WR edge needs ~3,800–4,000 bets at 80% power; −110 vig null is stricter ([datafield.dev ch.8](https://datafield.dev/sports-betting-textbook/part-02/chapter-08/)) | 2025–2026 | D | This audit’s ROI CI on n=25 | i.i.d. assumption; peeking invalidates p | Exact n depends on odds variance |
| 21 | No CS2-era peer-reviewed winner-market efficiency paper found | Literature pass coverage notes | 2026-12-21 | D | CS:GO parimutuel RFLB (Dagaev–Stoyan 2020); cash FLB (Sweeney 2021; Li 2024 paywalled) | Student theses vs books exist | Bias sign depends on parimutuel vs cash and tier |
| 22 | Shin de-vig is better in traditional sports; untested in esports | Štrumbelj 2014 IJF; football Pinnacle CLV Shin intercept −0.4% vs −0.9% proportional | 2014 / 2025 | D | This repo uses multiplicative only | No esports Shin comparison found | Transfer to Thunderpick/GG.bet unknown |

---

## Deliverable 3 — Forensic technical audit

### Verified defects (priority)

**P0 — Temporal leakage in the production model.**  
`_prepare_timeseries_dataset` coalesces `diff_rating_3` then `_diff_rating_3` = `team1_rating_3 − team2_rating_3`. Those columns are the match that is being labelled. Same for ADR, KD, opening duels, swing/utility, KPR, clutches. Walk-forward evaluation does not remove this: it only trains on earlier **rows**.

**P0 — Training–serving skew.**  
Live PandaScore path (`data_fetcher.get_upcoming_matches` → `_minimal_team_bundle`) never fills the 20 player/map fields. Missing values become 0.0 (`_safe_float`, `fill_null(0.0)`). The model at inference is isotonic-calibrated on leaked box scores, then queried with a near-zero vector plus occasional stale Elo.

**P0 — Map model label is the series winner.**  
`_expand_to_map_rows` replicates the match row × 7 maps. Series DP then treats those probabilities as map win probabilities and blends 35% into display confidence (`main.py` map_weight=0.35). README Bo3 example is not what is stored.

**P1 — Preferred datasets skip the only file with 2026 results.**  
`cs2_all_tiers_games.csv` runs to 2026-12-19. Lookback is relative to dataset max date (2025-10-16), so nightly retrain cannot see live results even if that file were used.

**P1 — Calibration refit on all X, y.**  
Holdout metrics use chronological 80/20, then `calibrated_model.fit(X, y)` on the full leaked matrix. Isotonic on leaked scores produces 92% confidence mass in the 80+ band of the historical backtest (n=7,882, acc 0.978). Live 80+ is n=76, acc 0.50.

**P1 — Duplicate observations.**  
2,050 date+pair overlaps kept; 89 live `match_id`s duplicated (morning does not skip logged matches). Accuracy reports de-dupe; paper settlement does not conceptually need to (no duplicate paper), but probabilities for the same fixture can disagree (example `2394109`: 0.38 then 0.68).

**P1 — Reference reduced file label/swap bug.**  
3,192/7,033 rows have team names and scores swapped vs the unreduced file; `team1_win_flag=0` still has `score_team1 > score_team2`. Elo built on this frame is contaminated.

**P1 — Feature names do not mean the same thing in train vs live.**  
Examples: `adr_diff_6m` is a copy of 3m ADR in the reference adapter; `recent_form_win_pct_diff` is `diff_past3/100` or roll5 **rating** in training vs last-10 map win rate live; `ranking_tier_diff` is winrate buckets vs world-rank buckets; `roster_stability_diff_days` is `-diff_rating_std * 100` vs days.

**P1 — Elo snapshot stale, unaliased, process-cached.**  
Snapshot ends 2025-10-16. `normalize_team_name` is alnum-only (no NAVI/Natus Vincere table). `@lru_cache` on snapshot load is not cleared after nightly retrain. Unknown teams → Elo 1500 → diff 0.

**P2 — Odds: consensus fair vs best price.**  
Fair probability averages per-book multiplicative de-vig; stored decimal odds are `max` across books. Edge is model_p − consensus fair, executed at best_of_two_books. Shin’s method is not implemented. Only Thunderpick and GG.bet are allowed on the live key (HTTP 403 otherwise).

**P2 — Paper confidence vs match-level edge.**  
Call-time paper uses blended series display probability; edge uses match-level probability. Late odds attach can flip `should_bet` using `max(p, 1-p)` while the stored pick is `pred_prob >= 0.5`.

**P2 — CLI “BET” is model `should_bet` (conf≥0.65 or edge≥0.07), not paper gates.** Telegram uses `paper_ok`.

**P2 — Settlement name mismatch.**  
10 unique resolved rows have `actual_winner` outside `{team_a, team_b}` after case fold (`ex-6666` vs `6666`, rebrands). Counted as misses. Paper not implicated in those 10.

**P3 — Hardcoded map pool includes Anubis, omits Train.** 2026 Active Duty drift.

### Suspected defects

- `team1_totalwinrate` may include current/later HLTV period results (sign-acc 65.4%; not equal to prior-CSV reconstruction).
- Map win% columns (`team1_mirage`, …) may be career-to-date including this match.
- Same-day Elo updates in prematch backtest.
- PandaScore opponent order vs odds home/away on name collision.
- `DATA_WINDOW_3M` computed at import time.

### Untested assumptions

- Current HLTV HTML still matches player-stat parsers.
- Odds-API.io 36h window + name match false-positive rate (academy vs main).
- Whether `CalibratedClassifierCV` uses sklearn `ensemble=True` default (either way, fit on leaked scores).
- Execution: whether Thunderpick/GG.bet limits would have filled the paper prices.

### README vs code vs production

| Documented | Observed |
|---|---|
| “rolling stats that match live inference” | Live zeros; training uses this-match and scrape-time stats |
| ~20 match-level features from HLTV | 24 FEATURE_COLUMNS; most unused live |
| Per-map model / series aggregation | Map rows share match label; live blend 65/35 |
| 92% / walk-forward 93% | Leaky; honest prematch 62.75%; live 48.9% all-time |
| Weekly Kaggle refresh + retrain | Retrains on dumps ending 2025-10-16 |
| Paper edge ≥ 3% is a value bet | Edge is vs miscalibrated leaked model |

---

## Deliverable 4 — Data research report

### Sources actually on disk

| Source | What it really is | Coverage | PIT reconstructable? | License | Use |
|---|---|---|---|---|---|
| griffin reference | HLTV match list + **scrape-time** player/team stats | 7,033 matches, 2024-05-15 → 2025-10-16 | **No** for ratings | CC0 (Kaggle); HLTV ToS still apply to scrape | Do not train winner models on `avg_RATING`/`avg_ADR` |
| griffin timeseries | This-match box score **plus** roll5 | 8,226, 2024-04-24 → 2025-10-16 | Roll5 **yes**; box score **no** | Kaggle “Unknown” | Roll5/results only |
| ektarr games | Map + series results, post-map player lines, lineups | 24,995 rows / 11,812 matches, 2023-01-10 → 2026-12-19 | Results **yes**; player ADR **no** (post-map) | CC BY-SA 4.0 | Best local results table |
| Live SQLite | Predictions, odds, paper, CLV | 2026-04-14 → 2026-12-21 | As logged | Internal | Evaluation ledger |
| PandaScore (live) | Upcoming fixtures, ids, optional lineup | Now | Historical stats **not** on free/fixtures plan | Vendor; historical from ~€400/game/month; betting via sales | Fixtures only |
| Odds-API.io | Live moneylines, 2 books | Sparse; **October 2026 empty** | No historical ticks stored except logged open/close | Vendor | Open/close snapshots |
| Valve VRS snapshot | Periodic ranking JSON | gitignored live file | Monthly official | Valve | Rank feature if dated |
| HLTV scrape (Camoufox) | Intended player/map/H2H | Bypassed when PandaScore returns matches | Possible if pages archived | HLTV ToS | Not what production uses |

### What cannot be reconstructed

- True pre-match HLTV 3-month player stats for 2024–2025 (reference file overwrote them with scrape-time values).
- Historical best-odds ladders and Pinnacle closes (not logged; Pinnacle public API closed July 2025).
- Round-level economy / utility / opening duels as PIT series (ektarr has post-map openings only).
- Join of live 2026 predictions to griffin dumps (0 date overlap, 0 id overlap).

### Best achievable architecture on a modest VPS

1. **Canonical results table** from ektarr (refresh) + live settled SQLite + optional HLTV results pages: match_id, map_id, datetime, team_ids, lineups, scores. Store source + ingest timestamps.
2. **Entity table** with alias graph (NAVI/Natus Vincere, G2/G2 Esports). `teams.csv` is not a stable join key.
3. **Point-in-time ratings** computed only from prior results (Elo or Glicko-2), snapshotted before each match.
4. **Odds ledger** as first-class: book, timestamp, both sides, event_start. Do not overwrite opening with close.
5. **Do not buy** PandaScore Historical (€400+/mo) or GRID until a leak-free Elo+market baseline is beaten. Free PandaScore fixtures are enough for the slate.
6. Optional later: lagged player stats from HLTV **only** if the scrape stores the as-of date and excludes the current match.

**Licensing constraint (not optional).** HLTV Terms (25 Nov 2026) grant a personal limited license and prohibit commercial exploitation, scraping except search-engine robots.txt, and text-and-data mining / ML training without prior written consent, asserting sui generis rights over results, stats, rankings, and ratings. PandaScore stats-plan T&Cs forbid building odds products on those plans and require “Source: PandaScore”. Valve VRS code/data has **no LICENSE file** on the inspected GitHub pages. Continuing Camoufox→HLTV training is a legal risk independent of statistical validity. Prefer ektarr (CC BY-SA 4.0) results, live settlement, dated VRS if reuse is later clarified, and odds you are contracted to store.

Kaggle griffin files are useful as a **results calendar** after stripping rating columns. They are not a feature store. The CC0 Kaggle wrapper does not erase HLTV’s database claim.

---

## Deliverable 5 — Independent experimental design

### Principle

Fit, calibrate, and test on strictly earlier information. Do not tune on the final test window. Report proper scores before ROI.

### Data freeze

- Results: `cs2_all_tiers_games.csv` `is_total=1` plus live SQLite outcomes, deduped by (date, sorted team pair, event).
- Features at time t: only matches with `datetime < t`, plus odds with `odds_ts < t` and `odds_ts < match_start`.
- Sealed test: last complete competitive period (pre-register: e.g. 2026-10-01 → 2026-12-21 **or** the next 8 weeks after this audit). Do not peek.

### Chronological protocol

1. Expanding or sliding walk-forward, test windows of ~6–8 weeks.
2. Inside each train window: 70% fit / 15% calibrate / 15% model-select. Calibrator never sees the test window.
3. Minimum train: 2,000 series before first test fold.
4. Separate T1 / T2 / T3. Do not pool for the headline number without reporting mix.

### Models to compare (only run what is coded; others are specified, not claimed)

| ID | Model | Status this audit |
|---|---|---|
| M0 | Constant team1 base rate | Computed on ektarr (0.558, Brier 0.247) |
| M1 | Coin 0.5 | Live Brier 0.25 reference |
| M2 | Chronological Elo K∈{16,24,32} | **Run** K=24 |
| M3 | Glicko-2 | Specified, **not run** |
| M4 | Bradley–Terry (iterative) | Specified, **not run** |
| M5 | L2 logistic on Elo + form + H2H + rest + ranks | Specified; repo prematch GBM is a cousin (**run by repo**, 62.75%) |
| M6 | Production LightGBM | **Evaluated live**; training metrics rejected |
| M7 | CatBoost on leak-free features | Specified, **not run** |
| M8 | Market multiplicative-devig | **Run** on live priced subset |
| M9 | Market + Elo residual | Specified, **not run** |

### Metrics

- Brier, log loss (Gneiting & Raftery 2007), ROC-AUC, pick accuracy (secondary).
- Calibration: reliability diagram; intercept/slope of `y ~ p`.
- Discrimination by odds bucket and tier.
- Paired Diebold–Mariano or bootstrap of Brier difference vs market, block-bootstrap by event.
- Multiple testing: pre-register the market comparison; treat feature ablations as exploratory.

### Sample size for betting claims

Paper P&L at avg odds ~1.80 has payoff sd on the order of 0.9u. For a 90% CI on ROI of width ±5pp, n ≈ (1.645×0.9/0.05)² ≈ **880** independent bets. For 80% power to detect +5% true ROI vs 0 at 5% one-sided, n is the same order (**several hundred to ~1,000**), not 100. The repo’s ~100 T2 bar is a **minimum to start talking**, not a proof threshold. n=25 cannot distinguish −9% from +20%.

### Acceptance (see Deliverable 10 for the ladder)

Forecasting: model Brier **strictly below** market Brier on the sealed priced test, with bootstrap 90% interval on ΔBrier excluding 0.  
Betting: sealed paper or frozen-gate replay with n≥300, ROI CI excluding 0 **and** mean CLV>0 vs a documented close, after vig.

### Failure / inconclusive

Failure: ΔBrier vs market ≥ 0, or leakage reappears.  
Inconclusive: n_priced < 400 or odds coverage < 40% of T1/T2.

---

## Deliverable 6 — Model comparison

**No Glicko, CatBoost, or new logistic was trained in this audit.** Comparison uses (a) production live log, (b) repo backtests as labelled, (c) one independent Elo walk on ektarr.

| System | n | Acc | Brier | Log loss | AUC | Notes |
|---|---:|---:|---:|---:|---:|---|
| Constant 0.5 | — | 0.50 | 0.250 | 0.693 | 0.50 | Proper-score baseline |
| Ektarr team1 base rate | 6,971 | 0.558 | 0.247 | — | — | Home-like listing bias |
| Elo K=24 on ektarr series | 6,971 | 0.583 | 0.236 | 0.664 | 0.618 | Independent, chronological |
| Elo 2026 subset | 2,667 | 0.593 | 0.236 | — | — | |
| Elo last ~30d | 255 | 0.616 | 0.229 | — | — | Small window |
| Repo prematch GBM (Elo/form/H2H/rest) | 9,689 | 0.628 | 0.229 | — | 0.598 | Leak-free features; not live |
| Repo historical GBM (dataset features) | 9,156 | 0.933 | 0.048 | — | 0.985 | **Rejected — leakage** |
| Saved LightGBM eval | 2,325 holdout | 0.920 | 0.057 | 0.185 | 0.979 | **Rejected — leakage** |
| Live model all unique | 3,476 | 0.489 | 0.262 | 0.720 | 0.541 | Worse than 0.5 on proper scores |
| Live snapshot-Elo (0.5 if missing) | 3,476 | 0.546 | 0.258 | — | — | Beats the live model |
| Live model priced | 836 | 0.568 | 0.245 | 0.684 | 0.590 | |
| Market priced (mult. de-vig) | 836 | **0.654** | **0.213** | **0.614** | **0.714** | Same rows |
| Live model last 30d | 688 | 0.570 | 0.246 | — | — | Mix still T3-heavy |
| Market last 30d priced | 489 | **0.656** | **0.210** | — | — | |
| Live model last 30d priced | 489 | 0.601 | 0.240 | — | — | |

**Interpretation.** On every honest comparison, a rating or the book beats the production LightGBM. The 30-point gap between historical_backtest and prematch_backtest is the leakage gap. The further drop to live all-time is T3 mass, zero features, stale Elo, and possible early-period bugs — not a reason to trust 92%.

Literature in the same honest band:

- Rocha (2026) leak-free logit 62.9% / AUC 0.68.
- UCT 2024: standalone TrueSkill 57.0% (AUC 0.60) beating HLTV rank and Elo; XGB 62.7% on LAN; ~100 extra statistics added ~0.5pp versus seven top features.
- Hugging Face CS2 map-winner (chronological 2026-11-06 to 2026-12-01, n=1,411): calibrated XGB acc 58.8% / log-loss 0.670 versus online map Elo 59.2% / 0.679. On the VRS-ranked slice a VRS-points logistic matched XGB on AUC (0.627 vs 0.620). Tree gain was dominated by Elo expected probability (0.39) and Elo diff (0.27); that is not an ablation.
- loporlp walk-forward (12,809 test rows, five 60-day folds): logistic slightly best (log-loss 0.621, acc 65.6%) versus XGB/GBM (~0.622, 65.2%).
- ivan-penchev CS2 Major Swiss: Bradley–Terry match Brier 0.227 with or without extra HLTV form/map stats; only a BT+VRS pick-count ensemble had a paired CI excluding zero.
- Bober-Irizar et al. (arXiv:2410.02831) compared Elo/Glicko-2/TrueSkill on 9,929 CS:GO matches but used a **random 50/50 split**, so it is not a chronological ranking.

Papers reporting 85–92% used in-game or otherwise contaminated features (COMSYS 2024 RF 85%; IEEE ISRITI 2025 logit 92%). Those numbers match this repo’s **leaky** regime, not live.

Simplest model with the strongest *reliable* evidence here: **chronological Elo** (or TrueSkill/VRS Glicko), then **market probabilities** when a price exists. A small logistic on those ratings is the next experiment. Gradient boosting is not justified until it beats both on leak-free features. Extra HLTV box-score columns are a weak substitute for a rating baseline.

---

## Deliverable 7 — Betting-market investigation

### Hypothesis

H1: The production model has a positive expected edge vs Thunderpick/GG.bet after vig.  
H2: CS2 T2 books are inefficient enough that a results-only model can beat closes.

### Evidence on H1 (this book, this log)

- De-vig is multiplicative per book, then averaged. Overround on two-way CS2 retail is typically 5–8% (Bitcoinesport 2026 sampling 5.8–8.2%; Cito Pinnacle h2h close vig ~5.12% on a small paired sample). This project does not log raw overround.
- Model mean edge on priced unique rows ≈ +7.9pp. That is overconfidence, not value: rows with model>market won **45.9%** (n=554); rows with model<market won **77.5%** (n=285).
- When model and market favorite disagree (n=405): model 41.2%, market 58.8%.
- Paper n=25, ROI −8.9%, CI includes 0. T1 n=8, −60% (August dogs). T2 n=17, +15%, CI includes 0.
- CLV n=4 paper, mean −0.36%. Unique-first CLV n=129 mean +1.4%, 90% interval includes 0. Close is GG.bet/Thunderpick, not Pinnacle. T2/T3 closes are not a sharp oracle (SkinBetHub 2026).
- Execution: first printed price is the paper take. No limit, delay, or rejection model. Odds missing 76% all-time, 100% in October 2026, 29% of T2 in the last 30 days.

H1 is **not supported**. The model is fading a better forecast.

### Evidence on H2 (external + this log)

- **No CS2-era peer-reviewed winner-market efficiency paper was found.** CLV-as-skill tests inspected in the literature pass are football (Pinnacle/Buchdahl-class). Transfer is a hypothesis.
- CS:GO **parimutuel** (csgopositive, Dagaev–Stoyan 2020 / HSE WP 2019): reverse favourite-longshot; underdog share strategies profitable after 5% commission on top-30 teams through 2018. That market structure is not Thunderpick/GG.bet.
- CS:GO/Dota **cash** books (Sweeney et al. 2021; Li et al. 2024, partly paywalled): classic favourite-longshot, especially heavy and European underdogs; bias also varies by title and tier. Numeric returns in blogs were not verified in the Sweeney PDF.
- Shin implied probabilities beat multiplicative overround in traditional team sports (Štrumbelj 2014); the Shin advantage shrinks in larger markets. **No esports Shin vs multiplicative study was found.** This repo uses multiplicative de-vig only.
- Football: beating Pinnacle no-vig close tracked realised return ~1-for-1 (slope 1.02, 95% CI 0.93–1.12 on 98,493 closes). That is soccer.
- This log’s market favorite already hits **65%** on the priced subset. Residual inefficiency, if any, is not visible in 25 paper bets.

H2 is **open**. Bias sign in CS historically depends on parimutuel versus cash and on tier. It is not a license to fade this book’s favorite, and it is not established by this system.

Power: under a 50% null, 54% of 100 independent bets is one-sided p≈0.21. Detecting a true 2% win-rate edge at 5%/80% needs on the order of 3,800–4,000 bets. A juice null (break-even 52.4% at −110) is stricter. n=17 T2 paper is not in this range.

### Strategy evaluation (no re-optimisation)

| Slice | n | ROI | 90% CI | Verdict |
|---|---:|---:|---|---|
| All paper | 25 | −8.9% | [−38%, +20%] | Inconclusive / negative point |
| T2 paper | 17 | +15% | includes 0 | Inconclusive |
| T1 paper | 8 | −60% | excludes 0 in this sample | Small, regime-specific (Aug dogs) |
| Hist real-odds sim | 0 bets | — | — | No historical live odds under old 0.70 conf |

Do not raise stakes. Do not retune gates on this sample.

---

## Deliverable 8 — Recommended architecture

Practical for a 2–8 GB VPS, one operator.

```
HLTV results / ektarr refresh / live settlement
        │
        ▼
 raw_matches (immutable, source_ts, ingest_ts)
        │
        ├── entity_aliases
        ├── lineups (as published pre-match)
        └── odds_ticks (book, ts, yes_odds, no_odds, event_start)
        │
        ▼
 point_in_time_features(t) = Elo/Glicko(results < t)
                            + optional lagged form/H2H/rest
                            + optional dated VRS
                            + market_p if odds_ts < t
        │
        ▼
 forecast_p  (logistic or small GBM on leak-free features)
        │
        ├── evaluation_db  (immutable predictions, model_version)
        └── betting_decision(forecast_p, market, gates)  ← separate module
                    │
                    ▼
              paper_ledger (opening price frozen; CLV diagnostic)
```

**Keep:** systemd, SQLite WAL, backups, evening/late-odds attach, paper settlement math, Telegram reports, odds-api.io for two books.

**Remove:** timeseries box-score mapper; map-model ×7 with series labels; isotonic fitted on leaked scores; 24-column feature list that live cannot fill; SHAP on zeros; nightly retrain on frozen 2025 CSVs.

**Add first:** alias table; Elo (or Glicko-2) updated from **live** results every cycle; market probability as the primary forecast when present; Brier/log-loss dashboard vs market; frozen prediction rows (`INSERT` only, with `model_version`).

**Do not add yet:** CatBoost, Optuna, MLflow, PandaScore Historical, round-level telemetry, more books (key is max-2). Those are cost without a leak-free baseline.

**Market handling:** log both books’ raw odds; compute multiplicative and Shin de-vig; execute at best available; compare to close. Edge decision uses `forecast_p − fair_p` only after calibration on **leak-free** holdout.

---

## Deliverable 9 — Prioritized research and implementation roadmap

Ranked by information gained × risk reduction / cost. Do **not** start at the bottom.

| Rank | Action | Info / improvement | Evidence | Difficulty | Cost | Risk reduced |
|---|---|---|---|---|---|---|
| 1 | Stop treating 92% / historical_backtest as live skill; document leakage in README | High (decision quality) | A | Hours | 0 | Stops false go-live |
| 2 | Freeze a leak-free results table (ektarr series + live outcomes) with aliases | High | A | 1–2 days | 0 | Entity chaos |
| 3 | Serve chronological Elo (update from live results) as the production probability when no better model exists | High vs current zeros | A | 1–2 days | 0 | Train/serve skew |
| 4 | Make market_p the baseline forecast; report ΔBrier every week | High | A | 1 day | 0 | False edge |
| 5 | Disable paper until Elo or logistic **beats market Brier** on a pre-registered 8-week window, or keep paper as measurement only | High | A | Config | 0 | Bankroll |
| 6 | Point-in-time feature snapshots in SQLite (what the model saw) | Medium | B | 2–3 days | 0 | Irreproducible preds |
| 7 | Rebuild map model from ektarr `is_total=False` labels, or drop series blend | Medium | A | 2–4 days | 0 | Fake series_p |
| 8 | Fit L2 logistic on Elo+form+H2H+rest+rank; compare to Elo and market | Medium | D+A | 2–3 days | 0 | Complexity |
| 9 | Glicko-2 vs Elo ablation | Medium | D | 2 days | 0 | Unknown |
| 10 | Historical odds archive (Pinnacle-class close) only if priced T1/T2 ≥400 | Medium | D | Vendor | $$ | CLV validity |
| 11 | HLTV player-stat scrape **with as-of dates**, ablation vs Elo | Low until 8–10 done | C | High (ToS prohibit scrape/ML without consent) | Legal + ops | Maybe small lift; likely not worth it |
| 12 | TrueSkill or Valve VRS Glicko vs Elo, leak-free | Medium (UCT TrueSkill 57%; VRS logistic matched XGB) | D | 2–3 days | 0 | Rating misspecification |
| 13 | PandaScore Historical / GRID / CatBoost / Optuna | Low a priori | C | High | €€€; stats plans are non-betting | None until 8 |

Expected value of more features without (2)–(4) is approximately zero: the live vector is already empty.

---

## Deliverable 10 — Final independent verdict

### Classification

**Not technically reliable** as a probabilistic forecasting and betting engine.

The application process is up. The claimed LightGBM + isotonic + 24 HLTV features + per-map series model **does not operate as specified**, and its published accuracy is an artifact of post-match and scrape-time statistics.

A weaker, honest residual (stale Elo + favorite bias on T1/T2) is in the 57–62% band, which is **statistically similar to a simple Elo** and **inferior to the book** (65% / Brier 0.21). That residual is **not** “the LightGBM system working.”

Paper trading is **not** a demonstrated betting advantage.

### Acceptance criteria (A–H)

| | Criterion | Measurement | Evidence required | n | Accept | Fail | Inconclusive |
|---|---|---|---|---|---|---|---|
| A | Data integrity | PIT join; no this-match stats in X; unique match keys | Frozen CSV + script | All train rows | 0 leaked columns in FEATURE_COLUMNS | Any this-match box score in X | Unknown scrape semantics |
| B | Statistical validity | Walk-forward with calibrate ≠ test | Script + commit | ≥4 folds, ≥400 test/fold | Protocol followed | Same-day / post-match features | Too few folds |
| C | Forecasting | Brier, log loss vs Elo | Sealed test | ≥1,000 series | Brier < Elo and < 0.24 on mixed slate | Brier ≥ Elo | Mix shift |
| D | Calibration | Reliability; slope in [0.8, 1.2] | Binned n≥50 | ≥500 | ECE reasonable; 80% band emp in [0.7, 0.9] | 80% band emp ≤0.55 | Small high-conf n |
| E | vs market | ΔBrier model−market | Priced sealed | ≥400 priced | ΔBrier < 0, CI excludes 0 | ΔBrier ≥ 0 | Coverage <40% |
| F | Betting | ROI CI, CLV, DD | Frozen gates | ≥300 bets | ROI CI>0 **and** mean CLV>0 | ROI CI<0 or CLV≪0 | n<300 |
| G | Ops | Healthcheck, backups, no silent zero-fill of **used** features | Probes | Continuous | Missing features → skip or explicit NA | 0-fill of trained columns | — |
| H | Reproducibility | SHA, data hash, command | Manifest | — | Third party reruns ±1e-4 Brier | Cannot rerun | Missing odds history |

**Current status:** A fail, B fail, C fail vs 0.5 all-time and vs Elo/market, D fail, E fail, F fail (underpowered + negative point), G pass for process / fail for feature NA, H partial (this audit script exists; no sealed test).

A functioning app is not a successful forecast. A 62% Elo is not a profitable strategy.

---

## Independent verification

Another researcher with this VPS or a copy of `database.db` + `datasets/` + git `7d23a01` should:

1. `git rev-parse HEAD` → `7d23a01e04a690e3f475ae02a75d05c4980b3c7a`
2. `.venv/bin/python research/recompute_audit_stats.py`
3. Diff against `research/audit_metrics_2026-12-21.json`
4. Open `model.py` `_prepare_timeseries_dataset` and confirm `team1_rating_3` / `team1_kills` mapping
5. `SELECT features_json FROM predictions ORDER BY id DESC LIMIT 5;` — rating diffs should be 0
6. Recompute paper: `should_bet=1` P&L sum = −2.22

**Must be controlled by an independent party before any “edge” claim:** sealed future test window, odds archive not editable by the operator, betting ledger with opening timestamps, model_version on each prediction. Developer-held SQLite is not an independent close.

---

## Ultimate question

**If we discarded the existing model, its engineered features, its thresholds, its backtests and its assumptions, and started again from the rawest reliable CS2 competitive data and historical market observations, would an independent researcher build essentially the same forecasting system?**

**No.**

They would build **differently:**

- A results database with aliases and timestamps, not griffin “3m” columns.
- Elo or Glicko-2 (and later a small logistic) updated from **prior** matches, including 2026 live results.
- Market implied probability as the default forecast whenever a two-way price exists.
- Map models trained on **map** outcomes, or no map model.
- Calibration on leak-free holdouts, or no isotonic layer.
- Evaluation as Brier/log loss vs market, with betting as a separate gated decision.

They would **remove:**

- This-match rating/ADR/kills/openings as features.
- The 24-column HLTV list that production cannot fill.
- The ×7 fake map expansion.
- Nightly retrain on 2025 leaked CSVs.
- Edge vs an overconfident leaked probability.
- SHAP stories on zero vectors.

They would **prioritize:**

- Match results, lineups, event tier, rest, H2H counts, dated ranks, contemporaneous odds.

They would **deploy** only after a pre-registered walk-forward where the model’s Brier is better than the book’s, with a CI.

They would **abandon** the betting product if, after ≥400 priced T1/T2 matches and ≥300 frozen-gate bets, ΔBrier vs market is ≥0 or ROI CI includes large negatives. They would keep a **forecast dashboard** only if Elo remains calibrated and useful for non-betting monitoring.

The defensible truth: **a modest, honest CS2 forecasting system can be built (Elo-class, ~58–63% on mixed slates). This repository’s LightGBM stack is not that system. A genuine betting advantage has not been shown, and the current edge numbers are not evidence that one exists.**
