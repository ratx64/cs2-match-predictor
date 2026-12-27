# Research result

**Status: Partial**

CS/esports winner markets show documented favourite-longshot and reverse favourite-longshot bias rather than a single efficient-market result; the sign varies with parimutuel versus real-money structure, game title, and tournament tier. Chronological CS:GO/CS2 tests find TrueSkill, map Elo, and Valve VRS-points logistics competitive with gradient boosting, while extra statistics and H2H often add little out-of-sample accuracy. HLTV and PandaScore restrict commercial use and ML training; Valve VRS is an open 180-day Glicko pipeline; public Kaggle HLTV dumps leak current team stats into “pre-match” features. Brier and logarithmic scores are the right way to evaluate paper-bet probabilities; on the order of 100 resolved bets cannot establish an edge versus chance or vig.

### Market efficiency, favourite-longshot bias, CLV, and de-vig

On the CS:GO parimutuel site csgopositive.com, favourites were overbet (reverse favourite-longshot bias), and simple underdog strategies were profitable in- and out-of-sample; popular underdogs reduced that inefficiency via sentiment, while geography was only marginal [S1]. After a 5% commission, betting $1 on every underdog with money share α ≤ i was profitable in-sample for i > 0.04 (n=2,371 after dropping α=0.5; top-30 HLTV teams through 24 Sep 2018) and out-of-sample for i > 0.13 (n=704 through 24 Nov 2018) [S2].

Real-money CS:GO and Dota 2 winner markets instead showed classic favourite-longshot bias: overbetting of large underdogs, especially European underdogs versus non-European teams. Skins markets showed different bias patterns, with one summary of the same study reporting no apparent skins-market bias, confined in the cash market to heavy underdogs [S3]. Across cash markets in League of Legends, CS:GO, Dota 2, and King of Glory, both biases appear, with distributions that differ by title and by tournament tier (top/major/regional); CS:GO bias is described as appearing between top-level and regional events, and gaps between actual and expected returns can be large enough for simple strategies to show positive returns [S4].

Shin implied probabilities, estimated on several online bookmakers across 37 competitions in five team sports (not esports), are more accurate forecasts than basic overround/normalization or regression-based conversions; that Shin advantage shrinks as market size grows [S5]. On 98,493 football Pinnacle closes (2012–2025), realised return tracked no-vig closing-line value about one-for-one (slope 1.02, 95% interval 0.93–1.12). Proportional margin removal left a −0.9% intercept; Shin reduced it to −0.4%, with an interval that included zero [S6].

### Rating systems versus gradient boosting

On 11,271 professional Counter-Strike matches, TrueSkill as a standalone rating reached 57.00% accuracy (AUC 0.5997) and outperformed both HLTV world ranking and Elo. TrueSkill-related features ranked most important in supervised models, and adding about a hundred extra statistics improved ML accuracy by only ~0.5% versus seven top features [S8]. Among random forests, feed-forward nets, and XGBoost, XGBoost was best; the highest reported match accuracy was 62.7%, on LAN-only matches [S7]. For CS:GO round-result prediction, adding TrueSkill to decision trees, GBDT, XGBoost, logistic regression, and a neural net slightly improved each algorithm as the dataset grew, with XGBoost and the neural net best [S11].

On a strict chronological CS2 map-level split (2026-11-06 to 2026-12-01), calibrated XGBoost using pre-match VRS, map Elo, map win rates, H2H, and optional closing odds did not beat an online map-Elo baseline on accuracy but had better log-loss. On the VRS-ranked slice, a VRS-points logistic matched or beat XGBoost on ROC-AUC [S9].

| Slice / model | N | Accuracy | Log-loss | ROC-AUC |
|---|---:|---:|---:|---:|
| All-test calibrated XGBoost | 1,411 | 0.5882 | 0.6695 | — |
| All-test online map Elo | 1,411 | 0.5918 | 0.6789 | — |
| VRS-ranked XGBoost | 1,235 | 0.5854 | — | 0.6196 |
| VRS-ranked VRS-points logistic | 1,235 | 0.5846 | — | 0.6274 |

Tree gain in that XGBoost was dominated by Elo; map H2H and map sample size were next, VRS rank/points smaller. Those shares are not a leave-one-group-out test that the extra features raise out-of-sample accuracy [S10].

| Feature | Gain share |
|---|---:|
| elo_expected_prob | 0.3924 |
| elo_diff | 0.2692 |
| h2h_map_diff | 0.0510 |
| map_played_diff | 0.0441 |
| VRS rank | 0.0298 |
| VRS points | 0.0224 |

A walk-forward CS2 pipeline feeding chronological Elo, last-10 form, streaks, and H2H win rate into logistic regression, random forest, XGBoost, and sklearn gradient boosting found logistic slightly best on mean log-loss (12,809 test rows; five chronological 60-day folds). No Elo-only versus form/H2H ablation is reported [S12].

| Model | Mean log-loss | Accuracy |
|---|---:|---:|
| Logistic regression | 0.6208 | 0.656 |
| Gradient boosting | 0.6223 | 0.652 |
| XGBoost | 0.6223 | 0.653 |
| Random forest | 0.6266 | 0.651 |

### HLTV, PandaScore, Valve VRS, and Kaggle data

HLTV’s world ranking updates weekly from past-year achievements with monthly point decay, form over the last two months, performance at the last 10 LAN events, a required three-player core, and online results with a diminishing factor [S13]. HLTV’s Terms of Service (effective 25 November 2026) grant only a personal limited license; they prohibit commercial exploitation, scraping/crawling except general-purpose search engines permitted by robots.txt, and text-and-data mining including ML training without prior written consent, and they assert sui generis database rights over match results, statistics, rankings, and ratings [S14].

PandaScore sells CS coverage under subscription plans: free fixtures at 1,000 requests/hour; historical/post-match from €400 per videogame per month; stream-synced live from €1,000. It advertises 300 ms LoL/CS stream latency, daily team/player updates, and history from 2015. Stats plans are limited to non-betting usage. The license is non-exclusive, forbids transferring raw data as-is and building odds products on stats plans, and requires the attribution “Source: PandaScore” [S15].

Valve Regional Standings come from an open GitHub model that seeds rosters from prize money earned, prize money of beaten opponents, distinct opponents beaten, and LAN wins, then applies Glicko head-to-head adjustments. The loader uses a 180-day window; excludes incomplete 5-player matches, showmatches, unfinished events, and (from 1 January 2025) unranked matches; and lists only rosters with at least five matches and one distinct team beaten. Official publication cadence is described only as periodic [S16].

The Kaggle set “CS2 HLTV Professional match statistics dataset” covers 7,033 HLTV CS2 matches (May 2024–October 2025, 648 tournaments) under CC0: Public Domain, and warns that team-level ADR, rating, and similar columns are scrape-time current values, not as-of-match. A companion 5-game rolling-average dataset is described as statistics “going into each game,” with license Unknown [S17].

### Proper scoring and sample size

Brier (quadratic) and logarithmic scores are strictly proper: expected score is uniquely optimized by reporting the true probability, so paper-bet probabilities should be scored against a named reference (climatology or the market), not win rate alone. Skill scores of the usual (forecast−reference)/(optimal−reference) form are generally improper even when the underlying score is proper [S19].

Under a 50% (chance) null, a 54% win rate on 100 independent bets is not statistically significant (one-sided p≈0.21; the same rate reaches p=0.037 at n=500 and p≪0.05 at n=5,000). Detecting a true 2% win-rate edge at α=0.05 and 80% power requires on the order of 3,800–4,000 bets [S20]. A vig/juice null is stricter: at −110 the break-even win rate is 52.38%, and 54% of 500 bets is not significant against that null (z≈0.73, one-sided p≈0.23). A genuine 52% edge can easily yield p>0.05 in 200 bets, so ~100 paper bets cannot claim an edge versus vig on realised win rate [S21].

On Brier/log evaluation, n≈100 is only enough to separate luck from a fairly large probability error (about 10 percentage points) at ~1σ; ~400 forecasts are needed for ~2σ. Meteorological verification finds a few hundred to more than 1,000 pairs are often required to establish skill, especially for rare events; serial correlation inflates Brier-score sampling variance, so uncorrected confidence intervals are too narrow [S22]. This repository treats ≥100 resolved paper bets, ROI>0 after juice, and Brier < ~0.22 as a pre-live heuristic—not statistical proof of edge. Gates must stay frozen and CLV must not be used to retune or raise stakes until the T2 paper sample is large; after 100 bets the status is still a reassessment, not an automatic live bankroll [S23].

### Leakage and other evaluation pitfalls

Look-ahead arises if rolling team or player stats are taken from current HLTV pages or from the Griffin dump’s present-day team ADR/rating columns, if a live VRS (HLTV updates after every match) is used as a pre-match feature while Valve’s loader keeps only matches whose event is marked finished, or if source CSVs embed precomputed statistics [S18]. Extra feature volume is a weak substitute for a rating baseline: ~100 extra statistics added only ~0.5% accuracy versus seven top features, and map-level XGBoost’s VRS/H2H/map-pool inputs did not beat map Elo on test accuracy. Chronological or walk-forward splits are the relevant protocol; gain share is not an ablation.

## Sources
- [S1] "Parimutuel betting on the eSports duels: Evidence of the reverse favourite-longshot bias" — "https://doi.org/10.1016/j.joep.2020.102305"
- [S2] "Parimutuel Betting on the Esports Duels: Reverse Favourite-Longshot Bias and Its Determinants (HSE WP BRP 216/EC/2019)" — "https://www.hse.ru/data/2019/06/26/1490722922/216EC2019.pdf"
- [S3] "Esports Gambling: Market Structure and Biases" — "https://doi.org/10.1177/1555412019872389"
- [S4] "Re-examining the bias and market inefficiency in eSports betting markets: On the application of multivariate regression model" — "https://doi.org/10.3233/JIFS-232932" (independently checked against "Re-examining the bias and market inefficiency in eSports betting markets: On the application of multivariate regression model" — "https://journals.sagepub.com/doi/10.3233/JIFS-232932")
- [S5] "On determining probability forecasts from betting odds" — "https://doi.org/10.1016/j.ijforecast.2014.02.008"
- [S6] "Does Closing Line Value Predict Betting Profit? Evidence From 98,000 Football Matches" — "https://open-familyoffice.com/research/closing-line-value/paper.pdf"
- [S7] "Esports betting technology: machine learning for match prediction and odds estimation (Du Plessis, UCT)" — "https://hdl.handle.net/11427/40887"
- [S8] "Esports betting technology (UCT dissertation PDF extract)" — "https://open.uct.ac.za/bitstreams/a00dd7ab-fe92-45e8-b7d1-f8705b3e92bd/download" (independently checked against "Esports betting technology: machine learning for match prediction and odds estimation (UCT dissertation)" — "https://open.uct.ac.za/bitstreams/a00dd7ab-fe92-45e8-b7d1-f8705b3e92bd/download")
- [S9] "CS2 Map Winner Predictor (calibrated XGBoost)" — "https://huggingface.co/aidancoit9203/cs2-map-winner-predictor/raw/main/metrics.json"
- [S10] "CS2 Map Winner Predictor metrics.json" — "https://huggingface.co/aidancoit9203/cs2-map-winner-predictor/raw/main/metrics.json"
- [S11] "Predicting Round Result in Counter-Strike: Global Offensive Using Machine Learning" — "https://doi.org/10.1109/ICSP54964.2022.9778597"
- [S12] "loporlp/cs2-predictor README" — "https://github.com/loporlp/cs2-predictor"
- [S13] "Counter-Strike Ranking | World Ranking | HLTV.org" — "https://www.hltv.org/ranking/teams/2026/december/14"
- [S14] "HLTV.org Terms of Service" — "https://www.hltv.org/terms"
- [S15] "PandaScore Esports API Plans & Pricing / General Terms and Conditions of Sale" — "https://www.pandascore.co/pricing"
- [S16] "ValveSoftware/counter-strike_regional_standings" — "https://github.com/ValveSoftware/counter-strike_regional_standings"
- [S17] "CS2 HLTV Professional match statistics dataset / CS2 Professional HLTV match dataset: rolling stats" — "https://www.kaggle.com/datasets/griffindesroches/cs2-hltv-professional-match-statistics-dataset"
- [S18] "Valve ranking and formula implemented on HLTV; Griffin Kaggle dataset card; Valve data_loader.js; scripts/backtest_historical.py" — "https://www.hltv.org/news/39751/valve-ranking-and-formula-implemented-on-hltv" (independently checked against "Griffin CS2 HLTV match-statistics dataset card; HLTV Valve ranking news; Valve data_loader.js; backtest_historical.py" — "https://www.kaggle.com/datasets/griffindesroches/cs2-hltv-professional-match-statistics-dataset")
- [S19] "Strictly Proper Scoring Rules, Prediction, and Estimation" — "https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf"
- [S20] [S21] "Chapter 8: Hypothesis Testing and Statistical Significance | Sports Betting" — "https://datafield.dev/sports-betting-textbook/part-02/chapter-08/"
- [S22] "Who has the best probabilities? Luck versus skill in prediction tournaments; Brier score (Wikipedia citing Wilks 2010); Sampling distributions of the Brier score… (Wilks 2010 abstract); Sampling Uncertainty… (Bradley et al. 2008 abstract)" — "https://arxiv.org/html/2509.08744 ; https://en.wikipedia.org/wiki/Brier_score ; https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.709 ; https://journals.ametsoc.org/view/journals/wefo/23/5/2007waf2007049_1.xml" (independently checked against "Who has the best probabilities? Luck versus skill in prediction tournaments; Brier score (Wikipedia citing Wilks 2010); Sampling distributions of the Brier score… (Wilks 2010 abstract); Sampling Uncertainty… (Bradley et al. 2008 abstract)" — "https://arxiv.org/html/2509.08744")
- [S23] "PAPER_TRADE.md (CS2 match predictor)" — "docs/PAPER_TRADE.md" (independently checked against "PAPER_TRADE.md and independent-audit-2026-12-21.md (CS2 match predictor)" — "docs/PAPER_TRADE.md")

## Coverage and uncertainty
- "Question 1 uncertainty: No peer-reviewed or CS:GO/CS2-specific empirical study of closing-line value as a skill metric was found; CLV tests inspected here are football (Buchdahl/Pinnacle and Sackfield)."
- "Question 1 uncertainty: No esports winner-market study comparing Shin (or power/odds-ratio) de-vig to multiplicative overround normalization was found."
- "Question 1 uncertainty: The published Dagaev–Stoyan article treats geography as only a marginal RFLB factor, while the 2019 working paper reports statistically significant European/post-Soviet coefficients; those versions are not identical."
- "Question 1 uncertainty: Sweeney et al. (2021) full text is paywalled; numeric return figures circulating in blogs were not verified in the article PDF."
- "Question 1 uncertainty: Li et al. (2024) is paywalled; CS:GO-specific coefficients and sample sizes were only partly visible in publisher excerpts."
- "Question 1 uncertainty: No CS2-era (post-2023) peer-reviewed winner-market efficiency paper was located; student theses (e.g. Lund 2024; UCT 2024) compare models to bookmaker odds but are not peer-reviewed market-efficiency tests."
- "Question 2 uncertainty: Bober-Irizar et al. (arXiv:2410.02831) compared Elo, Glicko-2, and TrueSkill on 9,929 HLTV CS:GO matches (player TrueSkill up to 64.1%) but not against gradient boosting, and used a random 50/50 split rather than time order (https://arxiv.org/html/2410.02831v1)."
- "Question 2 uncertainty: No inspected source reported a Glicko/Glicko-2-only vs GBM hold-out table. haidamykyta/cs2 uses Glicko-2 plus form, H2H, and map WR inside XGBoost, but the README has no Glicko-only baseline metrics (https://github.com/haidamykyta/cs2)."
- "Question 2 uncertainty: ivan-penchev/cs2-pickem compared Bradley-Terry and VRS on 13 CS2 Major Swiss stages (not GBM): adding HLTV form and map stats did not change BT match-level Brier (0.227 both ways); only a BT+VRS pick-count ensemble had a paired CI excluding zero (https://github.com/ivan-penchev/cs2-pickem)."
- "Question 2 uncertainty: Makarov et al. (2017) TrueSkill ~62% CS:GO figure was only seen as cited in Skill Issues; the AIST paper full text was not retrieved."
- "Question 2 uncertainty: This repository trains LightGBM with Elo, map, form, H2H, and roster-stability features (config.py FEATURE_COLUMNS); prematch walk-forward accuracy is 0.6275 in logs/prematch_backtest/prematch_summary.json, but the repo has no rating-system vs ML or feature-ablation table. The 0.9328 historical_summary.json figure is not a credible pre-match result."
- "Question 2 uncertainty: ICSP 2022 is in-round prediction; Hugging Face gain shares are not leave-one-feature-out tests, so they do not by themselves show that map, roster, form, or H2H improve out-of-sample accuracy over Elo/VRS."
- "Question 3 uncertainty: HLTV does not publish the closed-form weights for world-ranking points or for Rating 2.1/3.0; only qualitative components are official."
- "Question 3 uncertainty: PandaScore developer docs (post-game lag, /csgo/ vs /cs2/ prefixes, per-tournament detailed_stats flags) were Cloudflare-blocked and were not independently inspected."
- "Question 3 uncertainty: Valve’s GitHub listing has no LICENSE file; reuse terms for the standings data and model code are therefore not stated on the inspected pages."
- "Question 3 uncertainty: Official VRS release cadence is only “periodically” on Valve’s readme; monthly first-Monday timing is reported by third parties and was not verified on Valve’s own pages."
- "Question 3 uncertainty: The Griffin time-series dataset’s license is listed as Unknown on Kaggle; whether its 5-game windows exclude the current match cannot be verified from the inspected card alone."
- "Question 3 uncertainty: Other public Kaggle CS2 sets (e.g. ektarr CC BY-SA 4.0, PureSkill CC BY-NC-SA 4.0) were not fully inspected as pages in this pass, so their coverage and licenses are omitted from claims."
- "Question 4 uncertainty: No source gives a single n that simultaneously beats chance, vig, and closing-line benchmarks; required n scales roughly with 1/(edge)² and with per-bet variance (P&L vs CLV vs Brier)."
- "Question 4 uncertainty: Buchdahl’s ~50-bet CLV figure assumes even-money football and CLV SD≈0.10 versus a sharp de-vigged close; that SD was not verified for CS2 or for this repo’s (taken/close)−1 definition."
- "Question 4 uncertainty: The Wilks n>1000 sentence was taken from Wikipedia’s quotation of Wilks (2010), not from the full PDF; the Wiley abstract confirms variance inflation under serial dependence but does not itself state n>1000."
- "Question 4 uncertainty: MacKay’s n=100/400 calculation is for a 10% probability error versus a fictional savant on binary Brier, not for a 2–3% betting edge versus juice."
- "Question 4 uncertainty: Naive z-tests assume i.i.d. bets, a pre-specified sample, and no gate retuning; peeking, multiple slices, and serial correlation invalidate the nominal p-values."
- "Question 4 uncertainty: This project’s current T2 paper n is far below 100 (workspace snapshot n=17), so even the local heuristic has not been met."
- "Question 5 uncertainty: No inspected Counter-Strike-specific peer-reviewed paper jointly names temporal leakage, isotonic overfitting, and correlated-feature pitfalls; CS application here is from official ML guidance plus this repo’s code/comments."
- "Question 5 uncertainty: The repo warns that some Kaggle CSVs embed precomputed stats, but this investigation did not audit those CSVs for actual lookahead (e.g., season-to-date stats that include the target match)."
- "Question 5 uncertainty: Feature correlations in FEATURE_COLUMNS were not computed; the correlated-feature pitfall is applied because diffs and ratios of the same series are collinear by construction, not because a measured correlation matrix was inspected."
- "Question 5 uncertainty: The full Kaufman et al. 2012 ACM PDF was not retrieved (publisher interstitial); avoidance wording “learn-predict separation” is taken from Kapoor’s citation of that paper plus ACM abstract snippets, not a page-complete read of Kaufman."
- "6 malformed or over-cap candidate claim(s) were excluded before verification."
- "Claim claim-21 was excluded by verification: The cited POD page did not yield the article body on fetch, and no accessible Buchdahl text states even-money P&L SD ≈1.00 versus CLV SD ≈0.10 or that a few-percent CLV is significant in ~50 bets while a 5% even-money P&L record needs several thousand. Recovered Buchdahl wording uses a 952-bet sample where 65 bets would have sufficed for observed price shortening, and “many thousands” of wagers for 1.72% EV versus 65 bets using price movements.."
