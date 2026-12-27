#!/usr/bin/env python3
"""Recompute the independent audit numbers from local datasets and SQLite.

Run from the repo root:

    .venv/bin/python research/recompute_audit_stats.py

Writes research/audit_metrics_YYYY-MM-DD.json (stdout also prints the path).
Does not train models or write to database.db.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]


def brier(p, y) -> float:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def logloss(p, y, eps: float = 1e-15) -> float:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(p, y) -> float:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    return float(np.mean((p >= 0.5).astype(int) == y))


def auc(p, y) -> float | None:
    p = np.asarray(p, float)
    y = np.asarray(y, int)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = np.argsort(np.argsort(np.concatenate([neg, pos])))
    n1, n0 = len(pos), len(neg)
    return float((ranks[n0:].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sign_acc(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    m = np.isfinite(x) & (x != 0)
    corr = float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 10 else None
    return float(np.mean((x[m] > 0).astype(int) == y[m])), int(m.sum()), corr


def git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def main() -> None:
    out: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
    }

    ts = pl.read_csv(
        ROOT / "datasets/newest_ts_ds.csv",
        infer_schema_length=2000,
        ignore_errors=True,
    )
    y = (ts["winner_side"] == "team1").cast(pl.Int8).to_numpy()
    leak = {}
    for name, x in [
        ("same_match_adr", (ts["team1_adr"] - ts["team2_adr"]).to_numpy()),
        ("roll5_adr", (ts["team1_roll5_adr"] - ts["team2_roll5_adr"]).to_numpy()),
        ("same_match_rating_3", (ts["team1_rating_3"] - ts["team2_rating_3"]).to_numpy()),
        (
            "roll5_rating_3",
            (ts["team1_roll5_rating_3"] - ts["team2_roll5_rating_3"]).to_numpy(),
        ),
        ("same_match_kills", (ts["team1_kills"] - ts["team2_kills"]).to_numpy()),
        (
            "same_match_opening_kills",
            (ts["team1_opening_kills"] - ts["team2_opening_kills"]).to_numpy(),
        ),
    ]:
        a, n, c = sign_acc(x, y)
        leak[name] = {
            "sign_acc": round(a, 4),
            "n": n,
            "corr": None if c is None else round(c, 4),
        }
    out["timeseries_n"] = ts.height
    out["timeseries_date_min"] = str(ts["date"].min())
    out["timeseries_date_max"] = str(ts["date"].max())
    out["leakage_timeseries"] = leak

    ref = pl.read_csv(
        ROOT / "datasets/cs2_newestcombinedmatches_team1_reference_reduced.csv",
        infer_schema_length=2000,
        ignore_errors=True,
    )
    y2 = ref["team1_win_flag"].cast(pl.Int8).to_numpy()
    a, n, c = sign_acc(ref["diff_avg_RATING"].to_numpy(), y2)
    a2, n2, c2 = sign_acc(ref["diff_avg_ADR"].to_numpy(), y2)
    out["reference_n"] = ref.height
    out["reference_date_min"] = str(ref["date"].min())
    out["reference_date_max"] = str(ref["date"].max())
    out["leakage_reference"] = {
        "diff_avg_RATING": {"sign_acc": round(a, 4), "n": n, "corr": round(c, 4)},
        "diff_avg_ADR": {"sign_acc": round(a2, 4), "n": n2, "corr": round(c2, 4)},
        "mean_team1_avg_RATING_win": round(
            float(ref.filter(pl.col("team1_win_flag") == 1)["team1_avg_RATING"].mean()),
            4,
        ),
        "mean_team1_avg_RATING_loss": round(
            float(ref.filter(pl.col("team1_win_flag") == 0)["team1_avg_RATING"].mean()),
            4,
        ),
    }

    ekt = pl.read_csv(
        ROOT / "datasets/cs2_all_tiers_games.csv",
        infer_schema_length=200,
        ignore_errors=True,
        columns=[
            "match_id",
            "team1",
            "team2",
            "score1_match",
            "score2_match",
            "datetime",
            "is_total",
        ],
    )
    tot = ekt.filter(pl.col("is_total") == 1)
    tot = tot.with_columns(
        [
            pl.col("datetime").cast(pl.Utf8),
            (pl.col("score1_match") > pl.col("score2_match")).cast(pl.Int8).alias("y"),
        ]
    ).filter(
        pl.col("score1_match").is_not_null() & pl.col("score2_match").is_not_null()
    )
    tot = tot.filter(pl.col("score1_match") != pl.col("score2_match")).sort("datetime")
    rows = tot.select(["team1", "team2", "y", "datetime"]).to_dicts()
    rating: dict[str, float] = defaultdict(lambda: 1500.0)
    preds: list[float] = []
    ys: list[int] = []
    dates: list[str] = []
    k = 24.0
    for r in rows:
        a_name, b_name = r["team1"], r["team2"]
        yv = int(r["y"])
        ra, rb = rating[a_name], rating[b_name]
        p = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
        preds.append(p)
        ys.append(yv)
        dates.append(r["datetime"])
        rating[a_name] = ra + k * (yv - p)
        rating[b_name] = rb + k * ((1 - yv) - (1 - p))
    p = np.array(preds)
    y = np.array(ys)
    mask2026 = np.array([d >= "2026-01-01" for d in dates])
    mask30 = np.array([d >= "2026-11-21" for d in dates])
    out["elo_ektarr_k24"] = {
        "n": int(len(y)),
        "date_min": dates[0] if dates else None,
        "date_max": dates[-1] if dates else None,
        "acc": round(accuracy(p, y), 4),
        "brier": round(brier(p, y), 4),
        "logloss": round(logloss(p, y), 4),
        "auc": round(auc(p, y), 4),
        "team1_base_rate": round(float(y.mean()), 4),
        "constant_base_rate_brier": round(brier(np.full_like(p, y.mean()), y), 4),
        "y2026_n": int(mask2026.sum()),
        "y2026_acc": round(accuracy(p[mask2026], y[mask2026]), 4)
        if mask2026.any()
        else None,
        "y2026_brier": round(brier(p[mask2026], y[mask2026]), 4)
        if mask2026.any()
        else None,
        "last30_n": int(mask30.sum()),
        "last30_acc": round(accuracy(p[mask30], y[mask30]), 4) if mask30.any() else None,
        "last30_brier": round(brier(p[mask30], y[mask30]), 4) if mask30.any() else None,
    }

    con = sqlite3.connect(ROOT / "database.db")
    con.row_factory = sqlite3.Row
    resolved = con.execute(
        """
        SELECT id, match_id, team_a, team_b, pred_prob, actual_winner, timestamp,
               event_tier, features_json, winner_decimal_odds, team_a_decimal_odds,
               team_b_decimal_odds, market_implied_winner, edge, should_bet,
               paper_pnl_units, clv, match_date_local
        FROM predictions WHERE actual_winner IS NOT NULL ORDER BY id
        """
    ).fetchall()
    all_pred = con.execute("SELECT COUNT(*) c FROM predictions").fetchone()[0]
    unresolved = con.execute(
        "SELECT COUNT(*) c FROM predictions WHERE actual_winner IS NULL"
    ).fetchone()[0]
    seen: set[str] = set()
    uniq = []
    for r in resolved:
        if r["match_id"] in seen:
            continue
        seen.add(r["match_id"])
        uniq.append(r)

    def lab(r):
        aw = (r["actual_winner"] or "").strip().lower()
        a = (r["team_a"] or "").strip().lower()
        b = (r["team_b"] or "").strip().lower()
        if aw == a:
            return 1
        if aw == b:
            return 0
        return None

    ps, ys_live = [], []
    for r in uniq:
        l = lab(r)
        if l is None:
            continue
        ps.append(r["pred_prob"])
        ys_live.append(l)
    ps_a = np.array(ps)
    ys_a = np.array(ys_live)
    live: dict = {
        "prediction_rows": int(all_pred),
        "resolved_rows": len(resolved),
        "unresolved_rows": int(unresolved),
        "unique_resolved_matches": len(uniq),
        "named_ok_n": int(len(ys_a)),
        "model_acc": round(accuracy(ps_a, ys_a), 4),
        "model_brier": round(brier(ps_a, ys_a), 4),
        "model_logloss": round(logloss(ps_a, ys_a), 4),
        "model_auc": round(auc(ps_a, ys_a), 4),
    }

    elo_p, elo_y = [], []
    zero = 0
    for r in uniq:
        l = lab(r)
        if l is None:
            continue
        try:
            feat = json.loads(r["features_json"] or "{}")
        except Exception:
            feat = {}
        d = feat.get("team_elo_diff")
        if d is None or abs(float(d or 0)) < 1e-9:
            zero += 1
            pval = 0.5
        else:
            pval = 1.0 / (1.0 + 10 ** (-float(d) / 400.0))
        elo_p.append(pval)
        elo_y.append(l)
    elo_p_a = np.array(elo_p)
    elo_y_a = np.array(elo_y)
    mask = np.abs(elo_p_a - 0.5) > 1e-9
    live["snapshot_elo_incl_missing"] = {
        "n": int(len(elo_y_a)),
        "zero_or_missing": zero,
        "acc": round(accuracy(elo_p_a, elo_y_a), 4),
        "brier": round(brier(elo_p_a, elo_y_a), 4),
    }
    live["snapshot_elo_nonzero"] = {
        "n": int(mask.sum()),
        "acc": round(accuracy(elo_p_a[mask], elo_y_a[mask]), 4) if mask.any() else None,
        "brier": round(brier(elo_p_a[mask], elo_y_a[mask]), 4) if mask.any() else None,
    }

    mps, mys, pps = [], [], []
    for r in uniq:
        l = lab(r)
        if l is None:
            continue
        oa, ob = r["team_a_decimal_odds"], r["team_b_decimal_odds"]
        if not oa or not ob or oa <= 1 or ob <= 1:
            continue
        ia, ib = 1 / oa, 1 / ob
        mps.append(ia / (ia + ib))
        mys.append(l)
        pps.append(r["pred_prob"])
    mps_a, mys_a, pps_a = np.array(mps), np.array(mys), np.array(pps)
    live["priced"] = {
        "n": int(len(mys_a)),
        "market_acc": round(accuracy(mps_a, mys_a), 4),
        "market_brier": round(brier(mps_a, mys_a), 4),
        "market_logloss": round(logloss(mps_a, mys_a), 4),
        "market_auc": round(auc(mps_a, mys_a), 4),
        "model_acc": round(accuracy(pps_a, mys_a), 4),
        "model_brier": round(brier(pps_a, mys_a), 4),
        "model_logloss": round(logloss(pps_a, mys_a), 4),
        "model_auc": round(auc(pps_a, mys_a), 4),
    }

    cut = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")

    def in30(r) -> bool:
        d = r["match_date_local"] or r["timestamp"] or ""
        return str(d)[:10] >= cut

    ps30, ys30 = [], []
    mps30, mys30, pps30 = [], [], []
    for r in uniq:
        if not in30(r):
            continue
        l = lab(r)
        if l is None:
            continue
        ps30.append(r["pred_prob"])
        ys30.append(l)
        oa, ob = r["team_a_decimal_odds"], r["team_b_decimal_odds"]
        if not oa or not ob or oa <= 1 or ob <= 1:
            continue
        ia, ib = 1 / oa, 1 / ob
        mps30.append(ia / (ia + ib))
        mys30.append(l)
        pps30.append(r["pred_prob"])
    live["last30d"] = {
        "n": len(ys30),
        "model_acc": round(accuracy(ps30, ys30), 4) if ys30 else None,
        "model_brier": round(brier(ps30, ys30), 4) if ys30 else None,
        "priced_n": len(mys30),
        "market_acc": round(accuracy(mps30, mys30), 4) if mys30 else None,
        "market_brier": round(brier(mps30, mys30), 4) if mys30 else None,
        "model_priced_acc": round(accuracy(pps30, mys30), 4) if pps30 else None,
        "model_priced_brier": round(brier(pps30, mys30), 4) if pps30 else None,
    }

    paper = [r for r in uniq if r["should_bet"] == 1]
    pnl = [float(r["paper_pnl_units"] or 0) for r in paper]
    wins = sum(1 for x in pnl if x > 0)
    live["paper"] = {
        "n": len(paper),
        "wins": wins,
        "losses": len(paper) - wins,
        "pnl": round(sum(pnl), 4),
        "roi": round(sum(pnl) / len(paper), 4) if paper else None,
        "clv_n": sum(1 for r in paper if r["clv"] is not None),
    }
    clvs = [float(r["clv"]) for r in paper if r["clv"] is not None]
    if clvs:
        live["paper"]["clv_mean"] = round(float(np.mean(clvs)), 4)
    if pnl:
        rng = np.random.default_rng(42)
        arr = np.array(pnl)
        rois = [float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(20000)]
        live["paper"]["roi_ci90"] = [
            round(float(np.percentile(rois, 5)), 4),
            round(float(np.percentile(rois, 95)), 4),
        ]

    cols = [
        "team_rating_diff_3m",
        "adr_diff_3m",
        "kd_diff_3m",
        "recent_form_win_pct_diff",
        "opening_duel_win_pct_diff",
        "h2h_map_pool_win_pct_diff",
        "ranking_tier_diff",
        "team_elo_diff",
        "team_elo_form_diff",
        "market_implied_prob",
    ]
    nz: dict[str, int] = defaultdict(int)
    nfeat = 0
    for r in uniq[-400:]:
        try:
            feat = json.loads(r["features_json"] or "{}")
        except Exception:
            feat = {}
        nfeat += 1
        for c in cols:
            v = feat.get(c)
            try:
                if v is not None and abs(float(v)) > 1e-9:
                    nz[c] += 1
            except Exception:
                pass
    live["feature_nonzero_last400"] = {
        c: {"n": nz[c], "pct": round(100 * nz[c] / nfeat, 1)} for c in cols
    }
    live["feature_nonzero_last400_n"] = nfeat
    out["live"] = live

    meta = json.loads((ROOT / "models/cs2_match_predictor_metadata.json").read_text())
    out["saved_model_eval"] = meta.get("evaluation")
    out["saved_walk_forward"] = meta.get("walk_forward_evaluation", {}).get("summary")
    hist = json.loads(
        (ROOT / "logs/historical_backtest/historical_summary.json").read_text()
    )
    pre = json.loads(
        (ROOT / "logs/prematch_backtest/prematch_summary.json").read_text()
    )
    out["historical_backtest"] = {
        "n": hist["n_predictions"],
        "acc": hist["accuracy"],
        "brier": hist["brier_confidence"],
    }
    out["prematch_backtest"] = {
        "n": pre["n_predictions"],
        "acc": pre["accuracy"],
        "brier": pre["brier_confidence"],
        "auc": pre["roc_auc"],
    }

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dest = ROOT / "research" / f"audit_metrics_{stamp}.json"
    dest.write_text(json.dumps(out, indent=2))
    print(dest)


if __name__ == "__main__":
    main()
