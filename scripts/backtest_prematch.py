#!/usr/bin/env python3
"""
CS2 pre-match-only historical backtest (live-aligned philosophy).

Unlike backtest_historical.py (uses dataset-embedded stats that may leak),
this builds features ONLY from prior match *results*:
  - Elo (pre-match)
  - Rolling win-rate / form
  - H2H
  - Rest days
  - Match count experience

Then walk-forward trains and scores — closer to what a live pre-match system
can know without post-hoc rating columns on the CSV row.

Example:
  .venv/bin/python scripts/backtest_prematch.py
  .venv/bin/python scripts/backtest_prematch.py --from 2024-06-01 --elo-k 24
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings
from collections import defaultdict, deque
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", os.getenv("CS2_TRAIN_THREADS", "2"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.getenv("CS2_TRAIN_THREADS", "2"))
os.environ.setdefault("MKL_NUM_THREADS", os.getenv("CS2_TRAIN_THREADS", "2"))
os.environ.setdefault("LGBM_NUM_THREADS", os.getenv("CS2_TRAIN_THREADS", "2"))

from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score  # noqa: E402

try:
    from lightgbm import LGBMClassifier
except Exception:  # noqa: BLE001
    LGBMClassifier = None
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402


FEATURE_COLS = [
    "elo_diff",
    "elo_sum",
    "form_diff_5",
    "form_diff_10",
    "wr_diff_all",
    "h2h_diff",
    "h2h_matches",
    "rest_diff_days",
    "matches_played_diff",
    "elo_fav_abs",
]


def _print(msg: str) -> None:
    print(f"[backtest_prematch] {msg}", flush=True)


def _parse_day(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    s = str(value).strip()
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def load_matches(paths: list[Path]) -> list[dict[str, Any]]:
    import polars as pl

    frames = []
    for path in paths:
        if not path.exists():
            continue
        try:
            df = pl.read_csv(
                path,
                infer_schema_length=50000,
                ignore_errors=True,
                truncate_ragged_lines=True,
            )
        except Exception as exc:  # noqa: BLE001
            _print(f"Skip {path.name}: {exc}")
            continue

        cols = set(df.columns)
        # newestcombined style
        if {"team1_name", "team2_name", "winner", "date"}.issubset(cols):
            sub = df.select(
                [
                    pl.col("date").alias("raw_date"),
                    pl.col("team1_name").cast(pl.Utf8).alias("team_a"),
                    pl.col("team2_name").cast(pl.Utf8).alias("team_b"),
                    pl.col("winner").cast(pl.Utf8).alias("winner_raw"),
                    pl.col("tournament").cast(pl.Utf8).alias("event")
                    if "tournament" in cols
                    else pl.lit("").alias("event"),
                    pl.col("match_id").cast(pl.Utf8).alias("match_id")
                    if "match_id" in cols
                    else pl.lit("").alias("match_id"),
                ]
            )
            frames.append(sub.with_columns(pl.lit(path.name).alias("source")))
        # tier1 style map-level — aggregate later by datetime+teams
        elif {"team1", "team2", "team1_win", "datetime"}.issubset(cols):
            sub = df.select(
                [
                    pl.col("datetime").alias("raw_date"),
                    pl.col("team1").cast(pl.Utf8).alias("team_a"),
                    pl.col("team2").cast(pl.Utf8).alias("team_b"),
                    pl.when(pl.col("team1_win").cast(pl.Int8, strict=False) == 1)
                    .then(pl.lit("team1"))
                    .otherwise(pl.lit("team2"))
                    .alias("winner_raw"),
                    pl.col("tournament").cast(pl.Utf8).alias("event")
                    if "tournament" in cols
                    else pl.lit("").alias("event"),
                    pl.lit("").alias("match_id"),
                ]
            )
            frames.append(sub.with_columns(pl.lit(path.name).alias("source")))

    if not frames:
        raise FileNotFoundError("No match CSVs could be loaded from datasets/")

    all_df = pl.concat(frames, how="diagonal_relaxed")
    rows: list[dict[str, Any]] = []
    for rec in all_df.iter_rows(named=True):
        team_a = str(rec.get("team_a") or "").strip()
        team_b = str(rec.get("team_b") or "").strip()
        if not team_a or not team_b or team_a.lower() == team_b.lower():
            continue
        day = _parse_day(rec.get("raw_date"))
        if day is None:
            continue
        wr = str(rec.get("winner_raw") or "").strip().lower()
        if wr in {"team1", "1", "a", team_a.lower()}:
            label = 1
        elif wr in {"team2", "2", "b", team_b.lower()}:
            label = 0
        else:
            continue
        rows.append(
            {
                "match_date": day,
                "team_a": team_a,
                "team_b": team_b,
                "label": label,
                "event": rec.get("event") or "",
                "match_id": rec.get("match_id") or f"{day}_{team_a}_{team_b}",
                "source": rec.get("source") or "",
            }
        )

    # Deduplicate identical match keys (keep first)
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for r in sorted(rows, key=lambda x: (x["match_date"], x["team_a"], x["team_b"])):
        key = f"{r['match_date']}|{r['team_a'].lower()}|{r['team_b'].lower()}"
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    _print(f"Loaded {len(unique)} unique completed matches from {len(paths)} file(s)")
    return unique


def build_prematch_feature_table(matches: list[dict[str, Any]], elo_k: float = 20.0) -> list[dict[str, Any]]:
    """Chronological pre-match features; state updated only *after* each match."""
    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    results: dict[str, deque] = defaultdict(lambda: deque(maxlen=20))
    played: dict[str, int] = defaultdict(int)
    last_date: dict[str, date] = {}
    h2h_wins: dict[tuple[str, str], int] = defaultdict(int)  # (a,b) wins for a vs b

    out: list[dict[str, Any]] = []
    for m in matches:
        a, b = m["team_a"], m["team_b"]
        ka, kb = a.lower(), b.lower()
        ea, eb = elo[ka], elo[kb]
        form_a = list(results[ka])
        form_b = list(results[kb])

        def wr(form: list[int], n: int) -> float:
            if not form:
                return 0.5
            window = form[-n:]
            return sum(window) / len(window)

        h2h_n = h2h_wins[(ka, kb)] + h2h_wins[(kb, ka)]
        h2h_diff = 0.0
        if h2h_n:
            h2h_diff = h2h_wins[(ka, kb)] / h2h_n - h2h_wins[(kb, ka)] / h2h_n

        rest_a = (m["match_date"] - last_date[ka]).days if ka in last_date else 14
        rest_b = (m["match_date"] - last_date[kb]).days if kb in last_date else 14
        rest_a = min(max(rest_a, 0), 60)
        rest_b = min(max(rest_b, 0), 60)

        wr_a = played[ka] and (sum(results[ka]) / max(1, len(results[ka]))) or 0.5
        # use full deque content
        wr_a = wr(form_a, 20)
        wr_b = wr(form_b, 20)

        feats = {
            "match_date": m["match_date"].isoformat(),
            "match_id": m["match_id"],
            "team_a": a,
            "team_b": b,
            "event": m["event"],
            "label": int(m["label"]),
            "elo_diff": ea - eb,
            "elo_sum": ea + eb,
            "form_diff_5": wr(form_a, 5) - wr(form_b, 5),
            "form_diff_10": wr(form_a, 10) - wr(form_b, 10),
            "wr_diff_all": wr_a - wr_b,
            "h2h_diff": h2h_diff,
            "h2h_matches": float(h2h_n),
            "rest_diff_days": float(rest_a - rest_b),
            "matches_played_diff": float(played[ka] - played[kb]),
            "elo_fav_abs": abs(ea - eb),
        }
        out.append(feats)

        # Update state AFTER feature snapshot
        exp_a = 1.0 / (1.0 + 10 ** ((eb - ea) / 400.0))
        score_a = 1.0 if m["label"] == 1 else 0.0
        elo[ka] = ea + elo_k * (score_a - exp_a)
        elo[kb] = eb + elo_k * ((1.0 - score_a) - (1.0 - exp_a))
        results[ka].append(1 if m["label"] == 1 else 0)
        results[kb].append(0 if m["label"] == 1 else 1)
        played[ka] += 1
        played[kb] += 1
        last_date[ka] = m["match_date"]
        last_date[kb] = m["match_date"]
        if m["label"] == 1:
            h2h_wins[(ka, kb)] += 1
        else:
            h2h_wins[(kb, ka)] += 1

    return out


def _make_model(random_state: int = 42):
    if LGBMClassifier is not None:
        base = LGBMClassifier(
            objective="binary",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            n_jobs=int(os.getenv("CS2_TRAIN_THREADS", "2")),
            verbosity=-1,
        )
    else:
        base = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.06, max_iter=250, random_state=random_state
        )
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


def walk_forward(
    table: list[dict[str, Any]],
    *,
    min_train: int,
    test_window: int,
    max_folds: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = len(table)
    X_all = np.array([[float(r[c]) for c in FEATURE_COLS] for r in table], dtype=float)
    y_all = np.array([int(r["label"]) for r in table], dtype=int)

    preds: list[dict[str, Any]] = []
    folds: list[dict[str, Any]] = []
    start = min_train
    fold = 0
    while start < n:
        if max_folds is not None and fold >= max_folds:
            break
        end = min(n, start + test_window)
        y_tr = y_all[:start]
        if len(np.unique(y_tr)) < 2 or np.bincount(y_tr).min() < 2:
            start = end
            continue
        _print(
            f"Fold {fold + 1}: train={start} test={end - start} "
            f"({table[0]['match_date']}…{table[start - 1]['match_date']} → "
            f"{table[start]['match_date']}…{table[end - 1]['match_date']})"
        )
        model = _make_model()
        model.fit(X_all[:start], y_tr)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            proba = model.predict_proba(X_all[start:end])[:, 1]
        y_te = y_all[start:end]
        y_hat = (proba >= 0.5).astype(int)
        acc = float(accuracy_score(y_te, y_hat))
        brier = float(brier_score_loss(y_te, proba))
        try:
            auc = float(roc_auc_score(y_te, proba))
        except Exception:
            auc = float("nan")
        folds.append(
            {
                "fold": fold + 1,
                "train_rows": start,
                "test_rows": end - start,
                "test_start": table[start]["match_date"],
                "test_end": table[end - 1]["match_date"],
                "accuracy": round(acc, 4),
                "brier": round(brier, 4),
                "roc_auc": round(auc, 4) if auc == auc else None,
            }
        )
        for i, idx in enumerate(range(start, end)):
            p = float(proba[i])
            conf = p if p >= 0.5 else 1.0 - p
            preds.append(
                {
                    **{k: table[idx][k] for k in ("match_date", "match_id", "team_a", "team_b", "event", "label")},
                    "pred_prob_team_a": round(p, 6),
                    "confidence": round(conf, 4),
                    "pred_side": "team_a" if p >= 0.5 else "team_b",
                    "correct": int(y_hat[i] == y_te[i]),
                    "fold": fold + 1,
                }
            )
        fold += 1
        start = end
    return preds, folds


def summarize(preds: list[dict[str, Any]], folds: list[dict[str, Any]]) -> dict[str, Any]:
    if not preds:
        return {"n": 0, "accuracy": None, "folds": folds}
    correct = np.array([p["correct"] for p in preds], dtype=float)
    conf = np.array([p["confidence"] for p in preds], dtype=float)
    proba = np.array([p["pred_prob_team_a"] for p in preds], dtype=float)
    y = np.array([p["label"] for p in preds], dtype=float)
    acc = float(correct.mean())
    bands: dict[str, list[int]] = defaultdict(list)
    for p in preds:
        c = p["confidence"]
        if c < 0.55:
            b = "50-55"
        elif c < 0.60:
            b = "55-60"
        elif c < 0.65:
            b = "60-65"
        elif c < 0.70:
            b = "65-70"
        elif c < 0.75:
            b = "70-75"
        elif c < 0.80:
            b = "75-80"
        else:
            b = "80+"
        bands[b].append(p["correct"])
    by_band = {
        k: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)}
        for k, v in sorted(bands.items())
    }

    def slice_acc(th: float) -> dict[str, Any]:
        sub = [p for p in preds if p["confidence"] >= th]
        if not sub:
            return {"n": 0, "accuracy": None}
        return {
            "n": len(sub),
            "accuracy": round(sum(p["correct"] for p in sub) / len(sub), 4),
        }

    try:
        auc = float(roc_auc_score(y, proba))
    except Exception:
        auc = None
    return {
        "n_predictions": len(preds),
        "accuracy": round(acc, 4),
        "avg_confidence": round(float(conf.mean()), 4),
        "brier_confidence": round(float(np.mean((conf - correct) ** 2)), 4),
        "brier_team_a": round(float(brier_score_loss(y, proba)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "by_confidence_band": by_band,
        "conf_ge_0.65": slice_acc(0.65),
        "conf_ge_0.70": slice_acc(0.70),
        "conf_ge_0.75": slice_acc(0.75),
        "folds": folds,
        "first_pred_date": preds[0]["match_date"],
        "last_pred_date": preds[-1]["match_date"],
        "feature_set": "prematch_results_only",
        "notes": [
            "Features use only prior match results (Elo/form/H2H/rest) — no dataset rating columns.",
            "This is the live-aligned accuracy estimate; compare to dataset-feature backtest (~93%).",
            "No book odds here — accuracy only, not betting ROI.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[
            "datasets/cs2_newestcombinedmatches.csv",
            "datasets/cs2_all_tiers_games.csv",
            "datasets/cs2_tier1_games.csv",
            "datasets/cs2_tier2_games.csv",
        ],
    )
    parser.add_argument("--from", dest="date_from", default=None)
    parser.add_argument("--to", dest="date_to", default=None)
    parser.add_argument("--elo-k", type=float, default=20.0)
    parser.add_argument("--min-train", type=int, default=None)
    parser.add_argument("--test-window", type=int, default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "logs" / "prematch_backtest"),
    )
    args = parser.parse_args()

    paths = [ROOT / p if not Path(p).is_absolute() else Path(p) for p in args.datasets]
    matches = load_matches(paths)
    if args.date_from:
        d0 = date.fromisoformat(args.date_from)
        matches = [m for m in matches if m["match_date"] >= d0]
    if args.date_to:
        d1 = date.fromisoformat(args.date_to)
        matches = [m for m in matches if m["match_date"] <= d1]
    _print(f"Matches after date filter: {len(matches)}")

    table = build_prematch_feature_table(matches, elo_k=args.elo_k)
    # Drop early matches with cold-start noise? keep all but need min train
    n = len(table)
    min_train = args.min_train or max(800, int(n * 0.4))
    test_window = args.test_window or max(300, int(n * 0.1))
    _print(f"Feature rows: {n}; walk-forward min_train={min_train} window={test_window}")

    preds, folds = walk_forward(
        table, min_train=min_train, test_window=test_window, max_folds=args.max_folds
    )
    summary = summarize(preds, folds)
    summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["elo_k"] = args.elo_k
    summary["min_train"] = min_train
    summary["test_window"] = test_window

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "prematch_predictions.csv"
    summary_path = out_dir / "prematch_summary.json"
    folds_path = out_dir / "prematch_folds.json"

    if preds:
        with preds_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(preds[0].keys()))
            w.writeheader()
            w.writerows(preds)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    folds_path.write_text(json.dumps(folds, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("CS2 PRE-MATCH-ONLY HISTORICAL BACKTEST")
    print("=" * 72)
    print(f"n={summary.get('n_predictions')}  accuracy={summary.get('accuracy')}")
    print(f"avg_conf={summary.get('avg_confidence')}  brier={summary.get('brier_confidence')}  auc={summary.get('roc_auc')}")
    print(f"span={summary.get('first_pred_date')} → {summary.get('last_pred_date')}")
    print("\nBy confidence:")
    for b, s in (summary.get("by_confidence_band") or {}).items():
        print(f"  {b}: n={s['n']} acc={s['accuracy']}")
    print("\nHigh conf:")
    for k in ("conf_ge_0.65", "conf_ge_0.70", "conf_ge_0.75"):
        print(f"  {k}: {summary.get(k)}")
    print("\nFolds:")
    for f in folds:
        print(f"  fold {f['fold']}: n={f['test_rows']} acc={f['accuracy']} brier={f['brier']}")
    print(f"\nWrote {preds_path}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
