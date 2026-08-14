#!/usr/bin/env python3
"""
Full historical CS2 backtest on the global match datasets.

This is what you asked for:
  - Load the entire (or date-windowed) history of completed matches from datasets/
  - Walk forward in time: train only on past matches, predict the next batch
  - Compare predicted winner vs actual result for every held-out match
  - Report overall accuracy + confidence-band breakdown
  - Write a per-match predictions ledger (not limited to live bot picks)

Does NOT use the small live SQLite prediction log. Uses Kaggle/history CSVs.

Examples:
  .venv/bin/python scripts/backtest_historical.py
  .venv/bin/python scripts/backtest_historical.py --lookback-days 730 --max-folds 8
  .venv/bin/python scripts/backtest_historical.py --from 2024-01-01 --to 2026-08-01
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep thread use sane on small VPS
os.environ.setdefault("OMP_NUM_THREADS", os.getenv("CS2_TRAIN_THREADS", "2"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.getenv("CS2_TRAIN_THREADS", "2"))
os.environ.setdefault("MKL_NUM_THREADS", os.getenv("CS2_TRAIN_THREADS", "2"))
os.environ.setdefault("LGBM_NUM_THREADS", os.getenv("CS2_TRAIN_THREADS", "2"))

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from model import CS2BettingModel  # noqa: E402


def _print(msg: str) -> None:
    print(f"[backtest_historical] {msg}", flush=True)


def _safe_roc_auc(y_true: np.ndarray, proba: np.ndarray) -> float | None:
    classes = np.unique(y_true.astype(int))
    if len(classes) < 2:
        return None
    return round(float(roc_auc_score(y_true, proba)), 4)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def _bootstrap_accuracy(correct: np.ndarray, n_boot: int = 400, seed: int = 42) -> tuple[float, float]:
    if len(correct) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(correct, size=len(correct), replace=True).mean()) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [5, 95])
    return float(lo), float(hi)


def conf_band(conf: float) -> str:
    if conf < 0.55:
        return "50-55"
    if conf < 0.60:
        return "55-60"
    if conf < 0.65:
        return "60-65"
    if conf < 0.70:
        return "65-70"
    if conf < 0.75:
        return "70-75"
    if conf < 0.80:
        return "75-80"
    return "80+"


def run_walk_forward(
    prepared,
    *,
    feature_columns: list[str],
    target_column: str,
    min_train_rows: int,
    test_window: int,
    max_folds: int | None,
    step_rows: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Expanding-window walk-forward.
    Returns (prediction_rows, fold_summaries).
    """
    import polars as pl
    from model import CS2BettingModel as _M

    chronological = prepared.sort("match_date")
    total = chronological.height
    if total < min_train_rows + 50:
        raise ValueError(
            f"Not enough rows for walk-forward (have {total}, need > {min_train_rows + 50})"
        )

    helper = _M(feature_columns=feature_columns)
    preds: list[dict[str, Any]] = []
    folds: list[dict[str, Any]] = []

    start = min_train_rows
    fold_i = 0
    step = step_rows if step_rows and step_rows > 0 else test_window

    while start < total:
        if max_folds is not None and fold_i >= max_folds:
            break
        test_end = min(total, start + test_window)
        train_frame = chronological.slice(0, start)
        test_frame = chronological.slice(start, test_end - start)
        if test_frame.is_empty():
            break

        y_train = train_frame.get_column(target_column).to_numpy()
        counts = np.bincount(y_train.astype(int))
        nonzero = counts[counts > 0]
        if len(nonzero) < 2 or nonzero.min() < 2:
            start = test_end
            continue

        calibration_cv = max(2, min(5, int(nonzero.min())))
        estimator = helper._make_calibrator(cv=calibration_cv)
        _print(
            f"Fold {fold_i + 1}: train={train_frame.height} test={test_frame.height} "
            f"({train_frame.get_column('match_date')[0]} … {train_frame.get_column('match_date')[-1]} "
            f"→ predict {test_frame.get_column('match_date')[0]} … {test_frame.get_column('match_date')[-1]})"
        )
        estimator.fit(train_frame.select(feature_columns).to_numpy(), y_train)

        X_test = test_frame.select(feature_columns).to_numpy()
        y_test = test_frame.get_column(target_column).to_numpy()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            proba = estimator.predict_proba(X_test)[:, 1]
        y_hat = (proba >= 0.5).astype(int)
        correct = (y_hat == y_test.astype(int)).astype(int)

        # Optional identity columns
        dates = test_frame.get_column("match_date").to_list()
        sources = (
            test_frame.get_column("dataset_source").to_list()
            if "dataset_source" in test_frame.columns
            else [""] * test_frame.height
        )
        match_ids = (
            test_frame.get_column("match_id").to_list()
            if "match_id" in test_frame.columns
            else list(range(start, test_end))
        )

        for i in range(test_frame.height):
            p = float(proba[i])
            conf = p if p >= 0.5 else 1.0 - p
            pred_side = "team_a" if p >= 0.5 else "team_b"
            actual_side = "team_a" if int(y_test[i]) == 1 else "team_b"
            preds.append(
                {
                    "fold": fold_i + 1,
                    "match_date": str(dates[i]) if dates[i] is not None else "",
                    "match_id": match_ids[i],
                    "dataset_source": sources[i],
                    "label": int(y_test[i]),
                    "pred_prob_team_a": round(p, 6),
                    "pred_side": pred_side,
                    "actual_side": actual_side,
                    "confidence": round(conf, 4),
                    "correct": int(correct[i]),
                    "conf_band": conf_band(conf),
                }
            )

        fold_acc = float(accuracy_score(y_test, y_hat))
        fold_brier = float(brier_score_loss(y_test, proba))
        folds.append(
            {
                "fold": fold_i + 1,
                "train_rows": int(train_frame.height),
                "test_rows": int(test_frame.height),
                "train_end": str(train_frame.get_column("match_date")[-1]),
                "test_start": str(dates[0]) if dates else None,
                "test_end": str(dates[-1]) if dates else None,
                "accuracy": round(fold_acc, 4),
                "brier": round(fold_brier, 4),
                "roc_auc": _safe_roc_auc(y_test, proba),
                "log_loss": round(float(log_loss(y_test, proba, labels=[0, 1])), 4),
            }
        )
        fold_i += 1
        start += step

    return preds, folds


def summarize(preds: list[dict[str, Any]], folds: list[dict[str, Any]]) -> dict[str, Any]:
    if not preds:
        return {"n": 0, "accuracy": None, "folds": folds}
    correct = np.array([p["correct"] for p in preds], dtype=float)
    confs = np.array([p["confidence"] for p in preds], dtype=float)
    # Brier on confidence vs correct (winner-side)
    brier = float(np.mean((confs - correct) ** 2))
    # Also team_a probability brier vs label
    proba_a = np.array([p["pred_prob_team_a"] for p in preds], dtype=float)
    labels = np.array([p["label"] for p in preds], dtype=float)
    brier_a = float(np.mean((proba_a - labels) ** 2))
    acc = float(correct.mean())
    lo, hi = _bootstrap_accuracy(correct)

    bands: dict[str, list[int]] = {}
    for p in preds:
        bands.setdefault(p["conf_band"], []).append(p["correct"])
    by_band = {
        b: {
            "n": len(v),
            "accuracy": round(sum(v) / len(v), 4) if v else None,
            "avg_conf": round(
                float(np.mean([p["confidence"] for p in preds if p["conf_band"] == b])),
                4,
            ),
        }
        for b, v in sorted(bands.items())
    }

    # High-conf slices
    def slice_acc(min_c: float) -> dict[str, Any]:
        sub = [p for p in preds if p["confidence"] >= min_c]
        if not sub:
            return {"n": 0, "accuracy": None}
        c = [p["correct"] for p in sub]
        return {"n": len(sub), "accuracy": round(sum(c) / len(sub), 4)}

    return {
        "n_predictions": len(preds),
        "accuracy": round(acc, 4),
        "accuracy_ci_90": [round(lo, 4), round(hi, 4)],
        "avg_confidence": round(float(confs.mean()), 4),
        "brier_confidence": round(brier, 4),
        "brier_team_a_prob": round(brier_a, 4),
        "roc_auc": _safe_roc_auc(labels, proba_a),
        "by_confidence_band": by_band,
        "conf_ge_0.65": slice_acc(0.65),
        "conf_ge_0.70": slice_acc(0.70),
        "conf_ge_0.75": slice_acc(0.75),
        "folds": folds,
        "n_folds": len(folds),
        "first_pred_date": preds[0]["match_date"],
        "last_pred_date": preds[-1]["match_date"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="Only use matches within this many days of today (default: all history)",
    )
    parser.add_argument("--from", dest="date_from", default=None, help="YYYY-MM-DD filter on match_date")
    parser.add_argument("--to", dest="date_to", default=None, help="YYYY-MM-DD filter on match_date")
    parser.add_argument(
        "--min-train-rows",
        type=int,
        default=None,
        help="Min rows before first test fold (default: max(500, 40% of data))",
    )
    parser.add_argument(
        "--test-window",
        type=int,
        default=None,
        help="Rows per test fold (default: max(200, 10% of data))",
    )
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        help="Cap number of walk-forward folds (default: no cap until data ends)",
    )
    parser.add_argument(
        "--step-rows",
        type=int,
        default=None,
        help="Advance this many rows each fold (default: = test-window, non-overlapping)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "logs" / "historical_backtest"),
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = CS2BettingModel()
    _print("Loading global match history from datasets/ …")
    frame = model.load_training_frame(lookback_days=args.lookback_days)
    _print(f"Raw prepared sources loaded; preparing features …")
    prepared = model.prepare_training_frame(frame, lookback_days=args.lookback_days)
    _print(f"Prepared rows: {prepared.height}")

    if "match_date" not in prepared.columns:
        raise SystemExit("Prepared frame has no match_date — cannot walk forward in time")

    # Optional date window after prepare
    import polars as pl

    d0 = _parse_date(args.date_from)
    d1 = _parse_date(args.date_to)
    if d0 or d1:
        # match_date may be string/date
        dates = prepared.get_column("match_date").to_list()
        # filter via python for robustness
        mask = []
        for v in dates:
            try:
                if hasattr(v, "year"):
                    dv = v if not hasattr(v, "date") else (v.date() if callable(getattr(v, "date", None)) else v)
                    if hasattr(dv, "date") and callable(dv.date):
                        dv = dv.date()
                else:
                    s = str(v)[:10]
                    dv = date.fromisoformat(s)
            except Exception:
                mask.append(False)
                continue
            ok = True
            if d0 and dv < d0:
                ok = False
            if d1 and dv > d1:
                ok = False
            mask.append(ok)
        prepared = prepared.filter(pl.Series(mask))
        _print(f"After date filter: {prepared.height} rows")

    total = prepared.height
    min_train = args.min_train_rows or max(500, int(total * 0.4))
    test_window = args.test_window or max(200, int(total * 0.1))
    _print(
        f"Walk-forward: min_train={min_train} test_window={test_window} "
        f"max_folds={args.max_folds or '∞'} step={args.step_rows or test_window}"
    )

    preds, folds = run_walk_forward(
        prepared,
        feature_columns=list(model.feature_columns),
        target_column="label",
        min_train_rows=min_train,
        test_window=test_window,
        max_folds=args.max_folds,
        step_rows=args.step_rows,
    )
    summary = summarize(preds, folds)
    summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["lookback_days"] = args.lookback_days
    summary["date_from"] = args.date_from
    summary["date_to"] = args.date_to
    summary["min_train_rows"] = min_train
    summary["test_window"] = test_window
    summary["notes"] = [
        "Walk-forward: each fold trains only on earlier matches, predicts later ones.",
        "Uses full Kaggle/history datasets under datasets/, NOT the live Telegram pick log.",
        "Features come from dataset rows; some source CSVs embed precomputed stats — treat as upper bound if leakage exists.",
        "This measures winner-pick accuracy, not book ROI (no odds in most historical rows).",
    ]

    preds_path = out_dir / "historical_predictions.csv"
    folds_path = out_dir / "historical_folds.json"
    summary_path = out_dir / "historical_summary.json"

    if preds:
        with preds_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(preds[0].keys()))
            w.writeheader()
            w.writerows(preds)
    else:
        preds_path.write_text("", encoding="utf-8")

    folds_path.write_text(json.dumps(folds, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _print(f"Predictions -> {preds_path}")
    _print(f"Folds       -> {folds_path}")
    _print(f"Summary     -> {summary_path}")

    print("\n" + "=" * 72)
    print("CS2 GLOBAL HISTORY BACKTEST (walk-forward)")
    print("=" * 72)
    print(f"Predictions scored: {summary['n_predictions']}")
    if summary["n_predictions"]:
        print(
            f"Overall accuracy:  {summary['accuracy']:.1%}  "
            f"90% CI [{summary['accuracy_ci_90'][0]:.1%}, {summary['accuracy_ci_90'][1]:.1%}]"
        )
        print(f"Avg confidence:    {summary['avg_confidence']:.1%}")
        print(f"Brier (conf):      {summary['brier_confidence']:.4f}  (0.25 ≈ random)")
        print(f"ROC-AUC:           {summary['roc_auc']}")
        print(f"Date span:         {summary['first_pred_date']} → {summary['last_pred_date']}")
        print(f"Folds:             {summary['n_folds']}")
        print("\nBy confidence band:")
        for band, s in summary["by_confidence_band"].items():
            print(f"  {band:>6}: n={s['n']:>5}  acc={s['accuracy']}  avg_conf={s['avg_conf']}")
        print("\nHigh-confidence slices:")
        for key in ("conf_ge_0.65", "conf_ge_0.70", "conf_ge_0.75"):
            s = summary[key]
            print(f"  {key}: n={s['n']}  acc={s['accuracy']}")
        print("\nPer fold:")
        for f in folds:
            print(
                f"  fold {f['fold']}: n={f['test_rows']} acc={f['accuracy']} "
                f"brier={f['brier']}  {f['test_start']} → {f['test_end']}"
            )
    print("\nNotes:")
    for n in summary["notes"]:
        print(f"  - {n}")

    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
