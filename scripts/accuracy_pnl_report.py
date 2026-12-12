#!/usr/bin/env python3
"""CS2 live accuracy + paper unit-P&L report (for paper-trade review)."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    CONFIDENCE_THRESHOLD,
    PAPER_ALLOW_TIER1,
    PAPER_MAX_EVENT_TIER,
    PAPER_MIN_CONFIDENCE,
    PAPER_MIN_EDGE,
    SQLITE_DB,
)
from tracker import PredictionTracker  # noqa: E402


def _norm(s: object) -> str:
    return str(s or "").strip().lower()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=SQLITE_DB)
    parser.add_argument("--json", action="store_true", help="Emit JSON only")
    parser.add_argument(
        "--export",
        type=str,
        default="",
        help="Optional path to write paper ledger CSV of bettable resolved picks",
    )
    args = parser.parse_args()

    tracker = PredictionTracker(db_path=args.db)
    # Settle any pending paper rows that already have winners + odds.
    backfilled = tracker.backfill_paper_settlements()

    windows = [7, 14, 30, 60, 90, 365]
    rolling = {d: tracker.get_accuracy(rolling_days=d) for d in windows}
    paper = {
        "all": tracker.get_paper_pnl_summary(None),
        **{f"{d}d": tracker.get_paper_pnl_summary(d) for d in (30, 90, 365)},
    }

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT match_id, team_a, team_b, pred_prob, actual_winner, event_tier,
               timestamp, winner_decimal_odds, edge, should_bet, paper_pnl_units,
               paper_stake_units, market_implied_winner
        FROM predictions
        WHERE actual_winner IS NOT NULL AND TRIM(actual_winner) != ''
        ORDER BY timestamp DESC
        """
    ).fetchall()

    def conf(r):
        p = float(r["pred_prob"])
        return p if p >= 0.5 else 1.0 - p

    def pred(r):
        p = float(r["pred_prob"])
        return r["team_a"] if p >= 0.5 else r["team_b"]

    def ok(r):
        return _norm(pred(r)) == _norm(r["actual_winner"])

    filters = {
        "all_resolved": list(rows),
        f"conf>={CONFIDENCE_THRESHOLD:.0%}": [r for r in rows if conf(r) >= CONFIDENCE_THRESHOLD],
        f"conf>={PAPER_MIN_CONFIDENCE:.0%}": [r for r in rows if conf(r) >= PAPER_MIN_CONFIDENCE],
        f"tier<={PAPER_MAX_EVENT_TIER}": [
            r for r in rows if int(r["event_tier"] or 99) <= PAPER_MAX_EVENT_TIER
        ],
        f"tier<={PAPER_MAX_EVENT_TIER} & conf>={PAPER_MIN_CONFIDENCE:.0%}": [
            r
            for r in rows
            if int(r["event_tier"] or 99) <= PAPER_MAX_EVENT_TIER
            and conf(r) >= PAPER_MIN_CONFIDENCE
        ],
        "should_bet=1": [r for r in rows if int(r["should_bet"] or 0) == 1],
        "should_bet=1 with odds": [
            r
            for r in rows
            if int(r["should_bet"] or 0) == 1
            and r["winner_decimal_odds"] is not None
            and float(r["winner_decimal_odds"]) > 1.0
        ],
    }

    def stats(subset):
        if not subset:
            return {"n": 0, "acc": None, "brier": None, "avg_conf": None}
        n = len(subset)
        acc = sum(1 for r in subset if ok(r)) / n
        brier = sum((conf(r) - (1.0 if ok(r) else 0.0)) ** 2 for r in subset) / n
        avg_c = sum(conf(r) for r in subset) / n
        return {
            "n": n,
            "acc": round(acc, 4),
            "brier": round(brier, 4),
            "avg_conf": round(avg_c, 4),
        }

    filter_stats = {k: stats(v) for k, v in filters.items()}

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "paper_backfilled": backfilled,
        "rolling_accuracy": {
            str(d): {
                "resolved": rolling[d].get("resolved_predictions"),
                "accuracy": rolling[d].get("accuracy"),
                "brier": rolling[d].get("brier_score"),
                "high_conf_acc": rolling[d].get("high_confidence_accuracy"),
                "high_conf_n": rolling[d].get("high_confidence_count"),
            }
            for d in windows
        },
        "filters": filter_stats,
        "paper_pnl": paper,
        "clv": {
            "paper_all": tracker.get_clv_summary(should_bet_only=True),
            "all_priced": tracker.get_clv_summary(should_bet_only=False),
        },
        "thresholds": {
            "confidence": CONFIDENCE_THRESHOLD,
            "paper_min_confidence": PAPER_MIN_CONFIDENCE,
            "paper_min_edge": PAPER_MIN_EDGE,
            "paper_max_event_tier": PAPER_MAX_EVENT_TIER,
            "paper_allow_tier1": PAPER_ALLOW_TIER1,
        },
        "notes": [
            "Offline train accuracy is not used here — live resolved picks only.",
            "Paper bet gate: conf + tier + min market edge + odds (T1 off by default).",
            "Paper P&L requires should_bet=1 and logged winner_decimal_odds.",
            "Historical rows without odds have accuracy but no unit P&L.",
            "CLV is diagnostic; paper P&L still uses call-time winner_decimal_odds.",
        ],
    }

    if args.export:
        import csv

        export_path = Path(args.export)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        with export_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "timestamp",
                    "match_id",
                    "team_a",
                    "team_b",
                    "predicted",
                    "actual",
                    "conf",
                    "odds",
                    "edge",
                    "stake",
                    "pnl",
                    "result",
                    "event_tier",
                ]
            )
            for r in rows:
                if int(r["should_bet"] or 0) != 1:
                    continue
                if r["paper_pnl_units"] is None:
                    continue
                c = conf(r)
                p = pred(r)
                w.writerow(
                    [
                        r["timestamp"],
                        r["match_id"],
                        r["team_a"],
                        r["team_b"],
                        p,
                        r["actual_winner"],
                        round(c, 4),
                        r["winner_decimal_odds"],
                        r["edge"],
                        r["paper_stake_units"],
                        r["paper_pnl_units"],
                        "win" if ok(r) else "loss",
                        r["event_tier"],
                    ]
                )
        report["export_path"] = str(export_path)

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("CS2 Accuracy + Paper P&L Report")
    print("=" * 72)
    print(f"Generated: {report['generated_at_utc']}  paper_backfilled={backfilled}")
    print("\n-- Rolling live accuracy --")
    for d in windows:
        s = report["rolling_accuracy"][str(d)]
        print(
            f"  {d:>3}d  n={s['resolved']!s:>4}  acc={s['accuracy']}  "
            f"brier={s['brier']}  hi_conf={s['high_conf_acc']} (n={s['high_conf_n']})"
        )
    print("\n-- Filter accuracy (all-time resolved) --")
    for name, s in filter_stats.items():
        print(f"  {name:40s}  n={s['n']:>4}  acc={s['acc']}  brier={s['brier']}")
    print("\n-- Paper unit P&L (requires odds + should_bet) --")
    for label, s in paper.items():
        print(
            f"  {label:6s}  n={s['n']:>3}  wr={s['win_rate']}  "
            f"pnl={s['units_pnl']:+.2f}u  roi={s['roi']}  "
            f"staked={s['units_staked']}  avg_odds={s['avg_odds']}"
        )
    print("\n-- Closer-line CLV (diagnostic; paper still uses call price) --")
    for label, s in report["clv"].items():
        mean = s.get("mean_clv")
        mean_txt = f"{mean:+.4f}" if mean is not None else "n/a"
        print(f"  {label:12s}  n={s['n']:>3}  mean_clv={mean_txt}")
    print("\nNotes:")
    for n in report["notes"]:
        print(f"  - {n}")
    if args.export:
        print(f"\nExported paper ledger -> {args.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
