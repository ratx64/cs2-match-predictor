#!/usr/bin/env python3
"""
Historical paper-trade simulation for CS2.

Replays *stored* predictions that already have actual winners through the
paper gates (conf / tier / edge / T1 kill-switch).

Odds modes:
  real      — only rows with logged winner_decimal_odds (live paper path)
  synthetic — invent decimal odds from model conf with book juice
              (clearly labeled; use when history has no market odds)
  both      — real when present, else synthetic

Examples:
  .venv/bin/python scripts/simulate_paper.py --from 2025-01-01 --to 2026-08-10
  .venv/bin/python scripts/simulate_paper.py --odds-mode real
  .venv/bin/python scripts/simulate_paper.py --min-conf 0.75 --allow-tier1 \\
      --min-edge 0.05 --odds-mode synthetic --label conf75_t2
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    PAPER_ALLOW_TIER1,
    PAPER_MAX_EVENT_TIER,
    PAPER_MIN_CONFIDENCE,
    PAPER_MIN_EDGE,
    PAPER_UNIT_STAKE,
    SQLITE_DB,
)
from tracker import evaluate_paper_bet  # noqa: E402


def _print(msg: str) -> None:
    print(f"[simulate_paper] {msg}")


def _norm(s: object) -> str:
    return str(s or "").strip().lower()


def _bootstrap_roi(pnl: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    if len(pnl) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(pnl, size=len(pnl), replace=True).mean()) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [5, 95])
    return float(lo), float(hi)


def load_resolved(db_path: str) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT id, match_id, team_a, team_b, pred_prob, actual_winner, event_tier,
               event_name, timestamp, winner_decimal_odds, team_a_decimal_odds,
               team_b_decimal_odds, edge, market_implied_winner, should_bet
        FROM predictions
        WHERE actual_winner IS NOT NULL AND TRIM(actual_winner) != ''
        ORDER BY timestamp ASC
        """
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def in_window(ts: datetime | None, date_from: datetime | None, date_to: datetime | None) -> bool:
    if ts is None:
        return True
    if date_from and ts < date_from:
        return False
    if date_to and ts >= date_to:
        return False
    return True


def confidence(pred_prob: float) -> float:
    p = float(pred_prob)
    return p if p >= 0.5 else 1.0 - p


def predicted_winner(row: dict) -> str:
    p = float(row["pred_prob"])
    return row["team_a"] if p >= 0.5 else row["team_b"]


def resolve_odds(
    row: dict,
    *,
    odds_mode: str,
    juice: float,
) -> tuple[float | None, float | None, str]:
    """
    Returns (winner_decimal_odds, edge, odds_source).
    edge = model_conf - market_fair (devig single-side approx 1/odds when only one price).
    """
    conf = confidence(row["pred_prob"])
    real = row.get("winner_decimal_odds")
    real_f = float(real) if real is not None else None
    if real_f is not None and real_f <= 1.0:
        real_f = None

    stored_edge = row.get("edge")
    stored_edge_f = float(stored_edge) if stored_edge is not None else None

    if odds_mode == "real":
        if real_f is None:
            return None, stored_edge_f, "missing"
        market_fair = 1.0 / real_f
        edge = stored_edge_f if stored_edge_f is not None else conf - market_fair
        return real_f, edge, "real"

    if odds_mode == "synthetic":
        # No historical book line: settle at model-fair price minus juice.
        # Edge for *gating* is vs a coin-flip market (conf - 0.5), not vs the
        # synthetic price (that would always equal -juice and never pass gates).
        fair = 1.0 / max(conf, 1e-6)
        synth = fair * (1.0 - float(juice))
        if synth <= 1.0:
            synth = 1.01
        edge = conf - 0.5
        return synth, edge, "synthetic"

    # both
    if real_f is not None:
        market_fair = 1.0 / real_f
        edge = stored_edge_f if stored_edge_f is not None else conf - market_fair
        return real_f, edge, "real"
    fair = 1.0 / max(conf, 1e-6)
    synth = fair * (1.0 - float(juice))
    if synth <= 1.0:
        synth = 1.01
    edge = conf - 0.5
    return synth, edge, "synthetic"


def simulate(
    rows: list[dict],
    *,
    date_from: datetime | None,
    date_to: datetime | None,
    min_conf: float,
    min_edge: float,
    max_tier: int,
    allow_tier1: bool,
    odds_mode: str,
    juice: float,
    unit: float,
    require_gate: bool,
) -> tuple[list[dict], dict]:
    ledger: list[dict] = []
    skip_reasons: dict[str, int] = {}
    # One paper bet per match_id (first prediction in time order).
    seen_matches: set[str] = set()

    for row in rows:
        ts = parse_ts(row.get("timestamp"))
        if not in_window(ts, date_from, date_to):
            continue

        mid = str(row.get("match_id") or "")
        if mid and mid in seen_matches:
            skip_reasons["duplicate_match_id"] = skip_reasons.get("duplicate_match_id", 0) + 1
            continue

        conf = confidence(row["pred_prob"])
        tier = int(row.get("event_tier") or 3)
        odds, edge, odds_src = resolve_odds(row, odds_mode=odds_mode, juice=juice)

        if require_gate:
            ok, reason = evaluate_paper_bet(
                confidence=conf,
                event_tier=tier,
                edge=edge,
                winner_decimal_odds=odds,
                min_confidence=min_conf,
                min_edge=min_edge,
                max_event_tier=max_tier,
                allow_tier1=allow_tier1,
            )
            if not ok:
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                continue
        else:
            # Accuracy-only path still needs a pick
            if conf < min_conf or tier > max_tier or (tier == 1 and not allow_tier1):
                skip_reasons["failed_basic_gate"] = skip_reasons.get("failed_basic_gate", 0) + 1
                continue
            if odds is None:
                skip_reasons["missing odds"] = skip_reasons.get("missing odds", 0) + 1
                continue

        if mid:
            seen_matches.add(mid)

        pred = predicted_winner(row)
        won = _norm(pred) == _norm(row["actual_winner"])
        pnl = unit * (float(odds) - 1.0) if won else -unit
        ledger.append(
            {
                "timestamp": row.get("timestamp"),
                "match_id": row.get("match_id"),
                "team_a": row.get("team_a"),
                "team_b": row.get("team_b"),
                "predicted": pred,
                "actual": row.get("actual_winner"),
                "event_tier": tier,
                "event_name": row.get("event_name"),
                "conf": round(conf, 4),
                "edge": round(float(edge), 4) if edge is not None else None,
                "odds": round(float(odds), 3),
                "odds_source": odds_src,
                "won": won,
                "stake_units": unit,
                "pnl_units": round(pnl, 4),
            }
        )

    # equity
    eq = 0.0
    for item in ledger:
        eq += float(item["pnl_units"])
        item["equity_units"] = round(eq, 4)

    if not ledger:
        summary = {
            "n_bets": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": None,
            "units_staked": 0.0,
            "units_pnl": 0.0,
            "roi": None,
            "avg_odds": None,
            "avg_conf": None,
            "avg_edge": None,
            "max_drawdown_units": 0.0,
            "roi_ci_lo": None,
            "roi_ci_hi": None,
            "final_equity": 0.0,
            "skip_reasons": skip_reasons,
            "real_odds_bets": 0,
            "synthetic_odds_bets": 0,
        }
        return ledger, summary

    pnl = np.array([x["pnl_units"] for x in ledger], dtype=float)
    wins = sum(1 for x in ledger if x["won"])
    n = len(ledger)
    equity = np.cumsum(pnl)
    peak = np.maximum.accumulate(equity)
    dd = float((equity - peak).min())
    lo, hi = _bootstrap_roi(pnl)
    staked = float(n * unit)
    total_pnl = float(pnl.sum())
    real_n = sum(1 for x in ledger if x["odds_source"] == "real")
    synth_n = sum(1 for x in ledger if x["odds_source"] == "synthetic")
    summary = {
        "n_bets": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate": round(wins / n, 4),
        "units_staked": round(staked, 2),
        "units_pnl": round(total_pnl, 2),
        "roi": round(total_pnl / staked, 4) if staked else None,
        "avg_odds": round(float(np.mean([x["odds"] for x in ledger])), 3),
        "avg_conf": round(float(np.mean([x["conf"] for x in ledger])), 4),
        "avg_edge": round(
            float(np.mean([x["edge"] for x in ledger if x["edge"] is not None])), 4
        ),
        "max_drawdown_units": round(dd, 2),
        "roi_ci_lo": round(lo, 4),
        "roi_ci_hi": round(hi, 4),
        "final_equity": round(float(equity[-1]), 2),
        "skip_reasons": skip_reasons,
        "real_odds_bets": real_n,
        "synthetic_odds_bets": synth_n,
        "first_bet": ledger[0]["timestamp"],
        "last_bet": ledger[-1]["timestamp"],
    }
    return ledger, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=SQLITE_DB)
    parser.add_argument("--from", dest="date_from", default=None, help="YYYY-MM-DD UTC inclusive")
    parser.add_argument("--to", dest="date_to", default=None, help="YYYY-MM-DD UTC inclusive")
    parser.add_argument("--min-conf", type=float, default=PAPER_MIN_CONFIDENCE)
    parser.add_argument("--min-edge", type=float, default=PAPER_MIN_EDGE)
    parser.add_argument("--max-tier", type=int, default=PAPER_MAX_EVENT_TIER)
    parser.add_argument(
        "--allow-tier1",
        action="store_true",
        default=PAPER_ALLOW_TIER1,
        help="Allow tier-1 events in the sim",
    )
    parser.add_argument(
        "--odds-mode",
        choices=["real", "synthetic", "both"],
        default="both",
        help="real=only logged odds; synthetic=model-implied with juice; both=prefer real",
    )
    parser.add_argument(
        "--juice",
        type=float,
        default=0.05,
        help="Synthetic book overround vs fair model price (default 5%)",
    )
    parser.add_argument("--unit", type=float, default=PAPER_UNIT_STAKE)
    parser.add_argument(
        "--accuracy-only",
        action="store_true",
        help="Skip edge requirement (still need odds for unit P&L)",
    )
    parser.add_argument("--label", default="cs2_hist")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "logs" / "paper_sims"),
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from datetime import timedelta

    date_from = None
    date_to = None
    if args.date_from:
        date_from = datetime.fromisoformat(args.date_from).replace(tzinfo=timezone.utc)
    if args.date_to:
        # exclusive end at next calendar day (to is inclusive)
        date_to = datetime.fromisoformat(args.date_to).replace(
            tzinfo=timezone.utc, hour=0, minute=0, second=0, microsecond=0
        ) + timedelta(days=1)

    rows = load_resolved(args.db)
    _print(f"Resolved predictions loaded: {len(rows)}")

    require_gate = not args.accuracy_only
    # accuracy-only still uses conf/tier; edge optional via min_edge= very negative
    min_edge = args.min_edge if require_gate else -1.0

    ledger, summary = simulate(
        rows,
        date_from=date_from,
        date_to=date_to,
        min_conf=args.min_conf,
        min_edge=min_edge,
        max_tier=args.max_tier,
        allow_tier1=bool(args.allow_tier1),
        odds_mode=args.odds_mode,
        juice=args.juice,
        unit=args.unit,
        require_gate=require_gate,
    )

    summary.update(
        {
            "label": args.label,
            "date_from": args.date_from,
            "date_to": args.date_to,
            "min_conf": args.min_conf,
            "min_edge": args.min_edge if require_gate else None,
            "max_tier": args.max_tier,
            "allow_tier1": bool(args.allow_tier1),
            "odds_mode": args.odds_mode,
            "juice": args.juice if args.odds_mode in {"synthetic", "both"} else None,
            "unit": args.unit,
            "require_full_paper_gate": require_gate,
            "warning": (
                "Synthetic odds are NOT book prices — P&L is illustrative only. "
                "Prefer odds_mode=real once live logging fills history."
                if summary.get("synthetic_odds_bets", 0)
                else None
            ),
        }
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.label)
    ledger_path = out_dir / f"{safe}_ledger.csv"
    equity_path = out_dir / f"{safe}_equity.csv"
    summary_path = out_dir / f"{safe}_summary.json"

    import csv

    fields = [
        "timestamp",
        "match_id",
        "team_a",
        "team_b",
        "predicted",
        "actual",
        "event_tier",
        "event_name",
        "conf",
        "edge",
        "odds",
        "odds_source",
        "won",
        "stake_units",
        "pnl_units",
        "equity_units",
    ]
    with ledger_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in ledger:
            w.writerow({k: row.get(k) for k in fields})

    with equity_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "equity_units", "pnl_units"])
        w.writeheader()
        for row in ledger:
            w.writerow(
                {
                    "timestamp": row["timestamp"],
                    "equity_units": row["equity_units"],
                    "pnl_units": row["pnl_units"],
                }
            )

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print(f"Ledger  -> {ledger_path}")
    _print(f"Equity  -> {equity_path}")
    _print(f"Summary -> {summary_path}")

    print("\n=== CS2 historical paper sim ===")
    print(f"label: {args.label}")
    print(
        f"gates: conf≥{args.min_conf:.0%} edge≥{args.min_edge if require_gate else 'n/a'} "
        f"tier≤{args.max_tier} t1={'on' if args.allow_tier1 else 'off'} odds_mode={args.odds_mode}"
    )
    print(
        f"n={summary['n_bets']} wr={summary['win_rate']} "
        f"pnl={summary['units_pnl']}u roi={summary['roi']} "
        f"ci=[{summary['roi_ci_lo']}, {summary['roi_ci_hi']}] "
        f"maxDD={summary['max_drawdown_units']}u"
    )
    print(
        f"odds mix: real={summary['real_odds_bets']} synthetic={summary['synthetic_odds_bets']}"
    )
    if summary.get("skip_reasons"):
        top = sorted(summary["skip_reasons"].items(), key=lambda x: -x[1])[:8]
        print("top skip reasons:", top)
    if summary.get("warning"):
        print("WARNING:", summary["warning"])
    if summary["n_bets"] < 100:
        print("NOTE: sample < 100 — treat ROI as provisional.")
    if (
        summary.get("roi_ci_hi") is not None
        and summary["roi_ci_hi"] == summary["roi_ci_hi"]
        and summary["roi_ci_hi"] < 0
    ):
        print("NOTE: 90% CI entirely below 0 on this window.")

    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
