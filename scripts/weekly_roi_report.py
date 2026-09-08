#!/usr/bin/env python3
"""Weekly CS2 paper ROI + accuracy digest (Telegram + optional email)."""
from __future__ import annotations

import argparse
import json
import os
import smtplib
import sys
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    PAPER_ALLOW_TIER1,
    PAPER_MAX_EVENT_TIER,
    PAPER_MIN_CONFIDENCE,
    PAPER_MIN_EDGE,
    TELEGRAM_REPORTS_ENABLED,
)
from telegram_notifier import send_telegram_message, telegram_is_configured  # noqa: E402
from tracker import PredictionTracker  # noqa: E402


def _email_send(subject: str, body: str) -> tuple[bool, str]:
    host = os.getenv("SMTP_HOST", "").strip()
    if not host:
        return False, "SMTP_HOST not set"
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip()
    mail_from = os.getenv("SMTP_FROM", user).strip()
    mail_to = os.getenv("SMTP_TO", "").strip() or os.getenv("PAPER_ROI_EMAIL_TO", "").strip()
    if not mail_to:
        return False, "SMTP_TO / PAPER_ROI_EMAIL_TO not set"
    use_tls = os.getenv("SMTP_TLS", "1").strip().lower() in {"1", "true", "yes", "on"}

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = mail_from
    msg["To"] = mail_to
    msg.set_content(body)

    try:
        with smtplib.SMTP(host, port, timeout=30) as smtp:
            if use_tls:
                smtp.starttls()
            if user:
                smtp.login(user, password)
            smtp.send_message(msg)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _fmt_acc(n: object, acc: object, brier: object | None = None) -> str:
    n_i = int(n or 0)
    if n_i <= 0:
        return "n=0"
    acc_f = float(acc or 0)
    if brier is None:
        return f"n={n_i} acc={acc_f:.1%}"
    return f"n={n_i} acc={acc_f:.1%} brier={float(brier):.3f}"


def _accuracy_by_conf(
    tracker: PredictionTracker, *, rolling_days: int
) -> dict[str, dict[str, float | int]]:
    """Hit rate by model confidence band on settled picks."""
    import sqlite3

    buckets = [
        ("50-55%", 0.50, 0.55),
        ("55-60%", 0.55, 0.60),
        ("60-65%", 0.60, 0.65),
        ("65-70%", 0.65, 0.70),
        ("70%+", 0.70, 1.01),
    ]
    out: dict[str, dict[str, float | int]] = {}
    with sqlite3.connect(tracker.db_path) as conn:
        conn.row_factory = sqlite3.Row
        if rolling_days:
            rows = conn.execute(
                """
                SELECT pred_prob, actual_winner, team_a, team_b
                FROM predictions
                WHERE actual_winner IS NOT NULL
                  AND timestamp >= datetime('now', ?)
                """,
                (f"-{int(rolling_days)} days",),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT pred_prob, actual_winner, team_a, team_b
                FROM predictions
                WHERE actual_winner IS NOT NULL
                """
            ).fetchall()
    for label, lo, hi in buckets:
        sel = []
        for r in rows:
            p = float(r["pred_prob"])
            conf = p if p >= 0.5 else 1.0 - p
            if lo <= conf < hi:
                pick = r["team_a"] if p >= 0.5 else r["team_b"]
                sel.append(1 if pick == r["actual_winner"] else 0)
        n = len(sel)
        out[label] = {
            "n": n,
            "acc": round(sum(sel) / n, 4) if n else 0.0,
        }
    return out


def build_report_text(tracker: PredictionTracker) -> tuple[str, dict]:
    tracker.backfill_paper_settlements()
    windows = [7, 30, 90, 365]
    rolling = {d: tracker.get_accuracy(rolling_days=d) for d in windows}
    paper = {
        "all": tracker.get_paper_pnl_summary(None),
        **{f"{d}d": tracker.get_paper_pnl_summary(d) for d in (7, 14, 30, 90, 365)},
    }
    by_tier_30 = tracker.get_accuracy_by_event_tier(rolling_days=30)
    by_tier_90 = tracker.get_accuracy_by_event_tier(rolling_days=90)
    conf_30 = _accuracy_by_conf(tracker, rolling_days=30)
    conf_90 = _accuracy_by_conf(tracker, rolling_days=90)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bot": "cs2-match-predictor",
        "gates": {
            "paper_min_confidence": PAPER_MIN_CONFIDENCE,
            "paper_min_edge": PAPER_MIN_EDGE,
            "paper_max_event_tier": PAPER_MAX_EVENT_TIER,
            "paper_allow_tier1": PAPER_ALLOW_TIER1,
        },
        "rolling_accuracy": {
            str(d): {
                "n": rolling[d].get("resolved_predictions"),
                "acc": rolling[d].get("accuracy"),
                "brier": rolling[d].get("brier_score"),
            }
            for d in windows
        },
        "accuracy_by_tier": {
            "30d": {
                str(k): {
                    "n": v.get("resolved_predictions"),
                    "acc": v.get("accuracy"),
                    "brier": v.get("brier_score"),
                }
                for k, v in by_tier_30.items()
            },
            "90d": {
                str(k): {
                    "n": v.get("resolved_predictions"),
                    "acc": v.get("accuracy"),
                    "brier": v.get("brier_score"),
                }
                for k, v in by_tier_90.items()
            },
        },
        "accuracy_by_confidence": {"30d": conf_30, "90d": conf_90},
        "paper_pnl": paper,
    }

    lines = [
        "CS2 weekly digest",
        f"UTC {payload['generated_at_utc'][:19]}",
        "",
        "Paper gates: "
        f"conf≥{PAPER_MIN_CONFIDENCE:.0%} edge≥{PAPER_MIN_EDGE:.0%} "
        f"tier≤{PAPER_MAX_EVENT_TIER} t1={'on' if PAPER_ALLOW_TIER1 else 'off'}",
        "",
        "Accuracy (all settled):",
    ]
    for d in windows:
        s = payload["rolling_accuracy"][str(d)]
        lines.append(f"  {d:>3}d {_fmt_acc(s['n'], s['acc'], s['brier'])}")

    lines.append("")
    lines.append("Accuracy by event tier (30d):")
    for tier in sorted(by_tier_30.keys()):
        s = by_tier_30[tier]
        n = int(s.get("resolved_predictions") or 0)
        if n <= 0:
            continue
        lines.append(
            f"  T{tier} {_fmt_acc(n, s.get('accuracy'), s.get('brier_score'))}"
        )
    lines.append("Accuracy by event tier (90d):")
    for tier in sorted(by_tier_90.keys()):
        s = by_tier_90[tier]
        n = int(s.get("resolved_predictions") or 0)
        if n <= 0:
            continue
        lines.append(
            f"  T{tier} {_fmt_acc(n, s.get('accuracy'), s.get('brier_score'))}"
        )

    lines.append("")
    lines.append("Accuracy by confidence (30d):")
    for label, s in conf_30.items():
        if int(s["n"]) <= 0:
            continue
        lines.append(f"  {label:>6} {_fmt_acc(s['n'], s['acc'])}")

    lines.append("")
    lines.append("Paper unit P&L:")
    for label in ("7d", "14d", "30d", "90d", "365d", "all"):
        s = paper.get(label) or paper.get("all")
        if label != "all" and label not in paper:
            continue
        s = paper[label]
        lines.append(
            f"  {label:5s} n={s['n']} wr={s['win_rate']} "
            f"pnl={s['units_pnl']:+.2f}u roi={s['roi']}"
        )
    lines.append("")
    target_n = 100
    all_n = int(paper["all"]["n"])
    lines.append(f"Progress to 100 paper bets: {all_n}/{target_n}")
    if all_n < target_n:
        lines.append("Status: SAMPLE TOO SMALL — do not raise stakes")
    elif float(paper["all"]["roi"] or 0) <= 0:
        lines.append("Status: ROI≤0 — keep paper only")
    else:
        lines.append("Status: paper ROI>0 — continue to 100+ then reassess")

    text = "\n".join(lines)
    return text, payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-telegram", action="store_true")
    parser.add_argument("--no-email", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument(
        "--out",
        default=str(ROOT / "logs" / "weekly_roi_report.json"),
        help="Write JSON report path",
    )
    args = parser.parse_args()

    tracker = PredictionTracker()
    text, payload = build_report_text(tracker)
    print(text)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nJSON -> {out}")

    if args.print_only:
        return 0

    if not args.no_telegram and TELEGRAM_REPORTS_ENABLED and telegram_is_configured():
        ok, detail = send_telegram_message(text)
        print(f"Telegram: {'ok' if ok else 'fail'} ({detail})")
    else:
        print("Telegram: skipped")

    if not args.no_email:
        ok, detail = _email_send("CS2 weekly paper ROI", text)
        print(f"Email: {'ok' if ok else 'skip/fail'} ({detail})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
