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


def build_report_text(tracker: PredictionTracker) -> tuple[str, dict]:
    tracker.backfill_paper_settlements()
    windows = [7, 30, 90, 365]
    rolling = {d: tracker.get_accuracy(rolling_days=d) for d in windows}
    paper = {
        "all": tracker.get_paper_pnl_summary(None),
        **{f"{d}d": tracker.get_paper_pnl_summary(d) for d in (30, 90, 365)},
    }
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
        "paper_pnl": paper,
    }

    lines = [
        "CS2 weekly paper ROI",
        f"UTC {payload['generated_at_utc'][:19]}",
        "",
        "Gates: "
        f"conf≥{PAPER_MIN_CONFIDENCE:.0%} edge≥{PAPER_MIN_EDGE:.0%} "
        f"tier≤{PAPER_MAX_EVENT_TIER} t1={'on' if PAPER_ALLOW_TIER1 else 'off'}",
        "",
        "Accuracy:",
    ]
    for d in windows:
        s = payload["rolling_accuracy"][str(d)]
        lines.append(f"  {d:>3}d n={s['n']} acc={s['acc']} brier={s['brier']}")
    lines.append("")
    lines.append("Paper unit P&L:")
    for label, s in paper.items():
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
