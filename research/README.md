# Independent research (2026-12-21)

Adversarial audit of the CS2 Match Prediction Engine. Not a product spec. The project was **archived 28 December 2026** on the basis of this audit.

| File | What |
|---|---|
| [independent-audit-2026-12-21.md](independent-audit-2026-12-21.md) | Deliverables 1–10 and the rebuild question |
| [external-literature-2026-12-21.md](external-literature-2026-12-21.md) | Cited literature pass (partial; 23/24 claims retained) |
| [audit_metrics_2026-12-21.json](audit_metrics_2026-12-21.json) | Frozen numbers from local CSVs + `database.db` |
| [recompute_audit_stats.py](recompute_audit_stats.py) | Script that regenerates the JSON |

```bash
.venv/bin/python research/recompute_audit_stats.py
```

Code SHA at audit: `7d23a01e04a690e3f475ae02a75d05c4980b3c7a`.

**Headline:** the production LightGBM is **not technically reliable** as a probability engine (this-match leakage + live feature zeros). The market beats the live model on Brier. Paper n=25 does not show an edge.
