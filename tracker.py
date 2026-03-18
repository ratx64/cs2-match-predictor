from __future__ import annotations

import json
import logging
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from config import CONFIDENCE_THRESHOLD, EVENT_TIER_KEYWORDS, SQLITE_DB

LOGGER = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_name(value: Any) -> str:
    return str(value or "").strip().lower()


def _classify_event_tier(event_name: str | None) -> int:
    """Return 1, 2, or 3 based on event name keywords. 3 = lower tier."""
    lowered = _normalize_name(event_name)
    for tier, keywords in sorted(EVENT_TIER_KEYWORDS.items()):
        if any(kw in lowered for kw in keywords):
            return tier
    return 3


def _probability_for_winner(
    team_a_probability: float | None,
    team_a: str | None,
    predicted_winner: str | None,
) -> float | None:
    if team_a_probability is None:
        return None
    if predicted_winner is None or predicted_winner == team_a:
        return float(team_a_probability)
    return 1.0 - float(team_a_probability)


class PredictionTracker:
    def __init__(self, db_path: str = SQLITE_DB) -> None:
        self.db_path = db_path
        self._ensure_schema()

    # ── Connection ─────────────────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        return connection

    # ── Schema ─────────────────────────────────────────────────────────────────

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            # Create table with the minimal original schema only, so existing
            # databases that are missing newer columns don't get broken here.
            # _migrate_schema adds missing columns BEFORE we create indexes
            # that reference them — that's the fix for the startup crash when
            # a pre-existing database.db lacks event_tier / series_prob etc.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id            TEXT    NOT NULL,
                    team_a              TEXT    NOT NULL,
                    team_b              TEXT    NOT NULL,
                    pred_prob           REAL    NOT NULL,
                    actual_winner       TEXT    NULL,
                    timestamp           TEXT    NOT NULL,
                    features_json       TEXT    NOT NULL DEFAULT '{}',
                    shap_values_json    TEXT    NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.commit()

            # Add any columns that didn't exist yet — must run before the
            # indexes below, which reference the newly-added columns.
            self._migrate_schema(conn)

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_match_id  ON predictions (match_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp  ON predictions (timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_event_tier ON predictions (event_tier)"
            )
            conn.commit()

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """Add columns introduced after initial schema without dropping existing data."""
        existing = {
            row[1] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
        }
        migrations = [
            ("event_name", "TEXT    NULL"),
            ("event_tier", "INTEGER NOT NULL DEFAULT 3"),
            ("series_prob", "REAL    NULL"),
            ("map_predictions_json", "TEXT    NOT NULL DEFAULT '[]'"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_def}")
        conn.commit()

    # ── Write ──────────────────────────────────────────────────────────────────

    def log_prediction(
        self,
        match_id: str | int,
        team_a: str,
        team_b: str,
        pred_prob: float,
        features: dict[str, Any],
        shap_values: dict[str, Any],
        timestamp: datetime | None = None,
        event_name: str | None = None,
        series_prob: float | None = None,
        map_predictions: list[dict[str, Any]] | None = None,
    ) -> int:
        recorded_at = (timestamp or _utcnow()).isoformat()
        tier = _classify_event_tier(event_name)
        with self._connect() as conn:
            conn.execute(
                """
                DELETE FROM predictions
                WHERE match_id = ?
                  AND actual_winner IS NULL
                """,
                (str(match_id),),
            )
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    match_id, team_a, team_b, pred_prob, series_prob,
                    actual_winner, timestamp, event_name, event_tier,
                    features_json, shap_values_json, map_predictions_json
                ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(match_id),
                    team_a,
                    team_b,
                    float(pred_prob),
                    float(series_prob) if series_prob is not None else None,
                    recorded_at,
                    event_name or "",
                    tier,
                    json.dumps(features, ensure_ascii=True, default=str),
                    json.dumps(shap_values, ensure_ascii=True, default=str),
                    json.dumps(map_predictions or [], ensure_ascii=True, default=str),
                ),
            )
            conn.commit()
            prediction_id = int(cursor.lastrowid)

        LOGGER.info(
            "Logged prediction match_id=%s  %s vs %s  prob=%.4f  tier=%s",
            match_id,
            team_a,
            team_b,
            pred_prob,
            tier,
        )
        return prediction_id

    def update_result(self, match_id: str | int, winner: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE predictions
                SET actual_winner = ?
                WHERE match_id = ?
                  AND actual_winner IS NULL
                """,
                (winner, str(match_id)),
            )
            conn.commit()
            updated_rows = int(cursor.rowcount)

        LOGGER.info(
            "Updated %s prediction rows for match_id=%s  winner=%s",
            updated_rows,
            match_id,
            winner,
        )
        return updated_rows

    # ── Core accuracy helper ───────────────────────────────────────────────────

    @staticmethod
    def _accuracy_from_rows(rows: list[sqlite3.Row]) -> dict[str, Any]:
        resolved = len(rows)
        if not resolved:
            return {
                "resolved_predictions": 0,
                "accuracy": 0.0,
                "avg_confidence": 0.0,
                "brier_score": 0.0,
                "high_confidence_accuracy": 0.0,
                "high_confidence_count": 0,
            }

        correct = 0
        confidence_sum = 0.0
        brier_sum = 0.0
        high_confidence_correct = 0
        high_confidence_count = 0

        for row in rows:
            pred_prob = float(row["pred_prob"])
            predicted_winner = row["team_a"] if pred_prob >= 0.5 else row["team_b"]
            is_correct = _normalize_name(predicted_winner) == _normalize_name(
                row["actual_winner"]
            )
            actual_label = (
                1.0
                if _normalize_name(row["actual_winner"])
                == _normalize_name(row["team_a"])
                else 0.0
            )

            if is_correct:
                correct += 1

            confidence = max(pred_prob, 1.0 - pred_prob)
            confidence_sum += confidence
            brier_sum += (pred_prob - actual_label) ** 2

            if confidence >= CONFIDENCE_THRESHOLD:
                high_confidence_count += 1
                if is_correct:
                    high_confidence_correct += 1

        return {
            "resolved_predictions": resolved,
            "accuracy": round(correct / resolved, 4),
            "avg_confidence": round(confidence_sum / resolved, 4),
            "brier_score": round(brier_sum / resolved, 4),
            "high_confidence_accuracy": (
                round(high_confidence_correct / high_confidence_count, 4)
                if high_confidence_count
                else 0.0
            ),
            "high_confidence_count": high_confidence_count,
        }

    # ── Rolling overall accuracy ───────────────────────────────────────────────

    def get_accuracy(self, rolling_days: int = 30) -> dict[str, Any]:
        cutoff = (_utcnow() - timedelta(days=rolling_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT match_id, team_a, team_b, pred_prob, actual_winner, timestamp
                FROM predictions
                WHERE actual_winner IS NOT NULL
                  AND timestamp >= ?
                ORDER BY timestamp DESC
                """,
                (cutoff,),
            ).fetchall()

        stats = self._accuracy_from_rows(rows)
        stats["rolling_days"] = rolling_days
        return stats

    # ── Breakdown: by event tier ───────────────────────────────────────────────

    def get_accuracy_by_event_tier(
        self, rolling_days: int = 90
    ) -> dict[int, dict[str, Any]]:
        cutoff = (_utcnow() - timedelta(days=rolling_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT match_id, team_a, team_b, pred_prob, actual_winner, timestamp, event_tier
                FROM predictions
                WHERE actual_winner IS NOT NULL
                  AND timestamp >= ?
                ORDER BY event_tier, timestamp DESC
                """,
                (cutoff,),
            ).fetchall()

        by_tier: dict[int, list[sqlite3.Row]] = {1: [], 2: [], 3: []}
        for row in rows:
            tier = int(row["event_tier"] or 3)
            by_tier.setdefault(tier, []).append(row)

        return {
            tier: {**self._accuracy_from_rows(tier_rows), "event_tier": tier}
            for tier, tier_rows in by_tier.items()
        }

    # ── Breakdown: by team ────────────────────────────────────────────────────

    def get_accuracy_by_team(
        self,
        rolling_days: int = 90,
        min_predictions: int = 3,
        top_n: int = 15,
    ) -> list[dict[str, Any]]:
        cutoff = (_utcnow() - timedelta(days=rolling_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT match_id, team_a, team_b, pred_prob, actual_winner, timestamp
                FROM predictions
                WHERE actual_winner IS NOT NULL
                  AND timestamp >= ?
                ORDER BY timestamp DESC
                """,
                (cutoff,),
            ).fetchall()

        # Accumulate per-team rows (a team appears in every match it plays)
        team_rows: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            for team_key in ("team_a", "team_b"):
                team = _normalize_name(row[team_key])
                if team:
                    team_rows.setdefault(team, []).append(row)

        results: list[dict[str, Any]] = []
        for team, t_rows in team_rows.items():
            if len(t_rows) < min_predictions:
                continue
            stats = self._accuracy_from_rows(t_rows)
            results.append({"team": team, **stats})

        results.sort(key=lambda x: (-x["resolved_predictions"], -x["accuracy"]))
        return results[:top_n]

    # ── Breakdown: by map ─────────────────────────────────────────────────────

    def get_accuracy_by_map(self, rolling_days: int = 90) -> list[dict[str, Any]]:
        """Accuracy for matches that included each map in their veto_maps / map_predictions."""
        cutoff = (_utcnow() - timedelta(days=rolling_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT match_id, team_a, team_b, pred_prob, actual_winner,
                       timestamp, map_predictions_json
                FROM predictions
                WHERE actual_winner IS NOT NULL
                  AND timestamp >= ?
                ORDER BY timestamp DESC
                """,
                (cutoff,),
            ).fetchall()

        # Bucket rows by the maps that appeared in the match prediction
        map_rows: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            try:
                map_preds: list[dict[str, Any]] = json.loads(
                    row["map_predictions_json"] or "[]"
                )
            except (json.JSONDecodeError, TypeError):
                map_preds = []
            seen_maps: set[str] = set()
            for mp in map_preds:
                map_name = _normalize_name(mp.get("map_name") or "")
                if map_name and map_name not in seen_maps:
                    map_rows.setdefault(map_name, []).append(row)
                    seen_maps.add(map_name)

        results: list[dict[str, Any]] = []
        for map_name, m_rows in map_rows.items():
            stats = self._accuracy_from_rows(m_rows)
            results.append({"map_name": map_name, **stats})

        results.sort(key=lambda x: -x["resolved_predictions"])
        return results

    # ── Dashboard ─────────────────────────────────────────────────────────────

    def print_dashboard(self) -> None:
        self._print_rolling_accuracy()
        self._print_brier_scores()
        self._print_event_tier_breakdown()
        self._print_team_breakdown()
        self._print_map_breakdown()
        self._print_latest_predictions()

    def _print_rolling_accuracy(self) -> None:
        print("\nCS2 Prediction Dashboard")
        print("=" * 78)
        print(
            "── Rolling Accuracy ─────────────────────────────────────────────────────────"
        )
        header = f"{'window':>5}  {'resolved':>8}  {'accuracy':>8}  {'avg_conf':>8}  {'brier':>7}  {'hi_conf_acc':>11}  {'hi_conf_n':>9}"
        print(header)
        print("-" * 78)
        for days in (30, 90, 365):
            m = self.get_accuracy(days)
            print(
                f"{m['rolling_days']:>4}d"
                f"  {m['resolved_predictions']:>8}"
                f"  {m['accuracy']:>8.2%}"
                f"  {m['avg_confidence']:>8.2%}"
                f"  {m['brier_score']:>7.4f}"
                f"  {m['high_confidence_accuracy']:>11.2%}"
                f"  {m['high_confidence_count']:>9}"
            )

    def _print_brier_scores(self) -> None:
        print(
            "\n── Brier Score Trend (lower is better; 0.25 = random) ───────────────────────"
        )
        for days in (30, 90, 365):
            m = self.get_accuracy(days)
            if m["resolved_predictions"] == 0:
                continue
            bar_val = max(0.0, 0.25 - m["brier_score"])  # positive = better than random
            bar = "█" * int(bar_val * 80)
            print(f"  {days:>3}d  {m['brier_score']:.4f}  {bar}")

    def _print_event_tier_breakdown(self) -> None:
        print(
            "\n── Accuracy by Event Tier (90-day) ──────────────────────────────────────────"
        )
        label = {1: "Tier 1 (Major/Premier)", 2: "Tier 2 (IEM/ESL/BLAST)", 3: "Tier 3+"}
        by_tier = self.get_accuracy_by_event_tier(rolling_days=90)
        for tier in (1, 2, 3):
            m = by_tier.get(tier, {})
            n = m.get("resolved_predictions", 0)
            if n == 0:
                print(f"  {label[tier]:<26}  no data")
                continue
            print(
                f"  {label[tier]:<26}"
                f"  n={n:>4}"
                f"  acc={m['accuracy']:.2%}"
                f"  brier={m['brier_score']:.4f}"
                f"  hi_conf={m['high_confidence_accuracy']:.2%}"
            )

    def _print_team_breakdown(self) -> None:
        print(
            "\n── Accuracy by Team (top 15, 90-day, min 3 predictions) ─────────────────────"
        )
        teams = self.get_accuracy_by_team(rolling_days=90, min_predictions=3, top_n=15)
        if not teams:
            print("  No data yet.")
            return
        for t in teams:
            print(
                f"  {t['team']:<22}"
                f"  n={t['resolved_predictions']:>3}"
                f"  acc={t['accuracy']:.2%}"
                f"  brier={t['brier_score']:.4f}"
            )

    def _print_map_breakdown(self) -> None:
        print(
            "\n── Accuracy by Map (90-day) ──────────────────────────────────────────────────"
        )
        maps = self.get_accuracy_by_map(rolling_days=90)
        if not maps:
            print("  No map prediction data yet.")
            return
        for m in maps:
            print(
                f"  {m['map_name']:<12}"
                f"  n={m['resolved_predictions']:>3}"
                f"  acc={m['accuracy']:.2%}"
                f"  brier={m['brier_score']:.4f}"
            )

    def _print_latest_predictions(self) -> None:
        print(
            "\n── Latest 10 Predictions ────────────────────────────────────────────────────"
        )
        rows = self._latest_predictions(limit=10)
        if not rows:
            print("  No predictions logged yet.")
            return
        for row in rows:
            pred_prob = float(row["pred_prob"])
            predicted_winner = row["team_a"] if pred_prob >= 0.5 else row["team_b"]
            match_display_prob = _probability_for_winner(
                pred_prob,
                row["team_a"],
                predicted_winner,
            )
            status = "pending"
            if row["actual_winner"]:
                status = (
                    "✓ correct"
                    if _normalize_name(predicted_winner)
                    == _normalize_name(row["actual_winner"])
                    else "✗ miss"
                )
            tier_label = f"T{row['event_tier']}" if row["event_tier"] else "T?"
            series_prob = row["series_prob"]
            prob_display = (
                "match="
                f"{match_display_prob:.2%} series="
                f"{_probability_for_winner(float(series_prob), row['team_a'], predicted_winner):.2%}"
                if series_prob is not None
                else f"{match_display_prob:.2%}"
            )
            print(
                f"  {row['timestamp'][:16]}  [{tier_label}]"
                f"  {row['team_a']} vs {row['team_b']}"
                f"  → {predicted_winner} ({prob_display})"
                f"  {status}"
            )
        print("=" * 78)

    def _latest_predictions(self, limit: int = 10) -> list[sqlite3.Row]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, match_id, team_a, team_b, pred_prob, series_prob,
                       actual_winner, timestamp, event_tier, map_predictions_json
                FROM predictions
                ORDER BY timestamp DESC, id DESC
                """,
            ).fetchall()
        latest_rows: list[sqlite3.Row] = []
        seen_match_ids: set[str] = set()
        for row in rows:
            match_id = str(row["match_id"])
            if match_id in seen_match_ids:
                continue
            latest_rows.append(row)
            seen_match_ids.add(match_id)
            if len(latest_rows) >= limit:
                break
        return latest_rows


# ── Module-level singleton and convenience wrappers ───────────────────────────

_TRACKER = PredictionTracker()


def log_prediction(
    match_id: str | int,
    team_a: str,
    team_b: str,
    pred_prob: float,
    features: dict[str, Any],
    shap_values: dict[str, Any],
    timestamp: datetime | None = None,
    event_name: str | None = None,
    series_prob: float | None = None,
    map_predictions: list[dict[str, Any]] | None = None,
) -> int:
    return _TRACKER.log_prediction(
        match_id=match_id,
        team_a=team_a,
        team_b=team_b,
        pred_prob=pred_prob,
        features=features,
        shap_values=shap_values,
        timestamp=timestamp,
        event_name=event_name,
        series_prob=series_prob,
        map_predictions=map_predictions,
    )


def update_result(match_id: str | int, winner: str) -> int:
    return _TRACKER.update_result(match_id=match_id, winner=winner)


def get_accuracy(rolling_days: int = 30) -> dict[str, Any]:
    return _TRACKER.get_accuracy(rolling_days=rolling_days)


def get_accuracy_by_event_tier(rolling_days: int = 90) -> dict[int, dict[str, Any]]:
    return _TRACKER.get_accuracy_by_event_tier(rolling_days=rolling_days)


def get_accuracy_by_team(
    rolling_days: int = 90,
    min_predictions: int = 3,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    return _TRACKER.get_accuracy_by_team(
        rolling_days=rolling_days,
        min_predictions=min_predictions,
        top_n=top_n,
    )


def get_accuracy_by_map(rolling_days: int = 90) -> list[dict[str, Any]]:
    return _TRACKER.get_accuracy_by_map(rolling_days=rolling_days)


def print_dashboard() -> None:
    _TRACKER.print_dashboard()
