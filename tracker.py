from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from typing import Any

from config import (
    CLOSE_ODDS_GRACE_MINUTES_AFTER,
    CLOSE_ODDS_MAX_HOURS_BEFORE,
    CLOSE_ODDS_MAX_LOOKUPS,
    CONFIDENCE_THRESHOLD,
    EVENT_TIER_KEYWORDS,
    LATE_ODDS_MAX_LOOKUPS,
    LATE_ODDS_RETRY_MINUTES,
    PAPER_ALLOW_TIER1,
    PAPER_MAX_DECIMAL_ODDS,
    PAPER_MAX_EVENT_TIER,
    PAPER_MIN_CONFIDENCE,
    PAPER_MIN_DECIMAL_ODDS,
    PAPER_MIN_EDGE,
    PAPER_T1_MIN_CONFIDENCE,
    PAPER_UNIT_STAKE,
    SQLITE_DB,
)

LOGGER = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_name(value: Any) -> str:
    return str(value or "").strip().lower()


def _normalize_scoreline(value: Any) -> str:
    text = str(value or "").strip()
    match = re.search(r"(\d+)\s*[-:]\s*(\d+)", text) if text else None
    if not match:
        return ""
    return f"{int(match.group(1))}-{int(match.group(2))}"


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


def evaluate_paper_bet(
    *,
    confidence: float,
    event_tier: int,
    edge: float | None,
    winner_decimal_odds: float | None,
    min_confidence: float | None = None,
    min_edge: float | None = None,
    max_event_tier: int | None = None,
    allow_tier1: bool | None = None,
    max_decimal_odds: float | None = None,
    min_decimal_odds: float | None = None,
    t1_min_confidence: float | None = None,
) -> tuple[bool, str]:
    """
    Paper-trade gate: conf + tier + market edge + odds band.

    Returns (should_paper_bet, reason).
    """
    conf_floor = PAPER_MIN_CONFIDENCE if min_confidence is None else float(min_confidence)
    edge_floor = PAPER_MIN_EDGE if min_edge is None else float(min_edge)
    tier_cap = PAPER_MAX_EVENT_TIER if max_event_tier is None else int(max_event_tier)
    tier1_ok = PAPER_ALLOW_TIER1 if allow_tier1 is None else bool(allow_tier1)
    t1_conf_floor = (
        PAPER_T1_MIN_CONFIDENCE if t1_min_confidence is None else float(t1_min_confidence)
    )
    odds_cap = PAPER_MAX_DECIMAL_ODDS if max_decimal_odds is None else float(max_decimal_odds)
    odds_floor = PAPER_MIN_DECIMAL_ODDS if min_decimal_odds is None else float(min_decimal_odds)
    tier = int(event_tier or 99)

    if confidence < conf_floor:
        return False, f"conf {confidence:.3f} < {conf_floor:.3f}"
    if tier > tier_cap:
        return False, f"tier {tier} > max {tier_cap}"
    if tier == 1 and not tier1_ok:
        return False, "tier1 disabled for paper"
    if tier == 1 and confidence < t1_conf_floor:
        return False, f"t1 conf {confidence:.3f} < {t1_conf_floor:.3f}"
    if winner_decimal_odds is None or float(winner_decimal_odds) <= 1.0:
        return False, "missing/invalid odds"
    odds = float(winner_decimal_odds)
    if odds < odds_floor:
        return False, f"odds {odds:.3f} < min {odds_floor:.3f}"
    if odds > odds_cap:
        return False, f"odds {odds:.3f} > max {odds_cap:.3f} (no long-shot paper)"
    if edge is None:
        return False, "missing edge (no market)"
    if float(edge) < edge_floor:
        return False, f"edge {float(edge):.3f} < {edge_floor:.3f}"
    return True, "ok"


def _parse_iso_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def predicted_side_decimal_odds(
    pred_prob: float | None,
    team_a_decimal_odds: float | None,
    team_b_decimal_odds: float | None,
) -> float | None:
    """Odds on the model pick: team_a if pred_prob >= 0.5, else team_b."""
    if pred_prob is None:
        return None
    side = team_a_decimal_odds if float(pred_prob) >= 0.5 else team_b_decimal_odds
    try:
        odds = float(side) if side is not None else None
    except (TypeError, ValueError):
        return None
    if odds is None or odds <= 1.0:
        return None
    return odds


def closing_line_value(taken_odds: float | None, closing_odds: float | None) -> float | None:
    """(taken / close) - 1 on the same side. Paper P&L still uses taken odds."""
    try:
        taken = float(taken_odds) if taken_odds is not None else None
        close = float(closing_odds) if closing_odds is not None else None
    except (TypeError, ValueError):
        return None
    if taken is None or close is None or taken <= 1.0 or close <= 1.0:
        return None
    return (taken / close) - 1.0


def _devig_implied(
    odds_a: float | None, odds_b: float | None
) -> tuple[float | None, float | None]:
    try:
        a = float(odds_a) if odds_a is not None else None
        b = float(odds_b) if odds_b is not None else None
    except (TypeError, ValueError):
        return None, None
    if a is None or b is None or a <= 1.0 or b <= 1.0:
        return None, None
    inv_a = 1.0 / a
    inv_b = 1.0 / b
    total = inv_a + inv_b
    if total <= 1e-9:
        return None, None
    return inv_a / total, inv_b / total


def paper_market_from_snapshot(
    pred_prob: float,
    team_a_decimal_odds: float | None,
    team_b_decimal_odds: float | None,
    team_a_implied_prob: float | None = None,
    team_b_implied_prob: float | None = None,
) -> tuple[float | None, float | None, float | None]:
    """Winner-side odds, de-vig implied, and model−market edge for the match pick."""
    winner_odds = predicted_side_decimal_odds(
        pred_prob, team_a_decimal_odds, team_b_decimal_odds
    )
    implied_a = team_a_implied_prob
    implied_b = team_b_implied_prob
    if implied_a is None or implied_b is None:
        implied_a, implied_b = _devig_implied(
            team_a_decimal_odds, team_b_decimal_odds
        )
    if float(pred_prob) >= 0.5:
        market_imp = implied_a
        winner_prob = float(pred_prob)
    else:
        market_imp = implied_b
        winner_prob = 1.0 - float(pred_prob)
    try:
        implied = float(market_imp) if market_imp is not None else None
    except (TypeError, ValueError):
        implied = None
    edge = (
        round(winner_prob - implied, 4)
        if implied is not None
        else None
    )
    return winner_odds, implied, edge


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
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_match_day ON predictions (match_id, prediction_day_local, id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_runs (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_key           TEXT    NOT NULL,
                    target_date_local TEXT    NOT NULL,
                    started_at        TEXT    NOT NULL,
                    completed_at      TEXT    NULL,
                    status            TEXT    NOT NULL DEFAULT 'started',
                    result_count      INTEGER NULL,
                    error_message     TEXT    NULL,
                    UNIQUE(run_key, target_date_local)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_prediction_runs_status
                ON prediction_runs (run_key, status, target_date_local)
                """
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
            ("prediction_day_local", "TEXT    NULL"),
            ("prediction_run_type", "TEXT    NOT NULL DEFAULT 'manual'"),
            ("match_date_local", "TEXT    NULL"),
            ("predicted_scoreline", "TEXT    NULL"),
            ("predicted_scoreline_probability", "REAL    NULL"),
            ("scoreline_distribution_json", "TEXT    NOT NULL DEFAULT '{}'"),
            ("actual_scoreline", "TEXT    NULL"),
            # Market + paper-trade columns (for live ROI / CLV tracking)
            ("team_a_decimal_odds", "REAL    NULL"),
            ("team_b_decimal_odds", "REAL    NULL"),
            ("winner_decimal_odds", "REAL    NULL"),
            ("market_implied_winner", "REAL    NULL"),
            ("edge", "REAL    NULL"),
            ("should_bet", "INTEGER NOT NULL DEFAULT 0"),
            ("paper_stake_units", "REAL    NULL"),
            ("paper_pnl_units", "REAL    NULL"),
            ("paper_settled_at", "TEXT    NULL"),
            ("closing_decimal_odds", "REAL    NULL"),
            ("clv", "REAL    NULL"),
            ("match_start_ts_utc", "TEXT    NULL"),
            ("closing_captured_at", "TEXT    NULL"),
            ("closing_team_a_decimal_odds", "REAL    NULL"),
            ("closing_team_b_decimal_odds", "REAL    NULL"),
            ("opening_odds_checked_at", "TEXT    NULL"),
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
        prediction_day_local: str | None = None,
        prediction_run_type: str = "manual",
        match_date_local: str | None = None,
        predicted_scoreline: str | None = None,
        predicted_scoreline_probability: float | None = None,
        scoreline_distribution: dict[str, float] | None = None,
        team_a_decimal_odds: float | None = None,
        team_b_decimal_odds: float | None = None,
        winner_decimal_odds: float | None = None,
        market_implied_winner: float | None = None,
        edge: float | None = None,
        should_bet: bool | None = None,
        paper_stake_units: float | None = None,
        match_start_ts_utc: str | None = None,
    ) -> int:
        recorded_at = (timestamp or _utcnow()).isoformat()
        tier = _classify_event_tier(event_name)
        prediction_day = prediction_day_local or recorded_at[:10]
        run_type = (prediction_run_type or "manual").strip().lower() or "manual"

        conf = max(float(pred_prob), 1.0 - float(pred_prob))
        if should_bet is not None:
            bet_flag = bool(should_bet)
        else:
            bet_flag, _reason = evaluate_paper_bet(
                confidence=conf,
                event_tier=tier,
                edge=edge,
                winner_decimal_odds=winner_decimal_odds,
            )
        stake = (
            float(paper_stake_units)
            if paper_stake_units is not None
            else (float(PAPER_UNIT_STAKE) if bet_flag else None)
        )

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    match_id, team_a, team_b, pred_prob, series_prob,
                    actual_winner, timestamp, event_name, event_tier,
                    features_json, shap_values_json, map_predictions_json,
                    prediction_day_local, prediction_run_type, match_date_local,
                    predicted_scoreline, predicted_scoreline_probability,
                    scoreline_distribution_json,
                    team_a_decimal_odds, team_b_decimal_odds, winner_decimal_odds,
                    market_implied_winner, edge, should_bet, paper_stake_units,
                    match_start_ts_utc
                ) VALUES (
                    ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?
                )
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
                    prediction_day,
                    run_type,
                    match_date_local,
                    predicted_scoreline,
                    (
                        float(predicted_scoreline_probability)
                        if predicted_scoreline_probability is not None
                        else None
                    ),
                    json.dumps(
                        scoreline_distribution or {}, ensure_ascii=True, default=str
                    ),
                    float(team_a_decimal_odds) if team_a_decimal_odds is not None else None,
                    float(team_b_decimal_odds) if team_b_decimal_odds is not None else None,
                    float(winner_decimal_odds) if winner_decimal_odds is not None else None,
                    (
                        float(market_implied_winner)
                        if market_implied_winner is not None
                        else None
                    ),
                    float(edge) if edge is not None else None,
                    1 if bet_flag else 0,
                    stake,
                    str(match_start_ts_utc).strip() if match_start_ts_utc else None,
                ),
            )
            conn.commit()
            prediction_id = int(cursor.lastrowid)

        LOGGER.info(
            "Logged prediction match_id=%s  %s vs %s  prob=%.4f  tier=%s  day=%s  run=%s  bet=%s odds=%s",
            match_id,
            team_a,
            team_b,
            pred_prob,
            tier,
            prediction_day,
            run_type,
            bet_flag,
            winner_decimal_odds,
        )
        return prediction_id

    def existing_match_ids(self, match_ids: list[str] | tuple[str, ...]) -> set[str]:
        ids = [str(mid).strip() for mid in match_ids if str(mid).strip()]
        if not ids:
            return set()
        found: set[str] = set()
        chunk_size = 400
        with self._connect() as conn:
            for start in range(0, len(ids), chunk_size):
                chunk = ids[start : start + chunk_size]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT DISTINCT match_id FROM predictions WHERE match_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                found.update(str(row[0]) for row in rows)
        return found

    def _settle_paper_rows(self, conn: sqlite3.Connection, match_id: str) -> int:
        """Unit paper P&L for bettable rows once actual_winner is known."""
        rows = conn.execute(
            """
            SELECT id, team_a, team_b, pred_prob, winner_decimal_odds,
                   should_bet, paper_stake_units, paper_pnl_units, actual_winner
            FROM predictions
            WHERE match_id = ?
              AND actual_winner IS NOT NULL
              AND should_bet = 1
              AND paper_pnl_units IS NULL
              AND winner_decimal_odds IS NOT NULL
              AND winner_decimal_odds > 1.0
            """,
            (str(match_id),),
        ).fetchall()
        settled = 0
        now = _utcnow().isoformat()
        for row in rows:
            pred_prob = float(row["pred_prob"])
            predicted = row["team_a"] if pred_prob >= 0.5 else row["team_b"]
            won = _normalize_name(predicted) == _normalize_name(row["actual_winner"])
            stake = float(row["paper_stake_units"] or 1.0)
            odds = float(row["winner_decimal_odds"])
            pnl = stake * (odds - 1.0) if won else -stake
            conn.execute(
                """
                UPDATE predictions
                SET paper_pnl_units = ?, paper_settled_at = ?
                WHERE id = ?
                """,
                (round(pnl, 4), now, int(row["id"])),
            )
            settled += 1
        return settled

    def update_result(
        self, match_id: str | int, winner: str, actual_scoreline: str | None = None
    ) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE predictions
                SET actual_winner = ?,
                    actual_scoreline = COALESCE(?, actual_scoreline)
                WHERE match_id = ?
                  AND actual_winner IS NULL
                """,
                (winner, actual_scoreline, str(match_id)),
            )
            updated_rows = int(cursor.rowcount)
            paper_n = self._settle_paper_rows(conn, str(match_id))
            conn.commit()

        LOGGER.info(
            "Updated %s prediction rows for match_id=%s  winner=%s  scoreline=%s  paper_settled=%s",
            updated_rows,
            match_id,
            winner,
            actual_scoreline or "n/a",
            paper_n,
        )
        return updated_rows

    def record_closing_odds(
        self,
        prediction_id: int,
        *,
        team_a_decimal_odds: float | None,
        team_b_decimal_odds: float | None,
        captured_at: datetime | None = None,
        match_start_ts_utc: str | None = None,
    ) -> bool:
        """Store closer-to-start odds. Does not change should_bet or paper P&L."""
        captured = (captured_at or _utcnow()).astimezone(timezone.utc)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT pred_prob, winner_decimal_odds, should_bet, paper_pnl_units
                FROM predictions
                WHERE id = ?
                """,
                (int(prediction_id),),
            ).fetchone()
            if row is None:
                return False
            close_side = predicted_side_decimal_odds(
                row["pred_prob"],
                team_a_decimal_odds,
                team_b_decimal_odds,
            )
            clv = closing_line_value(row["winner_decimal_odds"], close_side)
            conn.execute(
                """
                UPDATE predictions
                SET closing_decimal_odds = ?,
                    clv = ?,
                    closing_captured_at = ?,
                    closing_team_a_decimal_odds = ?,
                    closing_team_b_decimal_odds = ?,
                    match_start_ts_utc = COALESCE(?, match_start_ts_utc)
                WHERE id = ?
                """,
                (
                    close_side,
                    clv,
                    captured.isoformat(),
                    float(team_a_decimal_odds)
                    if team_a_decimal_odds is not None
                    else None,
                    float(team_b_decimal_odds)
                    if team_b_decimal_odds is not None
                    else None,
                    str(match_start_ts_utc).strip() if match_start_ts_utc else None,
                    int(prediction_id),
                ),
            )
            conn.commit()
        return close_side is not None

    def record_match_start(
        self, prediction_id: int, match_start_ts_utc: str | None
    ) -> None:
        start = str(match_start_ts_utc).strip() if match_start_ts_utc else None
        if not start:
            return
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE predictions
                SET match_start_ts_utc = COALESCE(?, match_start_ts_utc)
                WHERE id = ?
                """,
                (start, int(prediction_id)),
            )
            conn.commit()

    def list_close_odds_candidates(
        self,
        *,
        now: datetime | None = None,
        max_hours_before: float | None = None,
        grace_minutes_after: float | None = None,
        limit: int | None = None,
    ) -> list[sqlite3.Row]:
        """Unresolved rows with a taken price, in the closer-odds window."""
        now_utc = (now or _utcnow()).astimezone(timezone.utc)
        hours_before = float(
            CLOSE_ODDS_MAX_HOURS_BEFORE
            if max_hours_before is None
            else max_hours_before
        )
        grace = timedelta(
            minutes=float(
                CLOSE_ODDS_GRACE_MINUTES_AFTER
                if grace_minutes_after is None
                else grace_minutes_after
            )
        )
        window_before = timedelta(hours=max(hours_before, 0.0))
        cap = int(CLOSE_ODDS_MAX_LOOKUPS if limit is None else limit)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, match_id, team_a, team_b, pred_prob, winner_decimal_odds,
                       should_bet, match_start_ts_utc, match_date_local,
                       closing_decimal_odds, closing_captured_at
                FROM predictions
                WHERE actual_winner IS NULL
                  AND winner_decimal_odds IS NOT NULL
                  AND winner_decimal_odds > 1.0
                ORDER BY should_bet DESC, id DESC
                LIMIT 200
                """
            ).fetchall()
        selected: list[sqlite3.Row] = []
        today = now_utc.date()
        for row in rows:
            start = _parse_iso_datetime(row["match_start_ts_utc"])
            if start is not None:
                if now_utc < (start - window_before) or now_utc > (start + grace):
                    continue
                prev_at = _parse_iso_datetime(row["closing_captured_at"])
                if prev_at is not None:
                    prev_lead = abs((start - prev_at).total_seconds())
                    new_lead = abs((start - now_utc).total_seconds())
                    if new_lead >= prev_lead:
                        continue
            else:
                # One lookup to learn start for recent unresolved rows. Old
                # leftovers without a start must not keep burning API credits.
                if row["closing_captured_at"]:
                    continue
                match_date = str(row["match_date_local"] or "").strip()
                try:
                    local_day = date.fromisoformat(match_date) if match_date else None
                except ValueError:
                    local_day = None
                if local_day is None or abs((local_day - today).days) > 1:
                    continue
            selected.append(row)
            if len(selected) >= cap:
                break
        return selected

    def snapshot_pending_closing_odds(
        self,
        lookup_fn,
        *,
        now: datetime | None = None,
        max_hours_before: float | None = None,
        grace_minutes_after: float | None = None,
        limit: int | None = None,
    ) -> dict[str, int]:
        """Fetch closer odds for pending rows. lookup_fn(team_a, team_b, start_time)."""
        now_utc = (now or _utcnow()).astimezone(timezone.utc)
        hours_before = float(
            CLOSE_ODDS_MAX_HOURS_BEFORE
            if max_hours_before is None
            else max_hours_before
        )
        grace = timedelta(
            minutes=float(
                CLOSE_ODDS_GRACE_MINUTES_AFTER
                if grace_minutes_after is None
                else grace_minutes_after
            )
        )
        window_before = timedelta(hours=max(hours_before, 0.0))
        candidates = self.list_close_odds_candidates(
            now=now_utc,
            max_hours_before=max_hours_before,
            grace_minutes_after=grace_minutes_after,
            limit=limit,
        )
        attempted = 0
        updated = 0
        for row in candidates:
            attempted += 1
            start = _parse_iso_datetime(row["match_start_ts_utc"])
            try:
                snapshot = lookup_fn(
                    row["team_a"],
                    row["team_b"],
                    start_time=start,
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning(
                    "Close-odds lookup failed id=%s %s vs %s: %s",
                    row["id"],
                    row["team_a"],
                    row["team_b"],
                    exc,
                )
                continue
            if not snapshot:
                continue
            event_start = snapshot.get("event_starts_at")
            start_iso = None
            if isinstance(event_start, datetime):
                start_iso = event_start.astimezone(timezone.utc).isoformat()
            elif event_start:
                parsed = _parse_iso_datetime(event_start)
                start_iso = parsed.isoformat() if parsed else None
            if start_iso:
                self.record_match_start(int(row["id"]), start_iso)
                start = _parse_iso_datetime(start_iso) or start
            if start is None:
                continue
            if now_utc < (start - window_before) or now_utc > (start + grace):
                continue
            odds_a = snapshot.get("team_a_decimal_odds")
            odds_b = snapshot.get("team_b_decimal_odds")
            if predicted_side_decimal_odds(row["pred_prob"], odds_a, odds_b) is None:
                continue
            wrote = self.record_closing_odds(
                int(row["id"]),
                team_a_decimal_odds=odds_a,
                team_b_decimal_odds=odds_b,
                captured_at=now_utc,
                match_start_ts_utc=start_iso,
            )
            if wrote:
                updated += 1
        LOGGER.info(
            "Close-odds snapshot attempted=%s updated=%s",
            attempted,
            updated,
        )
        return {"attempted": attempted, "updated": updated}

    def mark_opening_odds_checked(
        self,
        prediction_id: int,
        *,
        checked_at: datetime | None = None,
    ) -> None:
        stamped = (checked_at or _utcnow()).astimezone(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE predictions
                SET opening_odds_checked_at = ?
                WHERE id = ?
                """,
                (stamped, int(prediction_id)),
            )
            conn.commit()

    def attach_opening_odds(
        self,
        prediction_id: int,
        *,
        team_a_decimal_odds: float | None,
        team_b_decimal_odds: float | None,
        team_a_implied_prob: float | None = None,
        team_b_implied_prob: float | None = None,
        match_start_ts_utc: str | None = None,
        checked_at: datetime | None = None,
    ) -> dict[str, Any]:
        """First market on an unpriced row is the paper take. Does not overwrite priced rows."""
        checked = (checked_at or _utcnow()).astimezone(timezone.utc)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT pred_prob, series_prob, event_tier, winner_decimal_odds,
                       should_bet, paper_pnl_units, paper_stake_units
                FROM predictions
                WHERE id = ?
                """,
                (int(prediction_id),),
            ).fetchone()
            if row is None:
                return {"attached": False, "paper": False}
            existing_odds = row["winner_decimal_odds"]
            already_priced = existing_odds is not None and float(existing_odds) > 1.0
            if already_priced:
                conn.execute(
                    """
                    UPDATE predictions
                    SET opening_odds_checked_at = ?,
                        match_start_ts_utc = COALESCE(?, match_start_ts_utc)
                    WHERE id = ?
                    """,
                    (
                        checked.isoformat(),
                        str(match_start_ts_utc).strip() if match_start_ts_utc else None,
                        int(prediction_id),
                    ),
                )
                conn.commit()
                return {"attached": False, "paper": bool(row["should_bet"])}

            winner_odds, market_imp, edge = paper_market_from_snapshot(
                float(row["pred_prob"]),
                team_a_decimal_odds,
                team_b_decimal_odds,
                team_a_implied_prob,
                team_b_implied_prob,
            )
            if winner_odds is None:
                conn.execute(
                    """
                    UPDATE predictions
                    SET opening_odds_checked_at = ?,
                        match_start_ts_utc = COALESCE(?, match_start_ts_utc)
                    WHERE id = ?
                    """,
                    (
                        checked.isoformat(),
                        str(match_start_ts_utc).strip() if match_start_ts_utc else None,
                        int(prediction_id),
                    ),
                )
                conn.commit()
                return {"attached": False, "paper": False}

            series_prob = row["series_prob"]
            raw_conf = (
                float(series_prob) if series_prob is not None else float(row["pred_prob"])
            )
            confidence = raw_conf if raw_conf >= 0.5 else 1.0 - raw_conf
            paper_ok, _reason = evaluate_paper_bet(
                confidence=confidence,
                event_tier=int(row["event_tier"] or 99),
                edge=edge,
                winner_decimal_odds=winner_odds,
            )
            # First price is the take. Never flip a later should_bet if already settled.
            if row["paper_pnl_units"] is not None:
                paper_ok = bool(row["should_bet"])
            stake = (
                float(row["paper_stake_units"])
                if row["paper_stake_units"] is not None
                else (float(PAPER_UNIT_STAKE) if paper_ok else None)
            )
            conn.execute(
                """
                UPDATE predictions
                SET team_a_decimal_odds = ?,
                    team_b_decimal_odds = ?,
                    winner_decimal_odds = ?,
                    market_implied_winner = ?,
                    edge = ?,
                    should_bet = ?,
                    paper_stake_units = ?,
                    opening_odds_checked_at = ?,
                    match_start_ts_utc = COALESCE(?, match_start_ts_utc)
                WHERE id = ?
                """,
                (
                    float(team_a_decimal_odds)
                    if team_a_decimal_odds is not None
                    else None,
                    float(team_b_decimal_odds)
                    if team_b_decimal_odds is not None
                    else None,
                    float(winner_odds),
                    float(market_imp) if market_imp is not None else None,
                    float(edge) if edge is not None else None,
                    1 if paper_ok else 0,
                    stake,
                    checked.isoformat(),
                    str(match_start_ts_utc).strip() if match_start_ts_utc else None,
                    int(prediction_id),
                ),
            )
            conn.commit()
        LOGGER.info(
            "Attached opening odds id=%s odds=%s edge=%s paper=%s",
            prediction_id,
            winner_odds,
            edge,
            paper_ok,
        )
        return {"attached": True, "paper": bool(paper_ok)}

    def list_unpriced_odds_candidates(
        self,
        *,
        now: datetime | None = None,
        retry_minutes: float | None = None,
        limit: int | None = None,
    ) -> list[sqlite3.Row]:
        """Unresolved rows still missing a call-time price."""
        now_utc = (now or _utcnow()).astimezone(timezone.utc)
        retry = timedelta(
            minutes=max(
                float(
                    LATE_ODDS_RETRY_MINUTES
                    if retry_minutes is None
                    else retry_minutes
                ),
                5.0,
            )
        )
        cap = int(LATE_ODDS_MAX_LOOKUPS if limit is None else limit)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, match_id, team_a, team_b, pred_prob, event_tier,
                       winner_decimal_odds, should_bet, match_start_ts_utc,
                       match_date_local, opening_odds_checked_at
                FROM predictions
                WHERE actual_winner IS NULL
                  AND (winner_decimal_odds IS NULL OR winner_decimal_odds <= 1.0)
                ORDER BY CASE WHEN event_tier = 2 THEN 0 ELSE 1 END,
                         CASE WHEN opening_odds_checked_at IS NULL THEN 0 ELSE 1 END,
                         id DESC
                LIMIT 200
                """
            ).fetchall()
        selected: list[sqlite3.Row] = []
        today = now_utc.date()
        for row in rows:
            start = _parse_iso_datetime(row["match_start_ts_utc"])
            if start is not None and now_utc > start:
                continue
            if start is None:
                match_date = str(row["match_date_local"] or "").strip()
                try:
                    local_day = date.fromisoformat(match_date) if match_date else None
                except ValueError:
                    local_day = None
                if local_day is None or abs((local_day - today).days) > 1:
                    continue
            checked_at = _parse_iso_datetime(row["opening_odds_checked_at"])
            if checked_at is not None and now_utc < (checked_at + retry):
                continue
            selected.append(row)
            if len(selected) >= cap:
                break
        return selected

    def snapshot_unpriced_opening_odds(
        self,
        lookup_fn,
        *,
        now: datetime | None = None,
        retry_minutes: float | None = None,
        limit: int | None = None,
    ) -> dict[str, int]:
        """Fetch first available odds for unpriced rows and evaluate paper gates."""
        now_utc = (now or _utcnow()).astimezone(timezone.utc)
        candidates = self.list_unpriced_odds_candidates(
            now=now_utc,
            retry_minutes=retry_minutes,
            limit=limit,
        )
        attempted = 0
        attached = 0
        paper = 0
        for row in candidates:
            attempted += 1
            start = _parse_iso_datetime(row["match_start_ts_utc"])
            try:
                snapshot = lookup_fn(
                    row["team_a"],
                    row["team_b"],
                    start_time=start,
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning(
                    "Opening-odds lookup failed id=%s %s vs %s: %s",
                    row["id"],
                    row["team_a"],
                    row["team_b"],
                    exc,
                )
                self.mark_opening_odds_checked(int(row["id"]), checked_at=now_utc)
                continue
            start_iso = str(row["match_start_ts_utc"]).strip() if row["match_start_ts_utc"] else None
            if snapshot:
                event_start = snapshot.get("event_starts_at")
                if isinstance(event_start, datetime):
                    start_iso = event_start.astimezone(timezone.utc).isoformat()
                elif event_start:
                    parsed = _parse_iso_datetime(event_start)
                    start_iso = parsed.isoformat() if parsed else start_iso
            start = _parse_iso_datetime(start_iso) or start
            if start is not None and now_utc > start:
                self.mark_opening_odds_checked(int(row["id"]), checked_at=now_utc)
                if start_iso:
                    self.record_match_start(int(row["id"]), start_iso)
                continue
            if not snapshot:
                self.mark_opening_odds_checked(int(row["id"]), checked_at=now_utc)
                if start_iso:
                    self.record_match_start(int(row["id"]), start_iso)
                continue
            odds_a = snapshot.get("team_a_decimal_odds")
            odds_b = snapshot.get("team_b_decimal_odds")
            result = self.attach_opening_odds(
                int(row["id"]),
                team_a_decimal_odds=odds_a,
                team_b_decimal_odds=odds_b,
                team_a_implied_prob=snapshot.get("team_a_implied_prob"),
                team_b_implied_prob=snapshot.get("team_b_implied_prob"),
                match_start_ts_utc=start_iso,
                checked_at=now_utc,
            )
            if result.get("attached"):
                attached += 1
            if result.get("paper"):
                paper += 1
        LOGGER.info(
            "Opening-odds snapshot attempted=%s attached=%s paper=%s",
            attempted,
            attached,
            paper,
        )
        return {"attempted": attempted, "attached": attached, "paper": paper}

    def get_clv_summary(
        self,
        *,
        should_bet_only: bool = True,
        rolling_days: int | None = None,
    ) -> dict[str, Any]:
        clauses = ["clv IS NOT NULL"]
        params: list[Any] = []
        if should_bet_only:
            clauses.append("should_bet = 1")
        if rolling_days is not None and rolling_days > 0:
            cutoff = (_utcnow() - timedelta(days=int(rolling_days))).isoformat()
            clauses.append("timestamp >= ?")
            params.append(cutoff)
        sql = f"SELECT clv FROM predictions WHERE {' AND '.join(clauses)}"
        with self._connect() as conn:
            values = [float(r[0]) for r in conn.execute(sql, params).fetchall()]
        if not values:
            return {"n": 0, "mean_clv": None}
        return {
            "n": len(values),
            "mean_clv": round(sum(values) / len(values), 4),
        }

    def backfill_paper_settlements(self) -> int:
        """Settle paper P&L for any resolved bettable rows missing paper_pnl_units."""
        with self._connect() as conn:
            match_ids = [
                str(r[0])
                for r in conn.execute(
                    """
                    SELECT DISTINCT match_id FROM predictions
                    WHERE actual_winner IS NOT NULL
                      AND should_bet = 1
                      AND paper_pnl_units IS NULL
                      AND winner_decimal_odds IS NOT NULL
                    """
                ).fetchall()
            ]
            total = 0
            for mid in match_ids:
                total += self._settle_paper_rows(conn, mid)
            conn.commit()
        return total

    def get_paper_pnl_summary(
        self,
        rolling_days: int | None = None,
        *,
        event_tier: int | None = None,
    ) -> dict[str, Any]:
        """Flat unit paper-trade summary for bettable resolved picks."""
        clauses = [
            "should_bet = 1",
            "actual_winner IS NOT NULL",
            "paper_pnl_units IS NOT NULL",
        ]
        params: list[Any] = []
        if rolling_days is not None and rolling_days > 0:
            cutoff = (_utcnow() - timedelta(days=int(rolling_days))).isoformat()
            clauses.append("timestamp >= ?")
            params.append(cutoff)
        if event_tier is not None:
            clauses.append("event_tier = ?")
            params.append(int(event_tier))
        sql = f"""
            SELECT paper_pnl_units, paper_stake_units, pred_prob, team_a, team_b,
                   actual_winner, winner_decimal_odds, edge, event_tier
            FROM predictions
            WHERE {' AND '.join(clauses)}
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        if not rows:
            return {
                "n": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "units_staked": 0.0,
                "units_pnl": 0.0,
                "roi": 0.0,
                "avg_odds": None,
                "avg_edge": None,
                "brier": None,
            }
        wins = 0
        brier_sum = 0.0
        stakes = 0.0
        pnl = 0.0
        odds_vals: list[float] = []
        edges: list[float] = []
        for row in rows:
            pred_prob = float(row["pred_prob"])
            predicted = row["team_a"] if pred_prob >= 0.5 else row["team_b"]
            won = _normalize_name(predicted) == _normalize_name(row["actual_winner"])
            if won:
                wins += 1
            conf = max(pred_prob, 1.0 - pred_prob)
            brier_sum += (conf - (1.0 if won else 0.0)) ** 2
            stakes += float(row["paper_stake_units"] or 1.0)
            pnl += float(row["paper_pnl_units"] or 0.0)
            if row["winner_decimal_odds"] is not None:
                odds_vals.append(float(row["winner_decimal_odds"]))
            if row["edge"] is not None:
                edges.append(float(row["edge"]))
        n = len(rows)
        return {
            "n": n,
            "wins": wins,
            "losses": n - wins,
            "win_rate": round(wins / n, 4),
            "units_staked": round(stakes, 2),
            "units_pnl": round(pnl, 2),
            "roi": round(pnl / stakes, 4) if stakes > 0 else 0.0,
            "avg_odds": round(sum(odds_vals) / len(odds_vals), 3) if odds_vals else None,
            "avg_edge": round(sum(edges) / len(edges), 4) if edges else None,
            "brier": round(brier_sum / n, 4),
        }

    def get_paper_pnl_by_event_tier(
        self, rolling_days: int | None = None
    ) -> dict[int, dict[str, Any]]:
        """Paper P&L broken out by event_tier."""
        out: dict[int, dict[str, Any]] = {}
        for tier in (1, 2, 3, 4):
            summary = self.get_paper_pnl_summary(rolling_days, event_tier=tier)
            if int(summary.get("n") or 0) > 0:
                out[tier] = summary
        return out

    def get_focus_slice_accuracy(
        self,
        *,
        event_tier: int = 2,
        min_confidence: float = 0.55,
        rolling_days: int = 30,
    ) -> dict[str, Any]:
        """Accuracy on the eval focus slice (default: T2 + conf floor)."""
        clauses = ["actual_winner IS NOT NULL", "event_tier = ?"]
        params: list[Any] = [int(event_tier)]
        if rolling_days and rolling_days > 0:
            cutoff = (_utcnow() - timedelta(days=int(rolling_days))).isoformat()
            clauses.append("timestamp >= ?")
            params.append(cutoff)
        sql = f"""
            SELECT pred_prob, team_a, team_b, actual_winner
            FROM predictions
            WHERE {' AND '.join(clauses)}
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        selected = []
        for row in rows:
            pred_prob = float(row["pred_prob"])
            conf = pred_prob if pred_prob >= 0.5 else 1.0 - pred_prob
            if conf < float(min_confidence):
                continue
            pick = row["team_a"] if pred_prob >= 0.5 else row["team_b"]
            selected.append(
                1 if _normalize_name(pick) == _normalize_name(row["actual_winner"]) else 0
            )
        n = len(selected)
        return {
            "event_tier": int(event_tier),
            "min_confidence": float(min_confidence),
            "rolling_days": int(rolling_days),
            "n": n,
            "accuracy": round(sum(selected) / n, 4) if n else None,
        }

    def mark_prediction_run_started(
        self,
        run_key: str,
        target_date_local: str,
        timestamp: datetime | None = None,
    ) -> None:
        started_at = (timestamp or _utcnow()).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_runs (
                    run_key, target_date_local, started_at, completed_at,
                    status, result_count, error_message
                ) VALUES (?, ?, ?, NULL, 'started', NULL, NULL)
                ON CONFLICT(run_key, target_date_local) DO UPDATE SET
                    started_at = excluded.started_at,
                    completed_at = NULL,
                    status = 'started',
                    result_count = NULL,
                    error_message = NULL
                """,
                (str(run_key), str(target_date_local), started_at),
            )
            conn.commit()

    def mark_prediction_run_finished(
        self,
        run_key: str,
        target_date_local: str,
        *,
        status: str,
        result_count: int | None = None,
        error_message: str | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        completed_at = (timestamp or _utcnow()).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE prediction_runs
                SET completed_at = ?,
                    status = ?,
                    result_count = ?,
                    error_message = ?
                WHERE run_key = ?
                  AND target_date_local = ?
                """,
                (
                    completed_at,
                    str(status),
                    int(result_count) if result_count is not None else None,
                    (str(error_message)[:1000] if error_message else None),
                    str(run_key),
                    str(target_date_local),
                ),
            )
            conn.commit()

    def prediction_run_completed(
        self,
        run_key: str,
        target_date_local: str,
    ) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT status
                FROM prediction_runs
                WHERE run_key = ?
                  AND target_date_local = ?
                """,
                (str(run_key), str(target_date_local)),
            ).fetchone()
        if row is None:
            return False
        return str(row["status"]).strip().lower() == "completed"

    # ── Core accuracy helper ───────────────────────────────────────────────────

    def _resolved_rows_first_daily(self, cutoff_iso: str) -> list[sqlite3.Row]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                WITH resolved AS (
                    SELECT
                        p.*,
                        COALESCE(
                            NULLIF(p.prediction_day_local, ''),
                            substr(p.timestamp, 1, 10)
                        ) AS prediction_day_eval
                    FROM predictions p
                    WHERE p.actual_winner IS NOT NULL
                      AND p.timestamp >= ?
                ),
                first_daily AS (
                    SELECT MIN(id) AS id
                    FROM resolved
                    GROUP BY match_id, prediction_day_eval
                )
                SELECT r.*
                FROM resolved r
                JOIN first_daily f ON f.id = r.id
                ORDER BY r.timestamp DESC, r.id DESC
                """,
                (cutoff_iso,),
            ).fetchall()
        return rows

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
                "scoreline_accuracy": 0.0,
                "scoreline_count": 0,
            }

        correct = 0
        confidence_sum = 0.0
        brier_sum = 0.0
        high_confidence_correct = 0
        high_confidence_count = 0
        scoreline_correct = 0
        scoreline_count = 0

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

            predicted_scoreline = _normalize_scoreline(row["predicted_scoreline"])
            actual_scoreline = _normalize_scoreline(row["actual_scoreline"])
            if predicted_scoreline and actual_scoreline:
                scoreline_count += 1
                if predicted_scoreline == actual_scoreline:
                    scoreline_correct += 1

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
            "scoreline_accuracy": (
                round(scoreline_correct / scoreline_count, 4)
                if scoreline_count
                else 0.0
            ),
            "scoreline_count": scoreline_count,
        }

    # ── Rolling overall accuracy ───────────────────────────────────────────────

    def get_accuracy(self, rolling_days: int = 30) -> dict[str, Any]:
        cutoff = (_utcnow() - timedelta(days=rolling_days)).isoformat()
        rows = self._resolved_rows_first_daily(cutoff)

        stats = self._accuracy_from_rows(rows)
        stats["rolling_days"] = rolling_days
        return stats

    # ── Breakdown: by event tier ───────────────────────────────────────────────

    def get_accuracy_by_event_tier(
        self, rolling_days: int = 90
    ) -> dict[int, dict[str, Any]]:
        cutoff = (_utcnow() - timedelta(days=rolling_days)).isoformat()
        rows = self._resolved_rows_first_daily(cutoff)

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
        rows = self._resolved_rows_first_daily(cutoff)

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
        rows = self._resolved_rows_first_daily(cutoff)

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
        header = (
            f"{'window':>5}  {'resolved':>8}  {'accuracy':>8}  {'avg_conf':>8}  "
            f"{'brier':>7}  {'hi_conf_acc':>11}  {'hi_conf_n':>9}  "
            f"{'score_acc':>9}  {'score_n':>7}"
        )
        print(header)
        print("-" * max(len(header), 78))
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
                f"  {m['scoreline_accuracy']:>9.2%}"
                f"  {m['scoreline_count']:>7}"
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
                       actual_winner, timestamp, event_tier, map_predictions_json,
                       predicted_scoreline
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
    prediction_day_local: str | None = None,
    prediction_run_type: str = "manual",
    match_date_local: str | None = None,
    predicted_scoreline: str | None = None,
    predicted_scoreline_probability: float | None = None,
    scoreline_distribution: dict[str, float] | None = None,
    team_a_decimal_odds: float | None = None,
    team_b_decimal_odds: float | None = None,
    winner_decimal_odds: float | None = None,
    market_implied_winner: float | None = None,
    edge: float | None = None,
    should_bet: bool | None = None,
    paper_stake_units: float | None = None,
    match_start_ts_utc: str | None = None,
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
        prediction_day_local=prediction_day_local,
        prediction_run_type=prediction_run_type,
        match_date_local=match_date_local,
        predicted_scoreline=predicted_scoreline,
        predicted_scoreline_probability=predicted_scoreline_probability,
        scoreline_distribution=scoreline_distribution,
        team_a_decimal_odds=team_a_decimal_odds,
        team_b_decimal_odds=team_b_decimal_odds,
        winner_decimal_odds=winner_decimal_odds,
        market_implied_winner=market_implied_winner,
        edge=edge,
        should_bet=should_bet,
        paper_stake_units=paper_stake_units,
        match_start_ts_utc=match_start_ts_utc,
    )


def update_result(
    match_id: str | int, winner: str, actual_scoreline: str | None = None
) -> int:
    return _TRACKER.update_result(
        match_id=match_id,
        winner=winner,
        actual_scoreline=actual_scoreline,
    )


def mark_prediction_run_started(
    run_key: str,
    target_date_local: str,
    timestamp: datetime | None = None,
) -> None:
    _TRACKER.mark_prediction_run_started(
        run_key=run_key,
        target_date_local=target_date_local,
        timestamp=timestamp,
    )


def mark_prediction_run_finished(
    run_key: str,
    target_date_local: str,
    *,
    status: str,
    result_count: int | None = None,
    error_message: str | None = None,
    timestamp: datetime | None = None,
) -> None:
    _TRACKER.mark_prediction_run_finished(
        run_key=run_key,
        target_date_local=target_date_local,
        status=status,
        result_count=result_count,
        error_message=error_message,
        timestamp=timestamp,
    )


def prediction_run_completed(
    run_key: str,
    target_date_local: str,
) -> bool:
    return _TRACKER.prediction_run_completed(
        run_key=run_key,
        target_date_local=target_date_local,
    )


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
