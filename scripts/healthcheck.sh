#!/usr/bin/env bash
# CS2 predictor healthcheck.
#
# Verifies:
#   - cs2-predictor.service is active
#   - database.db exists, integrity check passes
#   - latest prediction is recent (default: within 48h)
#   - cs2-kaggle-refresh.timer and cs2-backup.timer are registered
#   - trained model artifacts are present
#
# Exits 0 if all green, 1 if any check fails. Safe to wire into cron / Uptime Kuma / etc.
set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}" || { echo "ERROR: cannot cd to ${PROJECT_ROOT}" >&2; exit 2; }

MAX_PRED_AGE_HOURS="${CS2_HEALTH_MAX_PRED_AGE_HOURS:-48}"
status=0

pass() { printf '  \033[32m[OK]\033[0m %s\n' "$*"; }
fail() { printf '  \033[31m[FAIL]\033[0m %s\n' "$*"; status=1; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }

echo "== service =="
if command -v systemctl >/dev/null 2>&1; then
  if systemctl is-active --quiet cs2-predictor.service; then
    pass "cs2-predictor.service is active"
  else
    fail "cs2-predictor.service is NOT active"
  fi
else
  warn "systemctl not available - skipping service check"
fi

echo "== database =="
if [[ ! -f database.db ]]; then
  fail "database.db missing"
else
  pass "database.db present ($(du -h database.db | cut -f1))"
  if command -v sqlite3 >/dev/null 2>&1; then
    integ="$(sqlite3 database.db 'PRAGMA integrity_check;' 2>&1 | head -1 || echo error)"
    if [[ "${integ}" == "ok" ]]; then
      pass "integrity_check ok"
    else
      fail "integrity_check FAILED: ${integ}"
    fi

    last_pred="$(sqlite3 database.db 'SELECT MAX(timestamp) FROM predictions;' 2>/dev/null || true)"
    if [[ -z "${last_pred}" || "${last_pred}" == "None" ]]; then
      warn "no predictions logged yet"
    else
      # Compute age in hours. SQLite timestamps are ISO; date -d handles them.
      last_ts="$(date -u -d "${last_pred}" +%s 2>/dev/null || echo 0)"
      now_ts="$(date -u +%s)"
      age_h=$(( (now_ts - last_ts) / 3600 ))
      if [[ "${last_ts}" -eq 0 ]]; then
        warn "could not parse last prediction timestamp (${last_pred})"
      elif (( age_h > MAX_PRED_AGE_HOURS )); then
        fail "last prediction is ${age_h}h old (>${MAX_PRED_AGE_HOURS}h threshold) - last=${last_pred}"
      else
        pass "last prediction ${age_h}h ago (${last_pred})"
      fi
    fi
  else
    warn "sqlite3 CLI not installed - skipping integrity / freshness checks"
  fi
fi

echo "== models =="
if [[ -f models/cs2_match_predictor.joblib ]]; then
  pass "match-level model present"
else
  fail "match-level model MISSING (models/cs2_match_predictor.joblib)"
fi
if [[ -f models/cs2_map_predictor.joblib ]]; then
  pass "per-map model present"
else
  warn "per-map model missing (models/cs2_map_predictor.joblib) - only match-level predictions will work"
fi

echo "== timers =="
if command -v systemctl >/dev/null 2>&1; then
  for t in cs2-kaggle-refresh.timer cs2-backup.timer; do
    # Prefer unit-file/state checks: list-timers truncates names on narrow TTYs
    # and used to false-negative cs2-kaggle-refresh.timer.
    if systemctl cat "${t}" >/dev/null 2>&1 \
      || systemctl is-enabled "${t}" >/dev/null 2>&1 \
      || systemctl list-timers --all --full --no-pager 2>/dev/null | grep -Fq "${t}"; then
      state="$(systemctl is-active "${t}" 2>/dev/null || true)"
      enabled="$(systemctl is-enabled "${t}" 2>/dev/null || true)"
      pass "${t} registered (active=${state:-unknown}, enabled=${enabled:-unknown})"
    else
      warn "${t} not registered"
    fi
  done
else
  warn "systemctl not available - skipping timer check"
fi

echo "== backups =="
if [[ -d backups ]]; then
  count=$(find backups -maxdepth 1 -type f \( -name 'database-*.db' -o -name 'database-*.db.gz' -o -name 'database-*.db.zst' \) | wc -l)
  newest=$(ls -1t backups 2>/dev/null | head -1 || echo "")
  if (( count > 0 )); then
    pass "${count} backup(s), newest: ${newest}"
  else
    warn "backups/ exists but is empty"
  fi
else
  warn "backups/ directory does not exist yet (run cs2-backup.service once)"
fi

echo "== disk =="
MIN_FREE_GB="${CS2_HEALTH_MIN_FREE_DISK_GB:-5}"
avail_gb="$(df -Pk "${PROJECT_ROOT}" | awk 'NR==2 {printf "%d", $4 / 1024 / 1024}')"
use_pct="$(df -Pk "${PROJECT_ROOT}" | awk 'NR==2 {gsub(/%/,"",$5); print $5}')"
if [[ -z "${avail_gb}" ]]; then
  warn "could not read free disk space"
elif (( avail_gb < MIN_FREE_GB )); then
  fail "only ${avail_gb}G free (${use_pct}% used) — below ${MIN_FREE_GB}G; risk of Playwright/Postgres failures"
else
  pass "${avail_gb}G free (${use_pct}% used)"
fi
# Flag the failure mode that filled the disk last time.
if [[ -d "${PROJECT_ROOT}/datasets/csds" ]]; then
  csds_size="$(du -sh "${PROJECT_ROOT}/datasets/csds" 2>/dev/null | cut -f1 || echo '?')"
  fail "datasets/csds present (${csds_size}) — multi-GB telemetry extract should be pruned"
fi
zip_hits="$(find "${PROJECT_ROOT}/datasets" -maxdepth 1 -type f \( -name '*.zip' -o -name '*.7z' \) 2>/dev/null | wc -l)"
if (( zip_hits > 0 )); then
  fail "datasets/ still has ${zip_hits} archive file(s) — weekly download should prune these"
else
  pass "no leftover dataset archives under datasets/"
fi

echo
if (( status == 0 )); then
  echo "OVERALL: HEALTHY"
else
  echo "OVERALL: UNHEALTHY"
fi
exit ${status}
