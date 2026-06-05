#!/usr/bin/env bash
# Install + enable the full 24/7 systemd stack for the CS2 predictor:
#   - cs2-predictor.service        - long-running daily prediction scheduler
#   - cs2-kaggle-refresh.service   - weekly dataset refresh + retrain (oneshot)
#   - cs2-kaggle-refresh.timer     - fires weekly, Sun 03:15
#   - cs2-backup.service           - daily SQLite backup (oneshot)
#   - cs2-backup.timer             - fires daily, 02:30
#   - cs2-failure-notify@.service  - Telegram alert template, fired via OnFailure=
#
# Optional:
#   - logrotate config under /etc/logrotate.d/cs2-predictor for file logs.
#
# Usage:
#   bash scripts/install_systemd_autonomous.sh [USER] [WORKDIR]
#
# Defaults: USER=$USER, WORKDIR=$(pwd) (resolved from script location).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SYSTEMD_SRC="${PROJECT_ROOT}/deploy/systemd"
LOGROTATE_SRC="${PROJECT_ROOT}/deploy/logrotate/cs2-predictor"

SYSTEMD_DIR="/etc/systemd/system"
LOGROTATE_DIR="/etc/logrotate.d"

TARGET_USER="${1:-${SUDO_USER:-$USER}}"
TARGET_WORKDIR="${2:-${PROJECT_ROOT}}"

SUDO_CMD=(sudo)
if [[ "${EUID}" -eq 0 ]]; then
  SUDO_CMD=()
elif ! command -v sudo >/dev/null 2>&1; then
  echo "ERROR: sudo is required when running as non-root."
  exit 1
fi

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: this installer only supports Linux systemd hosts."
  exit 1
fi

if [[ ! -d "${SYSTEMD_DIR}" ]]; then
  echo "ERROR: ${SYSTEMD_DIR} not found. Is systemd available on this VPS?"
  exit 1
fi

# Pre-flight checks
UNIT_FILES=(
  "cs2-predictor.service"
  "cs2-kaggle-refresh.service"
  "cs2-kaggle-refresh.timer"
  "cs2-backup.service"
  "cs2-backup.timer"
  "cs2-failure-notify@.service"
)
for f in "${UNIT_FILES[@]}"; do
  if [[ ! -f "${SYSTEMD_SRC}/${f}" ]]; then
    echo "ERROR: missing unit template: ${SYSTEMD_SRC}/${f}"
    exit 1
  fi
done

if [[ ! -d "${TARGET_WORKDIR}" ]]; then
  echo "ERROR: workdir does not exist: ${TARGET_WORKDIR}"
  exit 1
fi
if [[ ! -f "${TARGET_WORKDIR}/main.py" ]]; then
  echo "ERROR: expected main.py under workdir: ${TARGET_WORKDIR}"
  exit 1
fi
if [[ ! -x "${TARGET_WORKDIR}/.venv/bin/python" ]]; then
  echo "ERROR: virtualenv python missing: ${TARGET_WORKDIR}/.venv/bin/python"
  echo "Create it first:"
  echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi
if ! id -u "${TARGET_USER}" >/dev/null 2>&1; then
  echo "ERROR: user does not exist on this host: ${TARGET_USER}"
  exit 1
fi
if [[ ! -f "${TARGET_WORKDIR}/.env" ]]; then
  echo "WARNING: ${TARGET_WORKDIR}/.env not found."
  echo "         Failure alerts and Telegram summaries will be disabled until you create it."
fi
if ! command -v sqlite3 >/dev/null 2>&1; then
  echo "WARNING: sqlite3 CLI not installed - backups will fall back to plain cp (less safe)."
  echo "         Install with:  ${SUDO_CMD[*]:-sudo} apt-get install -y sqlite3"
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "WARNING: curl not installed - Telegram failure alerts will be skipped."
  echo "         Install with:  ${SUDO_CMD[*]:-sudo} apt-get install -y curl"
fi

# Make sure shipped scripts are executable.
chmod +x \
  "${PROJECT_ROOT}/scripts/notify_failure.sh" \
  "${PROJECT_ROOT}/scripts/backup_database.sh" \
  "${PROJECT_ROOT}/scripts/healthcheck.sh" \
  "${PROJECT_ROOT}/scripts/weekly_refresh_and_retrain.sh" \
  "${PROJECT_ROOT}/scripts/download_kaggle_datasets.sh" 2>/dev/null || true

echo "Installing systemd units for:"
echo "  user    = ${TARGET_USER}"
echo "  workdir = ${TARGET_WORKDIR}"
echo

# Templates that need __USER__ / __WORKDIR__ substitution.
TEMPLATED=(
  "cs2-predictor.service"
  "cs2-kaggle-refresh.service"
  "cs2-backup.service"
  "cs2-failure-notify@.service"
)
# Static units (timers).
STATIC=(
  "cs2-kaggle-refresh.timer"
  "cs2-backup.timer"
)

for unit in "${TEMPLATED[@]}"; do
  echo "  installing ${SYSTEMD_DIR}/${unit}"
  "${SUDO_CMD[@]}" sed \
    "s|__USER__|${TARGET_USER}|g; s|__WORKDIR__|${TARGET_WORKDIR}|g" \
    "${SYSTEMD_SRC}/${unit}" \
    | "${SUDO_CMD[@]}" tee "${SYSTEMD_DIR}/${unit}" >/dev/null
done

for unit in "${STATIC[@]}"; do
  echo "  installing ${SYSTEMD_DIR}/${unit}"
  "${SUDO_CMD[@]}" cp "${SYSTEMD_SRC}/${unit}" "${SYSTEMD_DIR}/${unit}"
done

# Optional logrotate config (only if user has logrotate installed).
if [[ -d "${LOGROTATE_DIR}" && -f "${LOGROTATE_SRC}" ]]; then
  echo "  installing ${LOGROTATE_DIR}/cs2-predictor"
  "${SUDO_CMD[@]}" sed \
    "s|__USER__|${TARGET_USER}|g; s|__WORKDIR__|${TARGET_WORKDIR}|g" \
    "${LOGROTATE_SRC}" \
    | "${SUDO_CMD[@]}" tee "${LOGROTATE_DIR}/cs2-predictor" >/dev/null
else
  echo "  (skipping logrotate config - ${LOGROTATE_DIR} not present)"
fi

echo
echo "Reloading systemd..."
"${SUDO_CMD[@]}" systemctl daemon-reload

echo "Validating unit files..."
"${SUDO_CMD[@]}" systemd-analyze verify \
  "${SYSTEMD_DIR}/cs2-predictor.service" \
  "${SYSTEMD_DIR}/cs2-kaggle-refresh.service" \
  "${SYSTEMD_DIR}/cs2-kaggle-refresh.timer" \
  "${SYSTEMD_DIR}/cs2-backup.service" \
  "${SYSTEMD_DIR}/cs2-backup.timer" \
  "${SYSTEMD_DIR}/cs2-failure-notify@.service" || {
    echo "WARNING: systemd-analyze verify reported issues. Continuing anyway."
  }

echo "Enabling units..."
"${SUDO_CMD[@]}" systemctl enable --now cs2-predictor.service
"${SUDO_CMD[@]}" systemctl enable --now cs2-kaggle-refresh.timer
"${SUDO_CMD[@]}" systemctl enable --now cs2-backup.timer

cat <<DONE

Autonomous mode enabled.

Inspect:
  systemctl status cs2-predictor.service --no-pager
  systemctl list-timers --all | grep cs2-
  journalctl -u cs2-predictor.service -f
  bash ${TARGET_WORKDIR}/scripts/healthcheck.sh

Trigger a one-off backup or refresh manually:
  ${SUDO_CMD[*]:-sudo} systemctl start cs2-backup.service
  ${SUDO_CMD[*]:-sudo} systemctl start cs2-kaggle-refresh.service

Telegram failure alerts are wired in via OnFailure=. They activate as soon as
TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set in ${TARGET_WORKDIR}/.env.
DONE
