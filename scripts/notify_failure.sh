#!/usr/bin/env bash
# Send a Telegram alert when a systemd unit fails.
# Invoked by cs2-failure-notify@<unit>.service via OnFailure=.
#
# Args:
#   $1  failing unit name (e.g. "cs2-predictor.service")
#
# Reads TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID from the .env file already
# loaded into the environment by EnvironmentFile=. Silently no-ops if
# Telegram is not configured so the OnFailure chain never itself fails.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT="${1:-unknown.service}"

# Defensive: also try sourcing .env in case the service didn't.
if [[ -z "${TELEGRAM_BOT_TOKEN:-}" || -z "${TELEGRAM_CHAT_ID:-}" ]]; then
  if [[ -f "${PROJECT_ROOT}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/.env"
    set +a
  fi
fi

if [[ -z "${TELEGRAM_BOT_TOKEN:-}" || -z "${TELEGRAM_CHAT_ID:-}" ]]; then
  echo "[notify_failure] TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID not set; skipping alert"
  exit 0
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "[notify_failure] curl not installed; cannot send Telegram alert"
  exit 0
fi

HOST="$(hostname 2>/dev/null || echo unknown-host)"
WHEN="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Pull last ~15 lines of unit status for context. Suppress errors so
# we always send something even if systemctl is restricted.
STATUS="$(systemctl status "${UNIT}" --no-pager --lines=15 2>&1 | head -40 || true)"
if [[ -z "${STATUS}" ]]; then
  STATUS="(no status output available)"
fi

TEXT="$(printf 'CS2 predictor alert\nHost: %s\nUnit: %s\nTime: %s\n\n%s' \
  "${HOST}" "${UNIT}" "${WHEN}" "${STATUS}")"

# Telegram caps message bodies at 4096 chars; trim defensively.
if [[ ${#TEXT} -gt 3800 ]]; then
  TEXT="${TEXT:0:3800}\n...(truncated)"
fi

# Never let a Telegram failure surface as a unit failure (would re-trigger OnFailure).
if ! curl -sS --max-time 15 \
  -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
  --data-urlencode "chat_id=${TELEGRAM_CHAT_ID}" \
  --data-urlencode "text=${TEXT}" \
  --data-urlencode "disable_web_page_preview=true" >/dev/null
then
  echo "[notify_failure] Telegram API call failed; continuing anyway"
fi

exit 0
