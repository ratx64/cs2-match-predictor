#!/usr/bin/env bash
# Daily SQLite backup with 14-day rotation.
#
# Uses `sqlite3 .backup` for a crash-consistent snapshot even while
# the predictor service is actively writing to the database.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

DB_PATH="${PROJECT_ROOT}/database.db"
BACKUP_DIR="${PROJECT_ROOT}/backups"
RETENTION_DAYS="${CS2_BACKUP_RETENTION_DAYS:-14}"
TIMESTAMP="$(date -u +%Y-%m-%dT%H-%M-%SZ)"

mkdir -p "${BACKUP_DIR}"

if [[ ! -f "${DB_PATH}" ]]; then
  echo "[backup] no database at ${DB_PATH} - nothing to back up"
  exit 0
fi

OUT="${BACKUP_DIR}/database-${TIMESTAMP}.db"
echo "[backup] writing ${OUT}"

if command -v sqlite3 >/dev/null 2>&1; then
  # `.backup` is the only safe way to copy a live SQLite file.
  # It takes a read lock, streams pages into the target, and releases.
  sqlite3 "${DB_PATH}" ".backup '${OUT}'"
else
  echo "[backup] WARNING: sqlite3 not installed, falling back to cp (may be inconsistent if predictor is writing)"
  cp -p "${DB_PATH}" "${OUT}"
fi

# Compress to save disk (older distros may not have zstd; gzip is universal).
if command -v zstd >/dev/null 2>&1; then
  zstd --rm -q -19 "${OUT}"
  OUT="${OUT}.zst"
elif command -v gzip >/dev/null 2>&1; then
  gzip -9 "${OUT}"
  OUT="${OUT}.gz"
fi

echo "[backup] created ${OUT} ($(du -h "${OUT}" | cut -f1))"

# Rotate: delete snapshots older than RETENTION_DAYS.
# `-mtime +N` means strictly older than N*24h, which is what we want.
find "${BACKUP_DIR}" \
  -maxdepth 1 \
  -type f \
  \( -name 'database-*.db' -o -name 'database-*.db.gz' -o -name 'database-*.db.zst' \) \
  -mtime "+${RETENTION_DAYS}" \
  -print -delete || true

echo "[backup] done. current snapshots:"
ls -1t "${BACKUP_DIR}" | head -20
