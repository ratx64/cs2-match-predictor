#!/usr/bin/env bash
# Download required training datasets directly on a VPS using Kaggle API.
#
# Safety notes (disk):
#   - Default list is CSV-sized training sources only (~tens of MB).
#   - The multi‑GB CS2 telemetry dump is opt-in (CS2_KAGGLE_INCLUDE_TELEMETRY=1).
#   - Refuses to start when free space is below CS2_MIN_FREE_DISK_GB (default 10).
#   - After download, drops zip archives and non-tabular extract trees so we never
#     keep both a 36G zip and a 49G unpack.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS_DIR="${PROJECT_ROOT}/datasets"
MIN_FREE_GB="${CS2_MIN_FREE_DISK_GB:-10}"

# Canonical training CSVs used by model.CS2BettingModel._resolve_dataset_paths.
KAGGLE_DATASETS=(
  "griffindesroches/cs2-hltv-professional-match-statistics-dataset"
  "griffindesroches/cs2-professional-hltv-match-data-time-series"
  "ektarr/counter-strike-pro-matches"
)

# billpureskillgg/cs2-2023-11-23 is event telemetry (tens of GB). The trainer only
# scans datasets/*.csv and datasets/*.parquet, so this dump is unused by default.
if [[ "${CS2_KAGGLE_INCLUDE_TELEMETRY:-0}" == "1" ]]; then
  KAGGLE_DATASETS+=("billpureskillgg/cs2-2023-11-23")
  echo "NOTE: CS2_KAGGLE_INCLUDE_TELEMETRY=1 — including multi-GB telemetry dataset."
fi

echo "Project root: ${PROJECT_ROOT}"
mkdir -p "${DATASETS_DIR}"

# Prefer project venv so systemd/cron runs do not depend on a bare `python` on PATH.
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  export PATH="${PROJECT_ROOT}/.venv/bin:${PATH}"
fi
if command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
  python() { python3 "$@"; }
  export -f python
fi

free_disk_gb() {
  # Portable free space in whole GiB for the filesystem holding DATASETS_DIR.
  df -Pk "${DATASETS_DIR}" | awk 'NR==2 {printf "%d", $4 / 1024 / 1024}'
}

require_free_disk() {
  local avail_gb
  avail_gb="$(free_disk_gb)"
  if [[ -z "${avail_gb}" ]]; then
    echo "ERROR: could not determine free disk space for ${DATASETS_DIR}" >&2
    exit 1
  fi
  if (( avail_gb < MIN_FREE_GB )); then
    cat <<EOF >&2
ERROR: only ${avail_gb}G free under ${DATASETS_DIR}; need at least ${MIN_FREE_GB}G.
Refusing Kaggle download to avoid filling the disk (which takes down Postgres/Next/etc.).
Free space or lower CS2_MIN_FREE_DISK_GB if you accept the risk.
EOF
    exit 1
  fi
  echo "Free disk: ${avail_gb}G (minimum ${MIN_FREE_GB}G)"
}

# Keep only tabular training files. Drops leftover zips and extract trees (e.g. csds/).
prune_non_tabular_datasets() {
  local path nested base dest
  shopt -s nullglob
  # Promote any CSVs/parquets that unzipped into subfolders (before we delete trees).
  while IFS= read -r -d '' nested; do
    base="$(basename "${nested}")"
    dest="${DATASETS_DIR}/${base}"
    if [[ -e "${dest}" ]]; then
      dest="${DATASETS_DIR}/$(basename "$(dirname "${nested}")")_${base}"
    fi
    echo "  promoting tabular file: ${nested##"${DATASETS_DIR}"/} -> $(basename "${dest}")"
    mv -f "${nested}" "${dest}"
  done < <(find "${DATASETS_DIR}" -mindepth 2 -type f \( -iname '*.csv' -o -iname '*.parquet' \) -print0 2>/dev/null || true)

  for path in "${DATASETS_DIR}"/*; do
    if [[ -f "${path}" ]]; then
      case "${path,,}" in
        *.csv|*.parquet) ;;
        *.zip|*.7z|*.tar|*.tgz|*.tar.gz)
          echo "  pruning archive: $(basename "${path}")"
          rm -f "${path}"
          ;;
      esac
    elif [[ -d "${path}" ]]; then
      echo "  pruning extract tree: $(basename "${path}")/"
      rm -rf "${path}"
    fi
  done
  shopt -u nullglob
}

python_is_venv() {
  python - <<'PY'
import sys
raise SystemExit(0 if sys.prefix != getattr(sys, "base_prefix", sys.prefix) else 1)
PY
}

kaggle_package_available() {
  python - <<'PY'
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("kaggle") else 1)
PY
}

if ! kaggle_package_available; then
  if python_is_venv; then
    echo "Kaggle package not found in project virtualenv. Installing into active Python environment ..."
    python -m pip install kaggle
  else
    echo "Kaggle package not found. Installing with pip --user ..."
    python -m pip install --user kaggle

    USER_BASE="$(python -m site --user-base 2>/dev/null || true)"
    if [[ -n "${USER_BASE}" ]]; then
      export PATH="${USER_BASE}/bin:${PATH}"
    fi
  fi
fi

if ! kaggle_package_available; then
  cat <<'HELP'
ERROR: Python package 'kaggle' is still unavailable.

Try installing it manually and retry:
  python -m pip install kaggle
HELP
  exit 1
fi

KAGGLE_EXE="$(python - <<'PY'
import os
import shutil
import sys

scripts_dir = "Scripts" if os.name == "nt" else "bin"
candidate = os.path.join(sys.prefix, scripts_dir, "kaggle")
if os.name == "nt":
    candidate += ".exe"

print(candidate if os.path.exists(candidate) else shutil.which("kaggle") or "")
PY
)"

if [[ -z "${KAGGLE_EXE}" ]]; then
  cat <<'HELP'
ERROR: Kaggle package is installed, but the 'kaggle' command was not found.

Try reinstalling it manually and retry:
  python -m pip install --force-reinstall kaggle
HELP
  exit 1
fi
KAGGLE_CMD=("${KAGGLE_EXE}")

KAGGLE_JSON="${HOME}/.kaggle/kaggle.json"
KAGGLE_ACCESS_TOKEN="${HOME}/.kaggle/access_token"

if [[ ! -f "${KAGGLE_JSON}" && ! -f "${KAGGLE_ACCESS_TOKEN}" ]]; then
  cat <<'HELP'
ERROR: Missing Kaggle API credentials.

Setup steps:
  New Kaggle CLI token:
    mkdir -p ~/.kaggle
    echo '[token]' > ~/.kaggle/access_token
    chmod 600 ~/.kaggle/access_token

  Legacy API key:
    place kaggle.json at ~/.kaggle/kaggle.json
    chmod 600 ~/.kaggle/kaggle.json
HELP
  exit 1
fi

[[ ! -f "${KAGGLE_JSON}" ]] || chmod 600 "${KAGGLE_JSON}" || true
[[ ! -f "${KAGGLE_ACCESS_TOKEN}" ]] || chmod 600 "${KAGGLE_ACCESS_TOKEN}" || true

require_free_disk

echo "Downloading datasets to ${DATASETS_DIR} ..."
for dataset in "${KAGGLE_DATASETS[@]}"; do
  echo " - ${dataset}"
  require_free_disk
  "${KAGGLE_CMD[@]}" datasets download -d "${dataset}" -p "${DATASETS_DIR}" --unzip
  # Never keep zip + full extract (that is how the disk filled last time).
  prune_non_tabular_datasets
done

echo ""
echo "Done. CSV files now available in: ${DATASETS_DIR}"
echo "You can retrain with:"
echo "  python main.py --retrain"
