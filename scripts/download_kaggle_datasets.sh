#!/usr/bin/env bash
# Download required training datasets directly on a VPS using Kaggle API.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS_DIR="${PROJECT_ROOT}/datasets"

KAGGLE_DATASETS=(
  "griffindesroches/cs2-hltv-professional-match-statistics-dataset"
  "griffindesroches/cs2-professional-hltv-match-data-time-series"
  "billpureskillgg/cs2-2023-11-23"
  "ektarr/counter-strike-pro-matches"
)

echo "Project root: ${PROJECT_ROOT}"
mkdir -p "${DATASETS_DIR}"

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

echo "Downloading datasets to ${DATASETS_DIR} ..."
for dataset in "${KAGGLE_DATASETS[@]}"; do
  echo " - ${dataset}"
  "${KAGGLE_CMD[@]}" datasets download -d "${dataset}" -p "${DATASETS_DIR}" --unzip
done

echo ""
echo "Done. CSV files now available in: ${DATASETS_DIR}"
echo "You can retrain with:"
echo "  python main.py --retrain"
