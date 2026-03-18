#!/usr/bin/env bash
# Download required training datasets directly on a VPS using Kaggle API.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS_DIR="${PROJECT_ROOT}/datasets"

KAGGLE_DATASETS=(
  "griffindesroches/cs2-hltv-professional-match-statistics-dataset"
  "griffindesroches/cs2-professional-hltv-match-data-time-series"
)

echo "Project root: ${PROJECT_ROOT}"
mkdir -p "${DATASETS_DIR}"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Kaggle CLI not found. Installing with pip --user ..."
  python -m pip install --user kaggle
fi

if ! command -v kaggle >/dev/null 2>&1; then
  cat <<'HELP'
ERROR: kaggle command is still unavailable.

Try adding your user-base bin path to PATH and retry:
  export PATH="$HOME/.local/bin:$PATH"
HELP
  exit 1
fi

if [[ ! -f "${HOME}/.kaggle/kaggle.json" ]]; then
  cat <<'HELP'
ERROR: Missing Kaggle API token at ~/.kaggle/kaggle.json

Setup steps:
  1) Open https://www.kaggle.com/settings/account
  2) Create New Token (downloads kaggle.json)
  3) Move it to ~/.kaggle/kaggle.json
  4) chmod 600 ~/.kaggle/kaggle.json
HELP
  exit 1
fi

chmod 600 "${HOME}/.kaggle/kaggle.json" || true

echo "Downloading datasets to ${DATASETS_DIR} ..."
for dataset in "${KAGGLE_DATASETS[@]}"; do
  echo " - ${dataset}"
  kaggle datasets download -d "${dataset}" -p "${DATASETS_DIR}" --unzip
done

echo ""
echo "Done. CSV files now available in: ${DATASETS_DIR}"
echo "You can retrain with:"
echo "  python main.py --retrain"
