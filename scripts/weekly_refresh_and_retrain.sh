#!/usr/bin/env bash
# Weekly autonomous dataset refresh + retrain.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ ! -d ".venv" ]]; then
  echo "ERROR: .venv not found in ${PROJECT_ROOT}"
  echo "Create it first: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

# shellcheck disable=SC1091
source ".venv/bin/activate"

echo "[weekly_refresh] downloading Kaggle datasets..."
bash scripts/download_kaggle_datasets.sh

echo "[weekly_refresh] retraining models..."
python main.py --retrain

echo "[weekly_refresh] done"
