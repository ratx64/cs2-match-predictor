#!/usr/bin/env bash
# Weekly autonomous dataset refresh + retrain.
#
# Disk safety: download_kaggle_datasets.sh refuses low free space, skips the
# multi-GB telemetry dump by default, and prunes zips / extract trees after each
# dataset. Override only intentionally:
#   CS2_KAGGLE_INCLUDE_TELEMETRY=1  CS2_MIN_FREE_DISK_GB=20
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

# Bound LightGBM/OpenMP thread fan-out under systemd CPUQuota so walk-forward
# folds make progress instead of thrashing the small VPS.
export OMP_NUM_THREADS="${CS2_TRAIN_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${CS2_TRAIN_THREADS:-2}"
export MKL_NUM_THREADS="${CS2_TRAIN_THREADS:-2}"
export LGBM_NUM_THREADS="${CS2_TRAIN_THREADS:-2}"

echo "[weekly_refresh] retraining models (skip HLTV results refresh)..."
# --retrain-only avoids Cloudflare-blocked HLTV scrapes during the weekly job;
# the always-on predictor still refreshes results on its normal cycle.
python main.py --retrain-only

echo "[weekly_refresh] done"
