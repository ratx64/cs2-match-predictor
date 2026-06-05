#!/usr/bin/env bash
# CS2 Prediction Engine — one-time setup
set -euo pipefail

echo "=== Step 1: Installing Python dependencies ==="
pip install -r requirements.txt

echo ""
echo "=== Step 2: Fetching Camoufox browser binary ==="
echo "(This is a ~100MB stealth Firefox build — download only happens once)"
python -m camoufox fetch

echo ""
echo "=== Step 3: Verifying Camoufox works ==="
python -c "
import asyncio
from camoufox.async_api import AsyncCamoufox
async def test():
    async with AsyncCamoufox(headless=True, block_images=True) as browser:
        page = await browser.new_page()
        await page.goto('https://httpbin.org/headers')
        content = await page.content()
        assert 'User-Agent' in content, 'Page did not load correctly'
        print('  Camoufox launch OK')
asyncio.run(test())
" && echo "  Browser backend: OK" || echo "  WARNING: Camoufox test failed — check your Python/system setup"

echo ""
echo "=== Step 4: Checking for training data ==="
if ls datasets/*.csv 2>/dev/null | head -1 | grep -q .; then
    echo "  Found dataset CSVs in datasets/ — ready to train."
else
    cat << 'HELP'
  WARNING: No CSVs found in datasets/

  Download training data from Kaggle (free account required):
    1. https://www.kaggle.com/datasets/griffindesroches/cs2-hltv-professional-match-statistics-dataset
    2. https://www.kaggle.com/datasets/griffindesroches/cs2-professional-hltv-match-data-time-series
  Fast VPS option (after adding ~/.kaggle/kaggle.json):
    bash scripts/download_kaggle_datasets.sh

  Place the CSV files in datasets/, then run:
    python main.py --retrain
HELP
fi

echo ""
echo "=== Setup complete ==="
echo ""
echo "  Train model (first run):   python main.py --retrain"
echo "  Single prediction cycle:   python main.py --predict"
echo "  Scheduler mode (daily + nightly maintenance):  python main.py"
echo "  Accuracy dashboard:        python main.py --dashboard"
