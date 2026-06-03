#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────
#  SpeechPedagoNet — One-Click Launcher (Linux/Mac)
# ─────────────────────────────────────────────────────────────────

set -e

echo ""
echo "============================================================"
echo "  SpeechPedagoNet v1.0 - Experimental Pipeline"
echo "============================================================"
echo ""

cd "$(dirname "$0")"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] python3 not found. Install Python 3.10+ first."
    exit 1
fi

# Check dataset
if [ ! -f "dataset/train.csv" ]; then
    echo "[WARNING] Dataset not found at: dataset/train.csv"
    echo ""
    echo "Download from:"
    echo "  https://www.kaggle.com/datasets/thedevastator/multi-language-dialogue-dataset-for-gpt-4"
    echo ""
    echo "Place 'train.csv' in the 'dataset' folder, then re-run this script."
    exit 1
fi

# Install dependencies if needed
echo "Checking dependencies..."
if ! python3 -c "import pandas, numpy, sklearn, matplotlib, seaborn, scipy" 2>/dev/null; then
    echo "Installing required packages..."
    python3 -m pip install -r requirements.txt
fi

# Run pipeline
echo ""
echo "Starting experiment..."
echo ""
python3 main.py

echo ""
echo "============================================================"
echo "  Experiment complete! Check the 'outputs' folder."
echo "============================================================"
