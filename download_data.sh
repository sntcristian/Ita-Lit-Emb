#!/usr/bin/env bash
set -euo pipefail

# Specify conda environment and directory to use for script execution

ENV_NAME="italitemb"
SCRIPT_DIR="."


run() { conda run --no-capture-output -n "$ENV_NAME" "$@"; }

echo "[1/4] Scraping XML files..."
run python bibit_scraper.py --out-dir ./xmls --start 1 --end 1710 --pad 6

echo "[2/4] Processing XML files into books/chunks..."
run python process_xmls.py --xml-dir ./xmls --out-dir ./data --chunk-size 1024

echo "[3/4] Sampling chunks for global dataset..."
run python sample_global.py 

echo "[4/4] Sampling chunks for diachronic dataset..."
run python sample_diachronic.py

echo "Done. Outputs written to $(pwd)/data"