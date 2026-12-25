#!/usr/bin/env bash
# Run the full data pipeline from the repository root. Every stage is idempotent and can be
# re-run on its own; raw files are never modified. Usage: bash scripts/run_pipeline.sh [config]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/config.yaml}"
PY="${PYTHON:-python}"

$PY -m pytest                                              # synthetic tests, no network
$PY -m src.download_data          --config "$CONFIG"       # skips files already on disk
$PY -m src.validate_data          --config "$CONFIG"
$PY -m src.preprocess_data        --config "$CONFIG"
$PY -m src.build_episodes         --config "$CONFIG"       # q = 6, 12, 24 bars; h = 12 bars
$PY -m src.build_relevance_labels --config "$CONFIG"       # optional stage
$PY -m src.analyze_data           --config "$CONFIG"
$PY -m src.plot_data              --config "$CONFIG"
