#!/usr/bin/env bash
# Runs the whole data pipeline, in order. Every step can also be run on its own.
#
#   bash run_pipeline.sh [config]

set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${1:-configs/config.yaml}"
PY="${PYTHON:-python}"

$PY -m src.download_data   --config "$CONFIG"    # skips files we already have
$PY -m src.validate_data   --config "$CONFIG"
$PY -m src.preprocess_data --config "$CONFIG"
$PY -m src.segment_data    --config "$CONFIG"    # time horizons + usable windows per segmentation
$PY -m src.plot_data       --config "$CONFIG"
