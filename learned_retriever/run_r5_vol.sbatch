#!/bin/bash
# Round 5 (E20a): volatility forecasts for every episode (vol_baselines.py), CPU, torch venv (sklearn/scipy).
# Usage: sbatch run_r5_vol.sbatch
#SBATCH --job-name=lr-r5-vol
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
R=~/learned_retriever/runs
cd ~/learned_retriever
~/TS-RAG-repo/.venv/bin/python vol_baselines.py ~/SI650_intraday_retrieval \
    $R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet $R/round5/volfc
