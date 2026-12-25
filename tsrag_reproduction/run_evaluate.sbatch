#!/bin/bash
# Score all episode rankers against both label sets, overall and by volatility quartile (CPU).
# Needs results_episode/scores_{tsrag,bm25}.parquet. Usage: sbatch run_evaluate.sbatch
#SBATCH --job-name=eval-rankings
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
time ~/SI650_intraday_retrieval/.venv/bin/python ~/TS-RAG-repo/evaluate_rankings.py \
    ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode
