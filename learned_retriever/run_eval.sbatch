#!/bin/bash
# Evaluate every finished run in runs/ against both label sets (CPU). Usage: sbatch run_eval.sbatch
#SBATCH --job-name=lr-eval
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
~/SI650_intraday_retrieval/.venv/bin/python ~/learned_retriever/evaluate.py \
    ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode ~/learned_retriever/runs
