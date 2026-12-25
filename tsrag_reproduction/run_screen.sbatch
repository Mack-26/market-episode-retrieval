#!/bin/bash
# Build per-episode context features, then screen them as single-feature rankers on val (CPU).
# Usage: sbatch run_screen.sbatch
#SBATCH --job-name=feature-screen
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
time $PY ~/TS-RAG-repo/build_context_features.py ~/SI650_intraday_retrieval
time $PY ~/TS-RAG-repo/screen_features.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode
