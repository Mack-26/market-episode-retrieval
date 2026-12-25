#!/bin/bash
# Proposal baselines (Euclidean, cosine) on the SI650 episode-ranking task (CPU).
# Needs results_episode/scores_bm25.parquet. Usage: sbatch run_euclid_cosine.sbatch
#SBATCH --job-name=euclid-cosine
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
time ~/SI650_intraday_retrieval/.venv/bin/python ~/TS-RAG-repo/euclid_cosine_baselines.py \
    ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode
