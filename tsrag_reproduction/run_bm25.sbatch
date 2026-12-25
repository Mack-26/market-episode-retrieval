#!/bin/bash
# BM25 baseline on the SI650 episode-ranking task (CPU only).
# Usage: sbatch run_bm25.sbatch
#SBATCH --job-name=bm25-episodes
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
time ~/SI650_intraday_retrieval/.venv/bin/python ~/TS-RAG-repo/bm25_episode_retrieval.py \
    ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode
