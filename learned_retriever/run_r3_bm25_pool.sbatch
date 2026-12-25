#!/bin/bash
# Round 3 (E11): BM25 on the independent val ES pool, running the TS-RAG-repo script unchanged.
# Usage: sbatch run_r3_bm25_pool.sbatch
#SBATCH --job-name=lr-r3-bm25
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
P=~/learned_retriever/runs/round3/es_pool_val
time ~/SI650_intraday_retrieval/.venv/bin/python ~/TS-RAG-repo/bm25_episode_retrieval.py \
    ~/SI650_intraday_retrieval $P/baselines --processed-dir $P/processed
