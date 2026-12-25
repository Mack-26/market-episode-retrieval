#!/bin/bash
# Candidate age, retrieval-as-forecast and classic retrieval models on one episode config (CPU).
# Needs scores_{tsrag,bm25}.parquet in RES. Defaults: the project config q12_h12.
# Usage: sbatch run_extras.sbatch
#SBATCH --job-name=extras
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
SI=$HOME/SI650_intraday_retrieval
RES=${RES:-$HOME/TS-RAG-repo/results_episode}
PY=$SI/.venv/bin/python
cd $HOME/TS-RAG-repo   # so the scripts can import rank_utils
for s in candidate_age retrieval_forecast retrieval_models; do
    echo "########## $s"
    time $PY $s.py $SI $RES
done
