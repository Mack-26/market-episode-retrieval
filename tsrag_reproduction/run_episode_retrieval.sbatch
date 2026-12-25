#!/bin/bash
# TS-RAG retriever on the SI650 episode-ranking task (nDCG@k / Recall@k vs random).
# Usage: sbatch run_episode_retrieval.sbatch
#SBATCH --job-name=tsrag-episodes
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
REPO=$HOME/TS-RAG-repo
WORK=${TMPDIR:-/tmp}/tsrag_$SLURM_JOB_ID
mkdir -p $WORK

module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate
export HF_HOME=$WORK/hf_cache

nvidia-smi --query-gpu=name,memory.total --format=csv
time python $REPO/tsrag_episode_retrieval.py ~/SI650_intraday_retrieval $REPO/results_episode
rm -rf $WORK
