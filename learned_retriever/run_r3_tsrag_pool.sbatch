#!/bin/bash
# Round 3 (E11): the TS-RAG retriever on the independent val ES pool, running the TS-RAG-repo script unchanged.
# Usage: sbatch run_r3_tsrag_pool.sbatch
#SBATCH --job-name=lr-r3-tsrag
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
REPO=$HOME/TS-RAG-repo
P=~/learned_retriever/runs/round3/es_pool_val
WORK=${TMPDIR:-/tmp}/tsrag_$SLURM_JOB_ID
mkdir -p $WORK
module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate
export HF_HOME=$WORK/hf_cache
nvidia-smi --query-gpu=name,memory.total --format=csv
time python $REPO/tsrag_episode_retrieval.py ~/SI650_intraday_retrieval $P/baselines --processed-dir $P/processed
rm -rf $WORK
