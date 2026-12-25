#!/bin/bash
# E19 step 2 (GPU): the TS-RAG retriever on the test ES pool, running the TS-RAG-repo script unchanged.
#SBATCH --job-name=lr-final-tsrag
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
[ "${I_AM_ALLOWED_TO_SCORE_TEST:-no}" = "yes" ] || { echo "E19 is gated" >&2; exit 1; }
REPO=$HOME/TS-RAG-repo
P=~/learned_retriever/runs/final/es_pool_test
WORK=${TMPDIR:-/tmp}/tsrag_$SLURM_JOB_ID
mkdir -p $WORK
module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate
export HF_HOME=$WORK/hf_cache
time python $REPO/tsrag_episode_retrieval.py ~/SI650_intraday_retrieval $P/baselines --processed-dir $P/processed
rm -rf $WORK
