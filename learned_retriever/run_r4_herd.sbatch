#!/bin/bash
# Round 4 forecast evaluation with herding (CPU), one array task per N, on one half of the E11 pool.
# The learned models to score are read from a text file, one "name [labels]" per line.
# Usage: SUBSET=A MODELS=file OUT=dir sbatch --array=0-4%6 run_r4_herd.sbatch   (N = 10 20 30 50 100)
#SBATCH --job-name=lr-r4-herd
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
NS=(${NS:-10 20 30 50 100})
N=${NS[$SLURM_ARRAY_TASK_ID]}
mapfile -t M < "$MODELS"
mkdir -p "$OUT"
cd ~/learned_retriever
$PY forecast_eval.py ~/SI650_intraday_retrieval $P/baselines $R/round1 $R/round2 $R/round3 $R/round4 --pool esval \
    --pool-dir $P/processed --subset "$SUBSET" --herd "$N" --only-models "${M[@]}" \
    --extra-bases "r1_symctx [original]" --out "$OUT" > "$OUT/log_${SUBSET}_h$N.txt"
