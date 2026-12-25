#!/bin/bash
# E19 step 3: rescore the 9 frozen finalist runs (no training). Each task rebuilds the model, checks it reproduces
# its stored val scores, then writes runs/final/<run>/{scores.parquet (val+test), scores_estest.parquet, run.json}.
# The original run folders are only read. Usage: sbatch --array=0-8%6 run_final_rescore.sbatch
#SBATCH --job-name=lr-final-rescore
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
[ "${I_AM_ALLOWED_TO_SCORE_TEST:-no}" = "yes" ] || { echo "E19 is gated" >&2; exit 1; }
R=~/learned_retriever/runs
FAM=(round4/r4_symctx_orglv_original round1/r1_prior_original round1/r1_prior_scalefree)
i=${SLURM_ARRAY_TASK_ID}
RUN=$R/${FAM[$((i / 3))]}_s$((i % 3))
FD=$R/final/$(basename "$RUN")
mkdir -p "$FD"
ln -sfn "$RUN/model.pt" "$FD/model.pt"
ln -sfn "$RUN/history.csv" "$FD/history.csv"
echo "rescoring $RUN into $FD"
module load python/3.9.12
~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval $R/final --exp all \
    --score-from "$RUN" --final-dir "$FD" --extra-pool $R/final/es_pool_test/processed/labels/q12_h12/labels.parquet
