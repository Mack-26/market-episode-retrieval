#!/bin/bash
# Round 7 (E31 / E32): score the frozen phase-2 finalists once on an ES pool with phase2_final.py.
#   E31:  OUT=$R/round7/e31 sbatch run_r7_e31.sbatch
#   E32 dry run (same pool, new folder, must give byte-identical CSVs):  OUT=$R/round7/e32_dryrun sbatch run_r7_e31.sbatch
# POOL / SCORE_NAME / SPLIT / EXTRA_VOL default to es_pool_val2 / scores_esval2.parquet / val / the frozen file's.
#SBATCH --job-name=lr-r7-e31
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round7/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
R=~/learned_retriever/runs
POOL=${POOL:-$R/round5/es_pool_val2}
SCORE_NAME=${SCORE_NAME:-scores_esval2.parquet}
SPLIT=${SPLIT:-val}
XV=""
[ -n "${EXTRA_VOL:-}" ] && XV="--extra-vol $EXTRA_VOL"
sha256sum -c $R/round7/phase2_frozen.sha256
# shellcheck disable=SC2086
~/TS-RAG-repo/.venv/bin/python $R/round7/code/phase2_final.py ~/SI650_intraday_retrieval \
    --frozen $R/round7/phase2_frozen.json --pool $POOL --score-name $SCORE_NAME --split $SPLIT --out $OUT $XV
