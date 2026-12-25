#!/bin/bash
# Round 5 (E20b): parametric path forecasts on the E11 pool, one array task per vol model.
# Usage: sbatch --array=0-7%6 run_r5_param.sbatch
#SBATCH --job-name=lr-r5-param
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
module load python/3.9.12
R=~/learned_retriever/runs
MS=(har histgb predvol har_tod ewma rv_hour rv_open tod)
M=${MS[$SLURM_ARRAY_TASK_ID]}
EXTRA=""
if [ "$M" = har ] || [ "$M" = histgb ]; then EXTRA="--replica"; fi
cd ~/learned_retriever
# shellcheck disable=SC2086
~/TS-RAG-repo/.venv/bin/python param_eval.py ~/SI650_intraday_retrieval \
    $R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet $R/round5/volfc $R/round5/param --models "$M" $EXTRA
