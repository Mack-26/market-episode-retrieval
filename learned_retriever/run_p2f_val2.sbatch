#!/bin/bash
# Phase-2 final, val only: p2_refs.py on val2 with the E31 outputs (rerun after the npz-loading fix).
#SBATCH --job-name=lr-p2f-val2
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round7/logs/%x-%j.out
set -euo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
R=~/learned_retriever/runs
O=$R/round7/p2f_val
~/TS-RAG-repo/.venv/bin/python $R/round7/code/p2_refs.py ~/SI650_intraday_retrieval --frozen $R/round7/phase2_frozen.json \
    --pool $R/round5/es_pool_val2 --split val --p2-dir $R/round7/e31 --score-name scores_esval2.parquet \
    --out $O/refs_val2 > $O/refs_val2.log 2>&1
echo done
