#!/bin/bash
# Round 3 (E11): rescore earlier runs on the val ES pool (no training). Tasks 0-23:
# 8 run families x seeds 0-2. Usage: sbatch --array=0-23%6 run_r3_rescore.sbatch
#SBATCH --job-name=lr-r3-rescore
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:40:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
R=~/learned_retriever/runs
FAM=(round1/r1_sym_original round1/r1_sym_scalefree round1/r1_symctx_original round1/r1_symctx_scalefree
     round1/r1_asymobs_original round1/r1_asymobs_scalefree round1/r1_prior_original round2/r2_es_obs_original)
i=${SLURM_ARRAY_TASK_ID}
RUN=$R/${FAM[$((i / 3))]}_s$((i % 3))
echo "rescoring $RUN"
module load python/3.9.12
~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval $R/round3 --exp all \
    --score-from "$RUN" --extra-pool $R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet
