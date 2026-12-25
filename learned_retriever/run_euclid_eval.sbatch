#!/bin/bash
# Post-hoc baseline check (added after the E19 test pass; models unchanged, nothing re-selected):
# the frozen learned retriever against the project-update baselines Euclidean / cosine (returns and all
# features) and Recency, on val and test, under both label sets. Same code path as run_final_eval.sbatch
# tasks 0-1, plus --extra-baselines. Writes only to ~/learned_retriever/final_euclid.
#  0 plain top-10 (r1_prior both label sets, the pick unherded)
#  1 --herd 50 (the pick as delivered; every baseline herded the same way)
# Usage: sbatch --array=0-1 run_euclid_eval.sbatch
#SBATCH --job-name=lr-euclid-eval
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
F=~/learned_retriever/runs/final
O=~/learned_retriever/final_euclid
i=${SLURM_ARRAY_TASK_ID}
cd ~/learned_retriever
case $i in
  0) D=$O/ndcg_h10; [ -e $D/summary.json ] && { echo "$D exists" >&2; exit 1; }; mkdir -p $D
     $PY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $F --splits val,test \
         --only r1_prior r4_symctx_orglv --extra-baselines --out $D > $D/log.txt ;;
  1) D=$O/ndcg_h50; [ -e $D/summary.json ] && { echo "$D exists" >&2; exit 1; }; mkdir -p $D
     $PY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $F --splits val,test \
         --only r4_symctx_orglv --herd 50 --extra-baselines --out $D > $D/log.txt ;;
esac
