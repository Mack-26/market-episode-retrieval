#!/bin/bash
# E19 step 4 (CPU), one array task per evaluation:
#  0 evaluate.py val,test, plain lists (r1_prior both label sets, the pick unherded)
#  1 evaluate.py val,test, --herd 50 (the pick as delivered; baselines herded the same way)
#  2-5 forecast_eval.py on the test ES pool, --herd 10 / 30 / 50 / 100
#  6-7 forecast_eval.py on the official test pool, --herd 10 / 50
# Usage: sbatch --array=0-7%6 run_final_eval.sbatch
#SBATCH --job-name=lr-final-eval
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
[ "${I_AM_ALLOWED_TO_SCORE_TEST:-no}" = "yes" ] || { echo "E19 is gated" >&2; exit 1; }
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
F=$R/final
O=~/learned_retriever/final
P=$F/es_pool_test
i=${SLURM_ARRAY_TASK_ID}
cd ~/learned_retriever
case $i in
  0) mkdir -p $O/ndcg_h10
     $PY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $F --splits val,test \
         --only r1_prior r4_symctx_orglv --out $O/ndcg_h10 > $O/ndcg_h10/log.txt ;;
  1) mkdir -p $O/ndcg_h50
     $PY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $F --splits val,test \
         --only r4_symctx_orglv --herd 50 --out $O/ndcg_h50 > $O/ndcg_h50/log.txt ;;
  2|3|4|5) NS=(10 30 50 100); N=${NS[$((i - 2))]}; mkdir -p $O/estest
     $PY forecast_eval.py ~/SI650_intraday_retrieval $P/baselines $F --pool esval --pool-dir $P/processed \
         --split test --herd $N --out $O/estest > $O/estest/log_h$N.txt ;;
  6|7) NS=(10 50); N=${NS[$((i - 6))]}; mkdir -p $O/official_test
     $PY forecast_eval.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $F --split test --herd $N \
         --out $O/official_test > $O/official_test/log_h$N.txt ;;
esac
