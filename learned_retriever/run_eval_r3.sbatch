#!/bin/bash
# Round 3 evaluation on val only (CPU): nDCG of every round-1/2/3 run (paired CIs vs r1_symctx), the
# distributional table on the official val pool and on the independent val ES pool (E11), extra CIs.
# Usage: sbatch run_eval_r3.sbatch
#SBATCH --job-name=lr-r3-eval
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
cd ~/learned_retriever
$PY forecast_eval.py ~/SI650_intraday_retrieval $P/baselines $R/round3 $R/round1 $R/round2 --pool esval \
    --pool-dir $P/processed --extra-bases "r1_symctx [original]" --out $R/round3 > /dev/null
$PY forecast_eval.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R/round3 $R/round1 $R/round2 \
    --extra-bases "r1_symctx [original]" --out $R/round3 > /dev/null
$PY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R/round3 $R/round1 $R/round2 --splits val \
    --ref r1_symctx --out $R/round3 > /dev/null
$PY extra_ci_r3.py $R/round3
