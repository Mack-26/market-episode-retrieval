#!/bin/bash
# Round 4 official-pool nDCG@10 of herded lists (CPU, val only), one array task per N.
# Usage: ONLY="name name ..." sbatch --array=0-4%6 run_r4_ndcg.sbatch   (N = 10 20 30 50 100)
#SBATCH --job-name=lr-r4-ndcg
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
NS=(${NS:-10 20 30 50 100})
N=${NS[$SLURM_ARRAY_TASK_ID]}
O=$R/round4/ndcg/h$N
mkdir -p $O
cd ~/learned_retriever
# shellcheck disable=SC2086
$PY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R/round1 $R/round2 $R/round3 $R/round4 \
    --splits val --only $ONLY --herd $N --ref r1_symctx --out $O > $O/log.txt
