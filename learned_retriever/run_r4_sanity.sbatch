#!/bin/bash
# Round 4 sanity checks (CPU): --herd 10 on the whole E11 pool must reproduce round 3; N = 50 is compared with
# the explorer's herding diagnostic. Usage: sbatch run_r4_sanity.sbatch
#SBATCH --job-name=lr-r4-sanity
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
O=$R/round4/sanity
mkdir -p $O
cd ~/learned_retriever
for N in 10 50; do
  $PY forecast_eval.py ~/SI650_intraday_retrieval $P/baselines $R/round1 --pool esval --pool-dir $P/processed \
      --only-models "r1_symctx [original]" --herd $N --out $O/h$N > $O/log_h$N.txt
done
