#!/bin/bash
# Round 5 (E23): raw scoring of the r5 runs on E11 (forecast_eval, herd N = 10/50/100, iid + clustered CIs, the pick
# as an extra CI baseline) and official val pool nDCG@10 for the record (N = 10 and 50).
# Usage: sbatch --array=0-4%6 run_r5_e23eval.sbatch
#SBATCH --job-name=lr-r5-e23ev
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
M=("r5_orglv_vf [original]" "r5_lv_vf [original]" "r5_std [original]" "r5_std_slow [original]" "r4_symctx_orglv [original]")
i=$SLURM_ARRAY_TASK_ID
cd ~/learned_retriever
if [ $i -le 2 ]; then
  NS=(10 50 100); N=${NS[$i]}; OUT=$R/round5/fe_e23; mkdir -p $OUT
  $PY forecast_eval.py ~/SI650_intraday_retrieval $P/baselines $R/round4 $R/round5 --pool esval --pool-dir $P/processed \
      --subset all --herd $N --only-models "${M[@]}" --extra-bases "r4_symctx_orglv [original]" --cluster --n-boot 2000 \
      --out $OUT > $OUT/log_h$N.txt
else
  NS=(10 50); N=${NS[$((i - 3))]}; O=$R/round5/ndcg/h$N; mkdir -p $O
  $PY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R/round4 $R/round5 \
      --splits val --only r5_orglv_vf r5_lv_vf r5_std r5_std_slow r4_symctx_orglv --herd $N --ref r4_symctx_orglv --out $O > $O/log.txt
fi
