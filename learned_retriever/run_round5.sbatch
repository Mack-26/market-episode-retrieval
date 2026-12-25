#!/bin/bash
# Round 5 GPU runs (E23), 12 in total: 4 arms, each task runs seeds 0-2 one after another.
# Usage: sbatch --array=0-3%6 run_round5.sbatch
#   0 r5_orglv_vf   r4_symctx_orglv flags + vol forecasts as inputs
#   1 r5_lv_vf      r4_symctx_lv flags + vol forecasts as inputs
#   2 r5_std        stdpath grades only (vol-standardised paths), vol inputs, dev ES with rescaled members
#   3 r5_std_slow   r5_std with lr 3e-4, 60 epochs, patience 10
#SBATCH --job-name=lr-r5
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
R=~/learned_retriever/runs
OUT=${OUT:-$R/round5}
POOL=$R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet
VF="--vol-feats $R/round5/volfc/volfc.parquet --std-col ${STDCOL:-predvol}"
i=${SLURM_ARRAY_TASK_ID}
EP=30; PAT=5; LR=1e-3
case $i in
  0) NAME=r5_orglv_vf; FLAGS="--aux-labels logvol --aux-weight 1.0 --sel-metric es" ;;
  1) NAME=r5_lv_vf;    FLAGS="--aux-labels logvol --aux-only --sel-metric es" ;;
  2) NAME=r5_std;      FLAGS="--aux-labels stdpath --aux-only --sel-metric es --rescale-members" ;;
  3) NAME=r5_std_slow; FLAGS="--aux-labels stdpath --aux-only --sel-metric es --rescale-members"; EP=60; PAT=10; LR=3e-4 ;;
esac
module load python/3.9.12
mkdir -p ~/learned_retriever/logs/r5
for SEED in ${SEEDS:-0 1 2}; do
  echo "task $i: $NAME seed=$SEED flags: $FLAGS $VF ${EXTRA:-}"
  # shellcheck disable=SC2086
  ~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval $OUT \
      --name "$NAME" --labels original --seed "$SEED" --exp all --model sym --ctx $FLAGS $VF \
      --early-stop dev --list-size 500 --steps 400 --epochs $EP --patience $PAT --lr $LR --hidden 256 --dim 64 \
      --extra-pool "$POOL" ${EXTRA:-} > ~/learned_retriever/logs/r5/${NAME}_s${SEED}.log 2>&1 || echo "seed $SEED FAILED"
done
grep -h -E "thresholds|best_epoch|val_ndcg10\"" ~/learned_retriever/logs/r5/${NAME}_s*.log || true
