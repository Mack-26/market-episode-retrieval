#!/bin/bash
# Round 6 GPU runs: each task runs seeds 0-2 one after another.
# Usage: sbatch --array=0-1%6 run_r6_gpu.sbatch
#   0 r6_sign      (E24 M2) sign grades only, epoch picked on the dev hit rate of the top-50 mean
#   1 r6_std_law   (E28) r5_std flags, epoch picked on the dev plain ES of the rescaled top-200 law
# Smoke test: OUT=... EP=1 STEPS=20 SEEDS=0 sbatch --array=0-1 run_r6_gpu.sbatch
#SBATCH --job-name=lr-r6
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
R=~/learned_retriever/runs
OUT=${OUT:-$R/round6}
POOL=$R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet
VF="--vol-feats $R/round5/volfc/volfc.parquet --std-col predvol"
i=${SLURM_ARRAY_TASK_ID}
EP=${EP:-30}; PAT=5; LR=1e-3; STEPS=${STEPS:-400}
case $i in
  0) NAME=r6_sign;     FLAGS="--aux-labels sign --aux-only --sel-metric hit" ;;
  1) NAME=r6_std_law;  FLAGS="--aux-labels stdpath --aux-only --sel-metric eslaw --rescale-members $VF" ;;
esac
module load python/3.9.12
mkdir -p ~/learned_retriever/logs/r6
for SEED in ${SEEDS:-0 1 2}; do
  echo "task $i: $NAME seed=$SEED flags: $FLAGS ${EXTRA:-}"
  # shellcheck disable=SC2086
  ~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval $OUT \
      --name "$NAME" --labels original --seed "$SEED" --exp all --model sym --ctx $FLAGS \
      --early-stop dev --list-size 500 --steps $STEPS --epochs $EP --patience $PAT --lr $LR --hidden 256 --dim 64 \
      --extra-pool "$POOL" ${EXTRA:-} > ~/learned_retriever/logs/r6/$(basename $OUT)_${NAME}_s${SEED}.log 2>&1 || echo "seed $SEED FAILED"
done
grep -h -E "thresholds|best_epoch|dev_hit|dev_eslaw|val_ndcg10\"" ~/learned_retriever/logs/r6/$(basename $OUT)_${NAME}_s*.log || true
