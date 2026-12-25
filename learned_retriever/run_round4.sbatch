#!/bin/bash
# Round 4 GPU runs (E17), 12 in total: 4 arms, each task runs seeds 0-2 one after another
# (the GPUs are exclusive-process). Usage: sbatch --array=0-3%6 run_round4.sbatch
#   0 r4_symctx_lv     logvol grades only, epoch picked on dev ES
#   1 r4_symctx_orglv  CE(original) + 1.0 CE(logvol), epoch picked on dev ES
#   2 r4_symctx_es     r1_symctx flags, epoch picked on dev ES (selection-only ablation)
#   3 r4_symctx_volq   r1_symctx flags with --exp volq
#SBATCH --job-name=lr-r4
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:30:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
R=~/learned_retriever/runs
OUT=${OUT:-$R/round4}
POOL=$R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet
i=${SLURM_ARRAY_TASK_ID}
EXP=all
case $i in
  0) NAME=r4_symctx_lv;    FLAGS="--aux-labels logvol --aux-only --sel-metric es" ;;
  1) NAME=r4_symctx_orglv; FLAGS="--aux-labels logvol --aux-weight 1.0 --sel-metric es" ;;
  2) NAME=r4_symctx_es;    FLAGS="--sel-metric es" ;;
  3) NAME=r4_symctx_volq;  FLAGS=""; EXP=volq ;;
esac
module load python/3.9.12
mkdir -p ~/learned_retriever/logs/r4
for SEED in ${SEEDS:-0 1 2}; do
  echo "task $i: $NAME exp=$EXP seed=$SEED flags: $FLAGS ${EXTRA:-}"
  # shellcheck disable=SC2086
  ~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval $OUT \
      --name "$NAME" --labels original --seed "$SEED" --exp "$EXP" --model sym --ctx $FLAGS \
      --early-stop dev --list-size 500 --steps 400 --epochs 30 --patience 5 --lr 1e-3 --hidden 256 --dim 64 \
      --extra-pool "$POOL" ${EXTRA:-} > ~/learned_retriever/logs/r4/${NAME}_s${SEED}.log 2>&1 || echo "seed $SEED FAILED"
done
grep -h -E "logvol thresholds|best_epoch|val_ndcg10\"" ~/learned_retriever/logs/r4/${NAME}_s*.log || true
