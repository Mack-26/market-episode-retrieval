#!/bin/bash
# Round 3 GPU runs, 30 in total: 10 configurations, each task runs seeds 0-2 one after another
# (the GPUs are exclusive-process, and the class account gets one GPU at a time). Usage: sbatch --array=0-9%6 run_round3.sbatch
#   0 r3_ples_symctx  1 r3_ples_symctx_ws  2 r3_ples_symctx_volq  3 r3_ples_asymobs  4 r3_ples_fa   (E12)
#   5 r3_both_symctx  6 r3_both_asymobs                                                           (E13)
#   7 r3_both_ples_symctx                                                                         (E14)
#   8 r3_symctx_slow original  9 r3_symctx_slow scalefree                                          (E15)
#SBATCH --job-name=lr-r3
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
R=~/learned_retriever/runs
POOL=$R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet
i=${SLURM_ARRAY_TASK_ID}
PLES="--loss ples --sel-metric es --epochs 40 --patience 8"
EXP=all; LAB=original; WS=""
case $i in
  0) NAME=r3_ples_symctx;      FLAGS="--model sym --ctx $PLES" ;;
  1) NAME=r3_ples_symctx_ws;   FLAGS="--model sym --ctx $PLES --lr 3e-4"; WS=1 ;;
  2) NAME=r3_ples_symctx_volq; FLAGS="--model sym --ctx $PLES"; EXP=volq ;;
  3) NAME=r3_ples_asymobs;     FLAGS="--model asym --ctx --bias $PLES" ;;
  4) NAME=r3_ples_fa;          FLAGS="--model asym --ctx --bias --cand-future $PLES" ;;
  5) NAME=r3_both_symctx;      FLAGS="--model sym --ctx --epochs 30 --patience 5"; LAB=both ;;
  6) NAME=r3_both_asymobs;     FLAGS="--model asym --ctx --bias --epochs 30 --patience 5"; LAB=both ;;
  7) NAME=r3_both_ples_symctx; FLAGS="--model sym --ctx --loss both_ples --sel-metric es --epochs 40 --patience 8"; LAB=both ;;
  8) NAME=r3_symctx_slow;      FLAGS="--model sym --ctx --lr 3e-4 --epochs 60 --patience 10" ;;
  9) NAME=r3_symctx_slow;      FLAGS="--model sym --ctx --lr 3e-4 --epochs 60 --patience 10"; LAB=scalefree ;;
esac
module load python/3.9.12
mkdir -p ~/learned_retriever/logs/r3
for SEED in 0 1 2; do
  EXTRA=""
  [ -n "$WS" ] && EXTRA="--init-from $R/round1/r1_symctx_original_s$SEED"
  echo "task $i: $NAME labels=$LAB exp=$EXP seed=$SEED flags: $FLAGS $EXTRA"
  # shellcheck disable=SC2086
  ~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval $R/round3 \
      --name "$NAME" --labels "$LAB" --seed "$SEED" --exp "$EXP" $FLAGS $EXTRA \
      --early-stop dev --list-size 500 --steps 400 --hidden 256 --dim 64 --extra-pool "$POOL" \
      > ~/learned_retriever/logs/r3/${NAME}_${LAB}_s${SEED}.log 2>&1 || echo "seed $SEED FAILED"
done
grep -h -E "best_epoch|val_ndcg10\"" ~/learned_retriever/logs/r3/${NAME}_${LAB}_s*.log
