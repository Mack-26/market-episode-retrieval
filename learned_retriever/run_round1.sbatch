#!/bin/bash
# Round 1: 7 variants x 2 label sets x 3 seeds (GPU). Tasks 0-35 are the planned six variants,
# 36-41 the optional r1_fa_noctx. Usage: sbatch --array=0-35%6 run_round1.sbatch
#SBATCH --job-name=lr-r1
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
NAMES=(r1_sym r1_symctx r1_asymobs r1_prior r1_fa r1_fa_volq r1_fa_noctx)
FLAGS=(
  "--exp all --model sym"
  "--exp all --model sym --ctx"
  "--exp all --model asym --ctx --bias"
  "--exp all --bias-only --cand-future --ctx"
  "--exp all --model asym --ctx --cand-future --bias"
  "--exp volq --model asym --ctx --cand-future --bias"
  "--exp all --model asym --cand-future --bias"
)
LABELS=(original scalefree)
i=${SLURM_ARRAY_TASK_ID}
V=$((i / 6))
LAB=${LABELS[$(((i / 3) % 2))]}
SEED=$((i % 3))
module load python/3.9.12
# shellcheck disable=SC2086
~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval ~/learned_retriever/runs/round1 \
    --name "${NAMES[$V]}" --labels "$LAB" --seed "$SEED" ${FLAGS[$V]} \
    --early-stop dev --list-size 500 --steps 400 --epochs 30 --patience 5 --lr 1e-3 --hidden 256 --dim 64 "$@"
