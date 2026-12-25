#!/bin/bash
# Round 2 GPU runs (24): E8 r2_es / r2_es_obs (original only, 3 seeds each, tasks 0-5) and
# E9 r2_asymobs_lam / r2_resid_lam / r2_resid_sm (both label sets x 3 seeds, tasks 6-23).
# Usage: sbatch --array=0-23%6 run_round2.sbatch
#SBATCH --job-name=lr-r2
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
R1=~/learned_retriever/runs/round1
i=${SLURM_ARRAY_TASK_ID}
LABELS=(original scalefree)
if [ "$i" -lt 6 ]; then
  SEED=$((i % 3)); LAB=original
  if [ "$i" -lt 3 ]; then NAME=r2_es; EXTRA="--cand-future"; else NAME=r2_es_obs; EXTRA=""; fi
  FLAGS="--model asym --ctx --bias $EXTRA --loss es --sel-metric es"
else
  j=$((i - 6)); V=$((j / 6)); LAB=${LABELS[$(((j / 3) % 2))]}; SEED=$((j % 3))
  case $V in
    0) NAME=r2_asymobs_lam; FLAGS="--model asym --ctx --bias --loss lambda" ;;
    1) NAME=r2_resid_lam; FLAGS="--model asym --ctx --cand-future --init-prior $R1/r1_prior_${LAB}_s${SEED} --loss lambda" ;;
    2) NAME=r2_resid_sm; FLAGS="--model asym --ctx --cand-future --init-prior $R1/r1_prior_${LAB}_s${SEED} --loss softmax" ;;
  esac
fi
echo "task $i: $NAME labels=$LAB seed=$SEED flags: $FLAGS"
module load python/3.9.12
# shellcheck disable=SC2086
~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval ~/learned_retriever/runs/round2 \
    --name "$NAME" --labels "$LAB" --seed "$SEED" --exp all $FLAGS \
    --early-stop dev --list-size 500 --steps 400 --epochs 30 --patience 5 --lr 1e-3 --hidden 256 --dim 64 "$@"
