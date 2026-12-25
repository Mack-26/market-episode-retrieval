#!/bin/bash
# Train the learned retriever: 3 experiments x 2 label sets x 3 seeds = 18 array tasks (GPU).
# Usage: sbatch run_experiments.sbatch          (extra train.py args can be passed after the script name)
#SBATCH --job-name=lr-train
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --array=0-17%6
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
EXPS=(all volq volonly)
LABELS=(original scalefree)
i=${SLURM_ARRAY_TASK_ID}
EXP=${EXPS[$((i / 6))]}
LAB=${LABELS[$(((i / 3) % 2))]}
SEED=$((i % 3))
module load python/3.9.12
~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval ~/learned_retriever/runs \
    --exp "$EXP" --labels "$LAB" --seed "$SEED" "$@"
