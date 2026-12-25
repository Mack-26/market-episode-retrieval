#!/bin/bash
# Round 2 extra (developer's addition, not in the plan): the E8 runs with a soft top-10 ES loss.
# Tasks 0-2 r2_es_top10 (with candidate future), 3-5 r2_es_obs_top10. Usage: sbatch --array=0-5%6 run_round2_topk.sbatch
#SBATCH --job-name=lr-r2k
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
i=${SLURM_ARRAY_TASK_ID}
SEED=$((i % 3))
if [ "$i" -lt 3 ]; then NAME=r2_es_top10; EXTRA="--cand-future"; else NAME=r2_es_obs_top10; EXTRA=""; fi
module load python/3.9.12
# shellcheck disable=SC2086
~/TS-RAG-repo/.venv/bin/python ~/learned_retriever/train.py ~/SI650_intraday_retrieval ~/learned_retriever/runs/round2 \
    --name "$NAME" --labels original --seed "$SEED" --exp all --model asym --ctx --bias $EXTRA \
    --loss es --sel-metric es --es-topk 10 \
    --early-stop dev --list-size 500 --steps 400 --epochs 30 --patience 5 --lr 1e-3 --hidden 256 --dim 64 "$@"
