#!/bin/bash
# Round 8 (E33, val only): metric checks (Random vs Monte Carlo, greedy oracle vs 1-swap, rerun of the explorer diag).
# Usage: sbatch run_r8_check.sbatch
#SBATCH --job-name=lr-r8-check
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
cd ~/learned_retriever
~/SI650_intraday_retrieval/.venv/bin/python setlevel.py check runs/round8/e33 > runs/round8/e33/check.log 2>&1
echo done
