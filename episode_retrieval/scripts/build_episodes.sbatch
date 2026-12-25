#!/bin/bash
#SBATCH --job-name=build_episodes
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/build_episodes_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
.venv/bin/python -m src.build_episodes --config configs/config.yaml