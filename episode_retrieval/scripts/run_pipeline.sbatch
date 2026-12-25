#!/bin/bash
# Great Lakes batch wrapper: sbatch scripts/run_pipeline.sbatch   (from the repository root)
#SBATCH --job-name=si650_pipeline
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/pipeline_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
PYTHON=.venv/bin/python bash scripts/run_pipeline.sh configs/config.yaml
