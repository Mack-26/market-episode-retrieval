#!/bin/bash
# Round 2 evaluation on val only (CPU): nDCG of every round-1 and round-2 run with paired CIs vs r1_prior,
# then the forecast / distributional table (E7). Usage: sbatch run_eval_r2.sbatch
#SBATCH --job-name=lr-r2-eval
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
cd ~/learned_retriever
$PY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R/round2 $R/round1 --splits val --ref r1_prior --out $R/round2
$PY forecast_eval.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R/round2 $R/round1 --out $R/round2
