#!/bin/bash
# Round 1 evaluation on val only (CPU): nDCG summary with priors and paired CIs vs r1_prior, then
# retrieval-as-forecast. Usage: sbatch run_eval_r1.sbatch
#SBATCH --job-name=lr-r1-eval
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs/round1
$PY ~/learned_retriever/evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R --splits val --ref r1_prior
$PY ~/learned_retriever/forecast_eval.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R
