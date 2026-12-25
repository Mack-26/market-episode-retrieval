#!/bin/bash
# E19, final test run, step 1 of 4 (CPU): build the test ES pool and score BM25 on it.
# The pick and the finalists are frozen in RESEARCH_LOG.md ("Final selection (explorer)"); nothing changes after
# the test numbers are seen. Steps:
#  1. this file: make_es_pool.py --split test (rng 653 / 654, same rule, 1,000 labelled test queries left out),
#     then BM25 on it with the unchanged TS-RAG-repo script;
#  2. run_final_tsrag.sbatch (GPU): the TS-RAG retriever on the test ES pool, unchanged script;
#  3. run_final_rescore.sbatch (array 0-8): train.py --score-from RUN --final-dir runs/final/<run> for the 9
#     finalist seed runs (val reproduced first, then val+test official pools and the test ES pool);
#  4. run_final_eval.sbatch (array): evaluate.py --splits val,test (N=10 and N=50) and forecast_eval.py --split test.
# Usage: I_AM_ALLOWED_TO_SCORE_TEST=yes sbatch run_final_test.sbatch
#SBATCH --job-name=lr-final-pool
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
[ "${I_AM_ALLOWED_TO_SCORE_TEST:-no}" = "yes" ] || { echo "E19 is gated" >&2; exit 1; }
PY=~/SI650_intraday_retrieval/.venv/bin/python
P=~/learned_retriever/runs/final/es_pool_test
cd ~/learned_retriever
$PY make_es_pool.py ~/SI650_intraday_retrieval $P --split test --query-seed 653 --cand-seed 654
time $PY ~/TS-RAG-repo/bm25_episode_retrieval.py ~/SI650_intraday_retrieval $P/baselines --processed-dir $P/processed
