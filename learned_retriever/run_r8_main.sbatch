#!/bin/bash
# Round 8 (E34 + E35, val only): set-level curves for every method, tables, new label sets, evaluate.py --label-file.
# Usage: sbatch run_r8_main.sbatch
#SBATCH --job-name=lr-r8-main
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
cd ~/learned_retriever
R=runs
O=$R/round8
SPY=~/SI650_intraday_retrieval/.venv/bin/python
TPY=~/TS-RAG-repo/.venv/bin/python
$SPY setlevel.py run $O/e34 --procs 8
$SPY e34_tables.py $O/e34 > $O/e34/e34_tables.log
$TPY e35_labels.py $O/e34 $O/e35 > $O/e35/e35.log 2>&1
LF=""
for n in L-pq L-pq-sf L-dec L-tail L-mg9; do LF="$LF --label-file $n=$O/e35/labels_$n.parquet"; done
# shellcheck disable=SC2086
$SPY evaluate.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode $R/round0 $R/round1 $R/round2 $R/round3 \
  $R/round4 $R/round5 $R/round6 --splits val --out $O/e35/eval_labelfile $LF > $O/e35/eval_labelfile.log 2>&1
echo done
