#!/bin/bash
# Round 7 (E29): online-level predvol + vol CIs (vol_online.py), then the gauss / mix0.2 path laws of the classical
# vol models and predvol_ol on E11 (law_eval.py, one process per family). Tables: e29_tables.py afterwards.
#SBATCH --job-name=lr-r7-e29
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round7/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
C=$R/round7/code
L=$R/round7/logs
O=$R/round7/e29
PY=~/TS-RAG-repo/.venv/bin/python
mkdir -p $O
$PY $C/vol_online.py ~/SI650_intraday_retrieval $R/round5/volfc $O > $L/e29_vol_online.log 2>&1
COMMON="$HOME/SI650_intraday_retrieval $P/processed $P/baselines $R/round5/volfc $O"
for D in gauss mix0.2; do
  $PY $C/law_eval.py $COMMON --part param --dists $D --shapes flat --extra-vol $O/volfc_ol.parquet \
      --models rv_hour rv_open ewma tod har predvol predvol_ol > $L/e29_law_$D.log 2>&1 &
done
wait
echo done
