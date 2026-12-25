#!/bin/bash
# Phase-2 final, val only (before the test run): 1) vol_online.py with default flags must reproduce the E29 vol
# metric files byte for byte (the new --metric-split flag is off); 2) p2_refs.py on val2 (with the E31 outputs) and
# on E11-B (TS-RAG reference; P0 from the E25 bar npz). Nothing here reads a test pool.
#SBATCH --job-name=lr-p2f-val
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round7/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
R=~/learned_retriever/runs
C=$R/round7/code
PY=~/TS-RAG-repo/.venv/bin/python
O=$R/round7/p2f_val
mkdir -p $O
$PY $C/vol_online.py ~/SI650_intraday_retrieval $R/round5/volfc $O/vol_default > $O/vol_default.log 2>&1 &
$PY $C/p2_refs.py ~/SI650_intraday_retrieval --frozen $R/round7/phase2_frozen.json --pool $R/round5/es_pool_val2 \
    --split val --p2-dir $R/round7/e31 --score-name scores_esval2.parquet --out $O/refs_val2 > $O/refs_val2.log 2>&1 &
wait
$PY $C/p2_refs.py ~/SI650_intraday_retrieval --frozen $R/round7/phase2_frozen.json --pool $R/round3/es_pool_val \
    --split val --subset B --p0-e25 $R/round6/e25 --score-name scores_esval.parquet --out $O/refs_e11b > $O/refs_e11b.log 2>&1
for f in vol_metrics_r7.csv vol_ci.csv vol_monthly.csv volfc_ol.parquet vol_online.json; do
  cmp $O/vol_default/$f $R/round7/e29/$f && echo "same: $f"
done
echo done
