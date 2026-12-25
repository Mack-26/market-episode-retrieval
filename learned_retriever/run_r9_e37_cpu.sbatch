#!/bin/bash
# Round 9 (E37) on CPU nodes (the GPU queue was ~3.5 h deep). Same flags as run_r9_e37.sbatch; several runs side by
# side, 8 threads each. RUNS holds "name:seed" items; WAVES of them run one after another (separated by '|').
#   RUNS="r9_es_raw:0 r9_es_raw:1 r9_es_raw:2 | r9_es_era:0" sbatch run_r9_e37_cpu.sbatch
#SBATCH --job-name=lr-r9-e37c
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=24
#SBATCH --mem=150G
#SBATCH --time=05:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round9/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
R=~/learned_retriever/runs
CODE=$R/round9/code
OUT=${OUT:-$R/round9/e37}
PY=~/TS-RAG-repo/.venv/bin/python
V2=$R/round5/es_pool_val2/processed/labels/q12_h12/labels.parquet
BASE="--exp all --labels original --model asym --ctx --loss es --sel-metric eswlaw --early-stop dev
      --vol-feats $R/round5/volfc/volfc.parquet --std-col predvol --list-size 500 --steps 400 --epochs 30
      --patience 5 --lr 1e-3 --hidden 256 --dim 64 --extra-pool $V2 --score-name scores_val2_r9.parquet"
mkdir -p $OUT/logs
one() {
  local name=${1%%:*} seed=${1##*:} extra=""
  case $name in
    r9_es_resc) extra="--es-rescale-loss" ;;
    r9_es_era)  extra="--train-start 2024-01-01" ;;
  esac
  # shellcheck disable=SC2086
  $PY $CODE/train.py ~/SI650_intraday_retrieval $OUT --name $name --seed $seed $BASE $extra \
    > $OUT/logs/${name}_s${seed}.log 2>&1 || echo "$name seed $seed FAILED"
}
IFS='|' read -ra WAVES <<< "$RUNS"
for w in "${WAVES[@]}"; do
  for item in $w; do one "$item" & done
  wait
done
grep -h -E "\"best_epoch\"|\"dev_eswlaw\"|\"minutes\"" $OUT/logs/*.log || true
echo done
