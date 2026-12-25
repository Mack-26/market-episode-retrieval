#!/bin/bash
# Round 9 (E37): ES-loss retrievers with vol-forecast inputs, epoch picked on the dev value of the loss (eswlaw).
# Three variants, seeds 0-2, one after another (the GPU runs one process at a time):
#   r9_es_raw    raw members
#   r9_es_resc   --es-rescale-loss (members y_c * sigma_q / sigma_c)
#   r9_es_era    raw members, training queries from 2024-01-01 on
# Then (MODE=all, the default) every learned base E36/E39 may need is rescored on es_pool_val2 into
# scores_val2_r9.parquet (--score-from never overwrites an existing file).
# Smoke test: OUT=$R/round9/smoke EP=1 STEPS=20 SEEDS=0 MODE=train sbatch run_r9_e37.sbatch
#SBATCH --job-name=lr-r9-e37
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round9/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
R=~/learned_retriever/runs
CODE=$R/round9/code
OUT=${OUT:-$R/round9/e37}
MODE=${MODE:-all}
PY=~/TS-RAG-repo/.venv/bin/python
V2=$R/round5/es_pool_val2/processed/labels/q12_h12/labels.parquet
EP=${EP:-30}; STEPS=${STEPS:-400}
BASE="--exp all --labels original --model asym --ctx --loss es --sel-metric eswlaw --early-stop dev
      --vol-feats $R/round5/volfc/volfc.parquet --std-col predvol --list-size 500 --steps $STEPS --epochs $EP
      --patience 5 --lr 1e-3 --hidden 256 --dim 64 --extra-pool $V2 --score-name scores_val2_r9.parquet"
mkdir -p $OUT/logs
run_variant() {
  local name=$1; shift
  for SEED in ${SEEDS:-0 1 2}; do
    # shellcheck disable=SC2086
    $PY $CODE/train.py ~/SI650_intraday_retrieval $OUT --name $name --seed $SEED $BASE "$@" \
      > $OUT/logs/${name}_s${SEED}.log 2>&1 || echo "$name seed $SEED FAILED"
  done
}
if [ "$MODE" != "rescore" ]; then
  run_variant r9_es_raw
  run_variant r9_es_resc --es-rescale-loss
  run_variant r9_es_era --train-start 2024-01-01
  grep -h -E "best_epoch|dev_eswlaw\"|val_ndcg10\"|minutes" $OUT/logs/*.log || true
fi
if [ "$MODE" != "train" ]; then
  mkdir -p $R/round9/e39/rescore_logs
  for d in $R/round4/r4_symctx_orglv_original_s? $R/round6/r6_std_law_original_s? $R/round3/r3_ples_symctx_original_s? \
           $R/round2/r2_es_top10_original_s? $R/round2/r2_es_original_s? $R/round2/r2_es_obs_original_s?; do
    [ -f $d/scores_val2_r9.parquet ] && continue
    $PY $CODE/train.py ~/SI650_intraday_retrieval $R/round9/unused --exp all --score-from $d --extra-pool $V2 \
      --score-name scores_val2_r9.parquet > $R/round9/e39/rescore_logs/$(basename $d).log 2>&1 || echo "rescore $d FAILED"
  done
  ls $R/round*/r*_original_s?/scores_val2_r9.parquet | wc -l
fi
echo done
