#!/bin/bash
# Round 6 (E25), parallel version: the account allows only 2 running jobs, so one job runs several law_eval.py
# processes side by side. Usage:
#   MODE=param DISTS="t4 t6 t10 mix0.1 mix0.2 mix0.3" sbatch run_r6_law_par.sbatch
#   MODE=retr sbatch run_r6_law_par.sbatch         (XS_SET=e28 for r6_std_law only)
#SBATCH --job-name=lr-r6-lawp
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -uo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
OUT=${OUT:-$R/round6/e25}
cd ~/learned_retriever
PY=~/TS-RAG-repo/.venv/bin/python
COMMON="$HOME/SI650_intraday_retrieval $P/processed $P/baselines $R/round5/volfc $OUT"
mkdir -p ~/learned_retriever/logs/r6
if [ "$MODE" = param ]; then
  for D in $DISTS; do
    $PY law_eval.py $COMMON --part param --dists $D > ~/learned_retriever/logs/r6/law_param_$D.log 2>&1 &
  done
else
  if [ "${XS_SET:-e25}" = e28 ]; then
    XS=("r6_std_law [original]")
  else
    XS=("r4_symctx_orglv [original]" "r4_symctx_lv [original]" "r5_lv_vf [original]" "r5_orglv_vf [original]"
        "r3_symctx_slow [scalefree]" BM25 Vol-match FHS)
  fi
  for X in "${XS[@]}"; do
    FLAGS=""
    [ "$X" = "r3_symctx_slow [scalefree]" ] && FLAGS="--e22-frozen --param-tuning $R/round5/param/param_predvol_tuning.json"
    T=$(echo "$X" | tr -d '[]' | tr ' ' '_')
    # shellcheck disable=SC2086
    $PY law_eval.py $COMMON --part retr --x "$X" --runs-dirs $R/round3 $R/round4 $R/round5 $R/round6 $FLAGS \
        > ~/learned_retriever/logs/r6/law_retr_$T.log 2>&1 &
  done
fi
if [ -n "${WITH_M1:-}" ]; then
  # E24 M1 (HistGB direction classifier) rides along in the same job
  $PY direction_eval.py $HOME/SI650_intraday_retrieval $P/processed $R/round5/volfc $R/round6/e24 --part m1 \
      > ~/learned_retriever/logs/r6/e24_m1.log 2>&1 &
fi
if [ -n "${WITH_CHK:-}" ]; then
  $PY $R/round6/scratch/chk2.py > ~/learned_retriever/logs/r6/chk2.log 2>&1 &
fi
wait
echo "all done"; grep -l -i -E "error|Traceback" ~/learned_retriever/logs/r6/law_*.log || true
