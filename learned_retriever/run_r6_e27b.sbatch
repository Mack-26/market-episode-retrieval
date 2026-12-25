#!/bin/bash
# Round 6 (E27) scoring, one process per (X, seed). Usage: PART=1|2 sbatch run_r6_e27b.sbatch
#SBATCH --job-name=lr-r6-e27b
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -uo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
cd ~/learned_retriever
PY=~/TS-RAG-repo/.venv/bin/python
COMMON="$HOME/SI650_intraday_retrieval $P/processed $P/baselines $R/round5/volfc $R/round6/e25"
DIRS="$R/round3 $R/round4 $R/round5 $R/round6"
L=~/learned_retriever/logs/r6
if [ "$PART" = 1 ]; then
  JOBS=("r4_symctx_orglv [original]:0" "r4_symctx_orglv [original]:1" "r4_symctx_orglv [original]:2"
        "r5_lv_vf [original]:0" "r5_lv_vf [original]:1" "r5_lv_vf [original]:2" "BM25:0" "r5_std [original]:0")
else
  JOBS=("r5_std [original]:1" "r5_std [original]:2" "r3_symctx_slow [scalefree]:0" "r3_symctx_slow [scalefree]:1"
        "r3_symctx_slow [scalefree]:2" "r6_std_law [original]:0" "r6_std_law [original]:1" "r6_std_law [original]:2")
fi
for J in "${JOBS[@]}"; do
  X=${J%:*}; S=${J##*:}
  T=$(echo "$X" | tr -d '[]' | tr ' ' '_')
  $PY weighted_eval.py $COMMON $R/round6/e27 --part score --x "$X" --seeds $S --runs-dirs $DIRS > $L/e27b_${T}_s$S.log 2>&1 &
done
wait
echo done
