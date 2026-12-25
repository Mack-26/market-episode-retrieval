#!/bin/bash
# Round 6: E26 (stacking) and E27 (weighted laws, one process per X), after E25 wrote bar_law.json.
# A smoke run of E27 (200 queries) and a brute-force check go first; the full runs start only if they pass.
#SBATCH --job-name=lr-r6-e27
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=08:00:00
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
$PY weighted_eval.py $COMMON $R/round6/e27_smoke --part score --x BM25 --max-queries 200 > $L/e27_smoke.log 2>&1 || { echo smoke failed; exit 1; }
$PY $R/round6/scratch/chk3.py > $L/chk3.log 2>&1 || { echo check failed; exit 1; }
cat $L/chk3.log
$PY stack_eval.py $COMMON $R/round6/e26 --runs-dirs $DIRS > $L/e26.log 2>&1 &
for X in "r4_symctx_orglv [original]" "r5_lv_vf [original]" "r5_std [original]" "r3_symctx_slow [scalefree]" BM25 \
         "r6_std_law [original]" FHS; do
  T=$(echo "$X" | tr -d '[]' | tr ' ' '_')
  $PY weighted_eval.py $COMMON $R/round6/e27 --part score --x "$X" --runs-dirs $DIRS > $L/e27_$T.log 2>&1 &
done
wait
$PY weighted_eval.py $COMMON $R/round6/e27 --part tables > $L/e27_tables.log 2>&1
echo done
