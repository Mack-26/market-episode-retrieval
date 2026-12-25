#!/bin/bash
# Round 6 (E25): whole-law scoring on the E11 pool, one array task per parametric law or retriever X.
# Usage: sbatch --array=0-16%6 run_r6_law.sbatch      (EXTRA_X="r6_std_law [original]" adds task 17)
#SBATCH --job-name=lr-r6-law
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=05:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
module load python/3.9.12
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
OUT=${OUT:-$R/round6/e25}
DISTS=(replica gauss t3 t4 t6 t10 mix0.1 mix0.2 mix0.3)
XS=("r4_symctx_orglv [original]" "r4_symctx_lv [original]" "r5_lv_vf [original]" "r5_orglv_vf [original]"
    "r3_symctx_slow [scalefree]" BM25 Vol-match FHS "r6_std_law [original]")
i=${SLURM_ARRAY_TASK_ID}
cd ~/learned_retriever
PY=~/TS-RAG-repo/.venv/bin/python
COMMON="$HOME/SI650_intraday_retrieval $P/processed $P/baselines $R/round5/volfc $OUT"
if [ "$i" -lt ${#DISTS[@]} ]; then
  $PY law_eval.py $COMMON --part param --dists ${DISTS[$i]}
else
  X=${XS[$((i - ${#DISTS[@]}))]}
  FLAGS=""
  [ "$X" = "r3_symctx_slow [scalefree]" ] && FLAGS="--e22-frozen --param-tuning $R/round5/param/param_predvol_tuning.json"
  # shellcheck disable=SC2086
  $PY law_eval.py $COMMON --part retr --x "$X" --runs-dirs $R/round3 $R/round4 $R/round5 $R/round6 $FLAGS
fi
