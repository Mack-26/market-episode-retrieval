#!/bin/bash
# Round 5 (E22/E23): retrieval x volatility hybrids on the E11 pool, one array task per retriever X.
# Usage: GSHAPE=flat VM=predvol sbatch --array=0-6%6 run_r5_hybrid.sbatch
#        (E23: SET=e23 sbatch --array=0-3%6 run_r5_hybrid.sbatch)
#SBATCH --job-name=lr-r5-hyb
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
module load python/3.9.12
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
VM=${VM:-predvol}
if [ "${SET:-e22}" = e23 ]; then
  XS=("r5_orglv_vf [original]" "r5_lv_vf [original]" "r5_std [original]" "r5_std_slow [original]")
  DIRS="$R/round5"
  OUT=$R/round5/hybrid_e23
else
  XS=("r4_symctx_orglv [original]" "r4_symctx_lv [original]" "r1_symctx [original]" "r3_symctx_slow [scalefree]" BM25 Vol-match FHS)
  DIRS="$R/round1 $R/round3 $R/round4"
  OUT=$R/round5/hybrid
fi
X=${XS[$SLURM_ARRAY_TASK_ID]}
cd ~/learned_retriever
# shellcheck disable=SC2086
~/TS-RAG-repo/.venv/bin/python hybrid_eval.py ~/SI650_intraday_retrieval $P/processed $P/baselines $R/round5/volfc \
    $R/round5/param/param_${VM}_tuning.json $OUT --x "$X" --runs-dirs $DIRS --vol-model $VM --gauss-shape ${GSHAPE:-flat} --ns ${NS:-50 100}
