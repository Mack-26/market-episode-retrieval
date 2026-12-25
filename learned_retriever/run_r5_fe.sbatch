#!/bin/bash
# Round 5: forecast_eval on the E11 pool for the phase-1 retrievers and every baseline, herd N in {10,50,100,200},
# with iid and session-date-clustered CIs (2,000 resamples). Task 4 is the regression check of the defaults
# (A, N=50, no new flags: the pick must give +0.0597 / +0.0678). Tasks 5-6: round-4 B comparisons with clustering.
# Usage: sbatch --array=0-6%6 run_r5_fe.sbatch
#SBATCH --job-name=lr-r5-fe
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
P=$R/round3/es_pool_val
OUT=${OUT:-$R/round5/fe}
SUBS=(all all all all A B B)
NS=(10 50 100 200 50 50 100)
FL=("--cluster --n-boot 2000" "--cluster --n-boot 2000" "--cluster --n-boot 2000" "--cluster --n-boot 2000" "" "--cluster --n-boot 2000" "--cluster --n-boot 2000")
i=$SLURM_ARRAY_TASK_ID
mkdir -p "$OUT"
cd ~/learned_retriever
# shellcheck disable=SC2086
$PY forecast_eval.py ~/SI650_intraday_retrieval $P/baselines $R/round1 $R/round3 $R/round4 ${EXTRA_DIRS:-} --pool esval \
    --pool-dir $P/processed --subset "${SUBS[$i]}" --herd "${NS[$i]}" \
    --only-models "r4_symctx_orglv [original]" "r4_symctx_lv [original]" "r1_symctx [original]" "r3_symctx_slow [scalefree]" ${MODELS_EXTRA:-} \
    --extra-bases "r4_symctx_orglv [original]" ${FL[$i]} --out "$OUT" > "$OUT/log_${SUBS[$i]}_h${NS[$i]}.txt"
