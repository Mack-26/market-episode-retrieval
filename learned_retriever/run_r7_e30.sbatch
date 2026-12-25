#!/bin/bash
# Round 7 (E30): score the learned finalists on es_pool_val2 without touching the E11 score files.
# 1) sha256 of every E11 scores_esval.parquet, 2) rescore r4_symctx_orglv s0 on E11 into scores_esval_check.parquet
# and compare it with the stored file, 3) rescore 9 runs on es_pool_val2 into scores_esval2.parquet, 4) sha256 again.
# No ES / CRPS is computed here. Usage: sbatch run_r7_e30.sbatch
#SBATCH --job-name=lr-r7-e30
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round7/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
R=~/learned_retriever/runs
L=$R/round7/logs
PY=~/TS-RAG-repo/.venv/bin/python
# home is full, so the round-7 code lives on scratch
TR=~/learned_retriever/runs/round7/code/train.py
E11=$R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet
V2=$R/round5/es_pool_val2/processed/labels/q12_h12/labels.parquet
RUNS=""
for s in 0 1 2; do
  RUNS="$RUNS $R/round4/r4_symctx_orglv_original_s$s $R/round5/r5_lv_vf_original_s$s $R/round3/r3_symctx_slow_scalefree_s$s"
done
for d in $RUNS; do sha256sum "$d/scores_esval.parquet"; done > $L/e30_sha_before.txt
cat $L/e30_sha_before.txt

C=$R/round4/r4_symctx_orglv_original_s0
if [ ! -f $C/scores_esval_check.parquet ]; then
  $PY $TR ~/SI650_intraday_retrieval $R/round7 --exp all --score-from $C --extra-pool $E11 \
      --score-name scores_esval_check.parquet > $L/e30_check.log 2>&1
fi
$PY - <<EOF | tee $L/e30_check_cmp.txt
import numpy as np, pandas as pd
a = pd.read_parquet("$C/scores_esval.parquet")
b = pd.read_parquet("$C/scores_esval_check.parquet")
m = a.merge(b, on=["query_id", "candidate_id"], how="outer", validate="1:1", suffixes=("_stored", "_new"))
assert len(m) == len(a) == len(b) and m.notna().all().all()
d = np.abs(m.score_stored - m.score_new)
rel = float(d.max() / np.abs(m.score_stored).max())
print(f"pairs {len(m)}  max abs diff {d.max():.3e}  max rel diff {rel:.3e}")
assert rel < 1e-6, "check failed"
print("CHECK PASSED")
EOF

# 9 rescorings, 3 at a time
i=0
for d in $RUNS; do
  b=$(basename $(dirname $d))_$(basename $d)
  $PY $TR ~/SI650_intraday_retrieval $R/round7 --exp all --score-from $d --extra-pool $V2 \
      --score-name scores_esval2.parquet > $L/e30_$b.log 2>&1 &
  i=$((i + 1))
  if [ $((i % 3)) = 0 ]; then wait; fi
done
wait
for d in $RUNS; do sha256sum "$d/scores_esval.parquet"; done > $L/e30_sha_after.txt
diff $L/e30_sha_before.txt $L/e30_sha_after.txt && echo "E11 FILES UNCHANGED"
ls -l $(for d in $RUNS; do echo $d/scores_esval2.parquet; done)
grep -h "rescoring check\|wrote" $L/e30_*.log
