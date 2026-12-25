#!/bin/bash
# Round 9 CPU steps (val only). STEP picks what runs; NQ limits queries for a smoke test.
#   STEP=e36   setlevel_r9.py e36 -> runs/round9/e36
#   STEP=e37   setlevel_r9.py e37 on runs/round9/e37 -> runs/round9/e37/curves
#   STEP=tab   r9_tables.py (E36 + E37 tables, val-A tuning, val-B claims)
#   STEP=e38   e38_labels.py
#   STEP=rescore  score the old learned bases on es_pool_val2 (CPU torch) into scores_val2_r9.parquet
#   STEP=spec  e39_val2.py spec (which entries val2 needs)
#   STEP=val2  setlevel_r9.py val2 with runs/round9/e39/val2_spec.json, then e39_val2.py tables
#SBATCH --job-name=lr-r9-cpu
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round9/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=~/learned_retriever/runs
O=$R/round9
C=$O/code
SPY=~/SI650_intraday_retrieval/.venv/bin/python
TPY=~/TS-RAG-repo/.venv/bin/python
NQ=${NQ:+--nq $NQ}
OUTD=${OUTD:-}
cd $C
for s in ${STEP}; do
  echo "== $s $(date)"
  case $s in
    e36)  $SPY setlevel_r9.py e36 ${OUTD:-$O/e36} --procs 8 $NQ ;;
    e37)  $SPY setlevel_r9.py e37 ${OUTD:-$O/e37/curves} --runs $O/e37 --procs 8 $NQ ;;
    tab)  $SPY r9_tables.py $R/round8/e34 $O/e36 $O/e37/curves $O/e36 ;;
    e38)  $TPY e38_labels.py $R/round8/e34 $O/e36 $O/e37/curves $R/round8/e35 $O/e38 ;;
    rescore)
      mkdir -p $O/e39/rescore_logs
      V2=$R/round5/es_pool_val2/processed/labels/q12_h12/labels.parquet
      for d in $R/round4/r4_symctx_orglv_original_s? $R/round6/r6_std_law_original_s? $R/round3/r3_ples_symctx_original_s? \
               $R/round2/r2_es_top10_original_s? $R/round2/r2_es_original_s? $R/round2/r2_es_obs_original_s?; do
        [ -f $d/scores_val2_r9.parquet ] && continue
        $TPY train.py ~/SI650_intraday_retrieval $O/unused --exp all --score-from $d --extra-pool $V2 \
          --score-name scores_val2_r9.parquet > $O/e39/rescore_logs/$(basename $d).log 2>&1 || echo "rescore $d FAILED"
      done
      ls $R/round*/r*_original_s?/scores_val2_r9.parquet | wc -l ;;
    spec) $SPY e39_val2.py spec $O ;;
    val2) $SPY setlevel_r9.py val2 ${OUTD:-$O/e39/curves} --spec $O/e39/val2_spec.json --procs 8 $NQ
          $SPY e39_val2.py tables $O ;;
  esac
done
echo done
