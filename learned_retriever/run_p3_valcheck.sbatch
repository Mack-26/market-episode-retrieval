#!/bin/bash
# Phase-3 final, val checks before the one test pass (val only; nothing under runs/final*, final*, sealed/ is read).
#   1) phase3_final.py curves on the val label pool, compared with the stored round-8/9 curves and r9 table rows
#   2) the same tables code on val-B (with FHS) and on es_pool_val2 (FHS + references)
#   3) p3_labels.py --split val: reproduces the e35 / e38 label files and e38_blind (val-B)
# Runs from the code snapshot runs/round9/code_p3 (the test job checks the same md5s).
#SBATCH --job-name=lr-p3-val
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/round9/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=~/learned_retriever/runs
C=$R/round9/code_p3
O=$R/round9/p3_valcheck
SPY=~/SI650_intraday_retrieval/.venv/bin/python
TPY=~/TS-RAG-repo/.venv/bin/python
NQ=${NQ:+--nq $NQ}
mkdir -p $O
cd $C
for s in ${STEP:-val check tabval val2 labels}; do
  echo "== $s $(date)"
  case $s in
    val)    $SPY phase3_final.py curves $O/curves_val --pool val --procs 8 $NQ ;;
    check)  $SPY phase3_final.py check $O/curves_val $O/check ;;
    tabval) $SPY phase3_final.py tables $O/curves_val $O/tables_valB --valB > $O/tables_valB.log ;;
    val2)   $SPY phase3_final.py curves $O/curves_val2 --pool val2 --procs 8 $NQ
            $SPY phase3_final.py tables $O/curves_val2 $O/tables_val2 > $O/tables_val2.log ;;
    labels) $TPY p3_labels.py --split val $O/curves_val $O/labels_val > $O/labels_val.log 2>&1 ;;
  esac
done
echo done
