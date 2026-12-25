#!/bin/bash
# Phase-3 test pass (scored once). Everything is fixed by runs/round9/phase3_frozen.json; nothing is tuned here.
#   0) guards: the frozen file's sha256, the code snapshot's md5 list, and no finished final3 run
#   1) rescore the 36 learned runs (the 7 frozen families + the 5 label-set aware picks) with train.py --score-from
#      --final-dir: each checks its stored val scores first, then writes runs/final3/runs/<run>/{scores.parquet
#      (val + test label pools), scores_estest3.parquet (E19 test ES pool), run.json}. Original run folders are only read.
#   2) phase3_final.py curves + tables on the test label pool (primary) and the E19 test ES pool (secondary)
#   3) p3_labels.py --split test (label sets, grade shift, nDCG@10 with the frozen picks)
#   4) small copies of the tables to ~/learned_retriever/final_phase3/
# Never reads runs/final/ or runs/final2/ results; from runs/final/es_pool_test it reads only the pool pairs and the
# baseline score inputs. A step whose output exists is skipped (so a crash can resume), nothing is overwritten.
# Usage: I_AM_ALLOWED_TO_SCORE_TEST=yes sbatch run_p3_test.sbatch
#SBATCH --job-name=lr-p3-test
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/final3/logs/%x-%j.out

set -euo pipefail
[ "${I_AM_ALLOWED_TO_SCORE_TEST:-no}" = "yes" ] || { echo "the phase-3 test run is gated" >&2; exit 1; }
module load python/3.9.12
R=~/learned_retriever/runs
C=$R/round9/code_p3
F3=$R/final3
HOMEOUT=~/learned_retriever/final_phase3
SPY=~/SI650_intraday_retrieval/.venv/bin/python
TPY=~/TS-RAG-repo/.venv/bin/python
ESP=$R/final/es_pool_test/processed/labels/q12_h12/labels.parquet
[ ! -e $F3/phase3_summary.csv ] || { echo "$F3 already holds a finished phase-3 test run" >&2; exit 1; }
(cd $R/round9 && sha256sum -c phase3_frozen.json.sha256)
(cd $C && md5sum -c $R/round9/code_p3.md5)
mkdir -p $F3/runs $F3/logs $HOMEOUT
echo "== rescore $(date)"
rescore() {
  SRC=$1
  FD=$F3/runs/$(basename $SRC)
  [ -e $FD/scores_estest3.parquet ] && { echo "skip $SRC"; return 0; }
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $TPY $C/train.py ~/SI650_intraday_retrieval $F3/unused --exp all --score-from $SRC \
    --final-dir $FD --extra-pool $ESP --score-name scores_estest3.parquet > $F3/logs/rescore_$(basename $SRC).log 2>&1 \
    || { echo "rescore $SRC FAILED"; return 1; }
}
export -f rescore
export F3 C TPY ESP
for f in round4/r4_symctx_orglv_original round6/r6_std_law_original round2/r2_es_obs_original \
         round9/e37/r9_es_raw_original round9/e37/r9_es_resc_original round1/r1_prior_original round1/r1_prior_scalefree \
         round2/r2_resid_lam_original round2/r2_resid_sm_scalefree round1/r1_fa_original round1/r1_fa_scalefree \
         round1/r1_fa_noctx_original; do
  for s in 0 1 2; do echo $R/${f}_s$s; done
done | xargs -P 3 -I{} bash -c 'rescore {}'
n=$(ls $F3/runs/*/scores_estest3.parquet | wc -l)
[ "$n" = 36 ] || { echo "only $n of 36 runs rescored" >&2; exit 1; }
grep -h "rescoring check" $F3/logs/rescore_*.log > $F3/logs/rescore_checks.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $C
echo "== curves test $(date)"
[ -e $F3/curves_test/fhs.npz ] || $SPY phase3_final.py curves $F3/curves_test --pool test --procs 8
echo "== curves estest $(date)"
[ -e $F3/curves_estest/fhs.npz ] || $SPY phase3_final.py curves $F3/curves_estest --pool estest --procs 8
echo "== tables $(date)"
[ -e $F3/tables_test/p3_tables.md ] || $SPY phase3_final.py tables $F3/curves_test $F3/tables_test > $F3/logs/tables_test.log
[ -e $F3/tables_estest/p3_tables.md ] || $SPY phase3_final.py tables $F3/curves_estest $F3/tables_estest > $F3/logs/tables_estest.log
echo "== labels $(date)"
[ -e $F3/labels_test/p3_label_tables.md ] || $TPY p3_labels.py --split test $F3/curves_test $F3/labels_test > $F3/logs/labels_test.log 2>&1
cp $F3/tables_test/p3_summary.csv $F3/phase3_summary.csv
for d in tables_test tables_estest labels_test; do
  mkdir -p $HOMEOUT/$d
  cp $F3/$d/*.md $F3/$d/*.csv $HOMEOUT/$d/ 2>/dev/null || true
  [ -e $F3/$d/p3_tests.json ] && cp $F3/$d/p3_tests.json $HOMEOUT/$d/ || true
done
cp $F3/labels_test/p3_label_checks.json $F3/logs/rescore_checks.txt $HOMEOUT/
cp $R/round9/phase3_frozen.json $HOMEOUT/
(cd $F3 && find . -name "*.md" -o -name "*.csv" -o -name "*.json" -o -name "*.npz" | sort | xargs sha256sum > $HOMEOUT/sha256_test_outputs.txt)
du -sh $F3 $HOMEOUT
echo done $(date)
