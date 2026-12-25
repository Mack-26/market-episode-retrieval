#!/bin/bash
# Phase-2 test run (E32 prepared in round 7; NOT run in round 7). Scores the frozen phase-2 finalists once on the
# test ES pool. Writes only under runs/final2/; never reads or writes runs/final/ results or E19 outputs.
#   1) the online level for test rows (history = train + val + test sessions strictly before each query's session,
#      the frozen half-life 20), 2) rescore the 9 learned runs on the test ES pool into runs/final2/<run>/ with
#      train.py --score-from --final-dir (it checks the stored val scores first), 3) phase2_final.py on the test pool.
# Usage, only after the round-7 review allows it:  I_AM_ALLOWED_TO_SCORE_TEST=yes sbatch run_r7_test.sbatch
#SBATCH --job-name=lr-p2-test
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=05:00:00
#SBATCH --output=/home/%u/learned_retriever/runs/final2/logs/%x-%j.out

set -euo pipefail
[ "${I_AM_ALLOWED_TO_SCORE_TEST:-no}" = "yes" ] || { echo "the phase-2 test run is gated" >&2; exit 1; }
module load python/3.9.12
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
R=~/learned_retriever/runs
C=$R/round7/code
F2=$R/final2
PY=~/TS-RAG-repo/.venv/bin/python
TPOOL=$R/final/es_pool_test   # the E19 test ES pool (its query/candidate pairs only; no E19 result is read)
# one shot only: stop before anything is rescored if a finished test run is already there
[ ! -e $F2/phase2_test/phase2_summary.csv ] || { echo "$F2/phase2_test already holds results" >&2; exit 1; }
[ ! -e $F2/refs_test/refs_summary.csv ] || { echo "$F2/refs_test already holds results" >&2; exit 1; }
mkdir -p $F2/logs $F2/runs
sha256sum -c $R/round7/phase2_frozen.sha256
$PY $C/vol_online.py ~/SI650_intraday_retrieval $R/round5/volfc $F2/volfc_ol --splits train val test --hl 20 \
    --metric-split test > $F2/logs/vol_online.log 2>&1
for RUN in round4/r4_symctx_orglv_original round5/r5_lv_vf_original round3/r3_symctx_slow_scalefree; do
  for s in 0 1 2; do
    SRC=$R/${RUN}_s$s
    FD=$F2/runs/$(basename $SRC)
    mkdir -p $FD
    $PY $C/train.py ~/SI650_intraday_retrieval $F2 --exp all --score-from $SRC --final-dir $FD \
        --extra-pool $TPOOL/processed/labels/q12_h12/labels.parquet --score-name scores_estest2.parquet \
        > $F2/logs/rescore_$(basename $SRC).log 2>&1
  done
done
$PY $C/phase2_final.py ~/SI650_intraday_retrieval --frozen $R/round7/phase2_frozen.json --pool $TPOOL \
    --score-name scores_estest2.parquet --runs-dirs $F2/runs --extra-vol $F2/volfc_ol/volfc_ol.parquet \
    --split test --out $F2/phase2_test > $F2/logs/phase2_test.log 2>&1
# reference rows (TS-RAG, Cross-RAG, BM25, Vol-match at the frozen P7 / P5 configs), direction and law vol IC;
# settings copied from the frozen file, nothing tuned (checked on val2 and E11-B first)
$PY $C/p2_refs.py ~/SI650_intraday_retrieval --frozen $R/round7/phase2_frozen.json --pool $TPOOL --split test \
    --p2-dir $F2/phase2_test --score-name scores_estest2.parquet --runs-dirs $F2/runs \
    --extra-vol $F2/volfc_ol/volfc_ol.parquet --out $F2/refs_test > $F2/logs/refs_test.log 2>&1
echo done
