#!/bin/bash
# Reranker data, stage 1 (CPU). Task 0: LambdaMART fit pool (8,000 queries, Oct-Dec 2024). Task 1: cross-encoder
# training pool (20,000 queries, train sessions <= 2024-09-30). Each task: build the graded pool (rr_pools.py), BM25
# with the unchanged TS-RAG-repo script, then the frozen bi-encoder (r4_symctx_orglv seed 0) rescored on the pool.
# Task 0 also checks that rr_pools' grading reproduces the stored grades of the official train pool exactly.
# Usage: sbatch --array=0-1 run_rr_stage1.sbatch
#SBATCH --job-name=rr-stage1
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%A_%a.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
O=$R/rr
NAMES=(fit ce)
N=${NAMES[$SLURM_ARRAY_TASK_ID]}
P=$O/$N
cd ~/learned_retriever
if [ ! -e $P/processed/labels/q12_h12/labels.parquet ]; then
  if [ $N = fit ]; then
    $PY rr_pools.py ~/SI650_intraday_retrieval $O --name fit --date-from 2024-10-02 --date-to 2024-12-31 --n 8000 --seed 660
  else
    $PY rr_pools.py ~/SI650_intraday_retrieval $O --name ce --date-to 2024-09-30 --n 20000 --seed 662
  fi
fi
if [ $N = fit ]; then
$PY - <<'EOF'
# grading check: regrade the official train-pool pairs with rr_pools' rule and compare with the stored grades
import json, numpy as np, pandas as pd
from pathlib import Path
proc = Path.home() / "SI650_intraday_retrieval/data/processed"
ep = pd.read_parquet(proc / "episodes/q12_h12/episodes.parquet", columns=["episode_id", "row"]).sort_values("row")
Y = pd.read_parquet(proc / "episodes/q12_h12/targets.parquet").filter(like="fut_cum_ret_h").to_numpy(np.float64)
rms = np.sqrt((Y ** 2).mean(1)); U = np.where(rms[:, None] > 0, Y / np.where(rms > 0, rms, 1)[:, None], 0.0)
row = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
for sub, M in (("q12_h12", Y), ("q12_h12_scalefree", U)):
    lab = pd.read_parquet(proc / "labels" / sub / "labels.parquet")
    lab = lab[lab.query_split == "train"]
    t = json.loads((proc / "labels" / sub / "label_config.json").read_text())["grade_thresholds"]
    d = np.sqrt(((M[row[lab.query_id].to_numpy()] - M[row[lab.candidate_id].to_numpy()]) ** 2).mean(1))
    g = np.select([d <= t["grade3_max_distance"], d <= t["grade2_max_distance"], d <= t["grade1_max_distance"]], [3, 2, 1], 0)
    print(sub, "grade mismatches", int((g != lab.grade.to_numpy()).sum()), "of", len(lab), flush=True)
    assert (g == lab.grade.to_numpy()).all()
EOF
fi
[ -e $P/baselines/scores_bm25.parquet ] || \
  $PY ~/TS-RAG-repo/bm25_episode_retrieval.py ~/SI650_intraday_retrieval $P/baselines --processed-dir $P/processed
module load python/3.9.12
RUN=$R/round4/r4_symctx_orglv_original_s0
[ -e $RUN/scores_rr_$N.parquet ] || \
  ~/TS-RAG-repo/.venv/bin/python train.py ~/SI650_intraday_retrieval $R/round4 --exp all --score-from $RUN \
      --extra-pool $P/processed/labels/q12_h12/labels.parquet --extra-split train --score-name scores_rr_$N.parquet
ls -la $P/baselines $RUN/scores_rr_$N.parquet
