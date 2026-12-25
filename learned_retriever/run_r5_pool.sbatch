#!/bin/bash
# Round 5 (E21): fresh val confirmation pool es_pool_val2 (rng 656/657, E11 queries and the labelled val queries
# left out), then BM25 on it with the unchanged TS-RAG-repo script. Nothing else is scored on this pool before round 7.
# Usage: sbatch run_r5_pool.sbatch
#SBATCH --job-name=lr-r5-pool
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
PY=~/SI650_intraday_retrieval/.venv/bin/python
R=~/learned_retriever/runs
P=$R/round5/es_pool_val2
mkdir -p $P
cd ~/learned_retriever
# the E11 query ids, one per line
$PY -c "
import pandas as pd
ids = pd.read_parquet('$R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet', columns=['query_id']).query_id.unique()
open('$P/exclude_e11_ids.txt', 'w').write('\n'.join(sorted(ids)) + '\n')
print('E11 ids', len(ids))
"
$PY make_es_pool.py ~/SI650_intraday_retrieval $P --split val --query-seed 656 --cand-seed 657 \
    --exclude $P/exclude_e11_ids.txt
# overlap checks against E11 and the labelled val queries
$PY -c "
import pandas as pd
new = set(pd.read_parquet('$P/processed/labels/q12_h12/labels.parquet', columns=['query_id']).query_id.unique())
e11 = set(pd.read_parquet('$R/round3/es_pool_val/processed/labels/q12_h12/labels.parquet', columns=['query_id']).query_id.unique())
lab = pd.read_parquet('/home/$USER/SI650_intraday_retrieval/data/processed/labels/q12_h12/labels.parquet', columns=['query_id', 'query_split'])
labv = set(lab.query_id[lab.query_split == 'val'].unique())
print('new queries', len(new), 'overlap E11', len(new & e11), 'overlap labelled val', len(new & labv))
assert len(new) == 8000 and not (new & e11) and not (new & labv)
"
time $PY ~/TS-RAG-repo/bm25_episode_retrieval.py ~/SI650_intraday_retrieval $P/baselines --processed-dir $P/processed
