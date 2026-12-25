#!/bin/bash
# Round 5 smoke tests of the new train.py flags (1 epoch, 30 steps): stdpath + vol-feats + rescale, sign, and the
# unchanged logvol path. Usage: sbatch run_r5_smoke.sbatch
#SBATCH --job-name=lr-r5-smoke
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -euo pipefail
module load python/3.9.12
R=~/learned_retriever/runs
S=$R/round5/smoke
PY=~/TS-RAG-repo/.venv/bin/python
VF="--vol-feats $R/round5/volfc/volfc.parquet"
C="--labels original --exp all --model sym --ctx --early-stop dev --list-size 500 --steps 30 --epochs 1 --patience 1"
$PY ~/learned_retriever/train.py ~/SI650_intraday_retrieval $S --name sm_std $C $VF --aux-labels stdpath --aux-only --sel-metric es --rescale-members
$PY ~/learned_retriever/train.py ~/SI650_intraday_retrieval $S --name sm_sign $C --aux-labels sign --sel-metric es
$PY ~/learned_retriever/train.py ~/SI650_intraday_retrieval $S --name sm_orglv_vf $C $VF --aux-labels logvol --sel-metric es
