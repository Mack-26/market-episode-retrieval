#!/bin/bash
# TS-RAG plug-in test (tsrag_plugin.py): same model, swapped retrieval. Val only unless SPLIT=test
# (which also needs I_AM_ALLOWED_TO_SCORE_TEST=yes). A short smoke run goes first so errors fail fast.
# Usage: sbatch run_plugin.sbatch      or      SPLIT=test I_AM_ALLOWED_TO_SCORE_TEST=yes sbatch run_plugin.sbatch
#SBATCH --job-name=tsrag-plugin
#SBATCH --account=jjcorso0
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
SPLIT=${SPLIT:-val}
REPO=$HOME/TS-RAG-repo
CACHE=$REPO/stocks_cache
OUT=$REPO/results_plugin
WORK=${TMPDIR:-/tmp}/tsrag_plugin_$SLURM_JOB_ID
CSV=stocks_retrieve_stocks_512_only_self_train_None.csv
PKL=stocks_5minutes_512.pkl

module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate
export PYTHONPATH=$WORK/TS-RAG
export HF_HOME=$WORK/hf_cache WANDB_MODE=disabled WANDB_DIR=$WORK MPLCONFIGDIR=$WORK/mpl

mkdir -p $WORK/datasets/stocks $WORK/retrieval_database $OUT
rsync -a --exclude checkpoints --exclude results $REPO/TS-RAG/ $WORK/TS-RAG/
ln -s $REPO/TS-RAG/checkpoints $WORK/TS-RAG/checkpoints
cp $REPO/datasets/stocks/borders.json $WORK/datasets/stocks/
gunzip -c $CACHE/$CSV.gz > $WORK/datasets/stocks/$CSV
cp $CACHE/$PKL $WORK/retrieval_database/
cd $WORK/TS-RAG
nvidia-smi --query-gpu=name,memory.total --format=csv

python $REPO/tsrag_plugin.py --split $SPLIT --out $WORK/smoke --max_windows 200
python $REPO/tsrag_plugin.py --split $SPLIT --out $OUT
rm -rf $WORK
