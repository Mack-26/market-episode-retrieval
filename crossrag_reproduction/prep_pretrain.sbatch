#!/bin/bash

# Builds Cross-RAG's pretraining data: downloads TS-RAG's pretraining pairs and retrieval
# database (~21 GB, into scratch), then runs prep_pretrain.py to attach each example's
# 20 nearest neighbors. Only needs to run once; pretrain.sbatch reads the result.
#
#   cd CROSSRAG-repo && sbatch prep_pretrain.sbatch
#
# if it runs out of time, submit it again since downloads and finished files get skipped

#SBATCH --job-name=crossrag-prep
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/CROSSRAG-repo/logs/%x-%j.out

set -euo pipefail


# ------------------------------------------------------------------
# settings
# ------------------------------------------------------------------

REPO=$HOME/CROSSRAG-repo
DATA=${DATA:-/scratch/si650f26_class_root/si650f26_class/$USER/crossrag}

module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate

export HF_HOME=$DATA/hf_cache


# ------------------------------------------------------------------
# data: TS-RAG's pretraining pairs + retrieval database
# ------------------------------------------------------------------

python - <<EOF
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download("nkh/TS-RAG-Data", repo_type="dataset", allow_patterns="pretrain_pairs_ctx512/*",
                  local_dir="$DATA/datasets/pretrain")

# same place cross-rag's pretrain script looks for it, so that script won't download it again
hf_hub_download("nkh/TS-RAG-Data", "retrieval_database_512.parquet", repo_type="dataset",
                local_dir="$DATA/retrieval_database")
EOF

df -h $DATA


# ------------------------------------------------------------------
# nearest neighbors
# ------------------------------------------------------------------

cd $REPO
nvidia-smi --query-gpu=name,memory.total --format=csv

python prep_pretrain.py \
    --pretrain_dir $DATA/datasets/pretrain/pretrain_pairs_ctx512 \
    --database $DATA/retrieval_database/retrieval_database_512.parquet \
    --out_dir $DATA/datasets/pretrain/pretrain_pairs_ctx512_X_space
