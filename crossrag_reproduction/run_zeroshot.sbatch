#!/bin/bash
# Zero-shot Cross-RAG on one of the paper's datasets, using the model pretrain.sbatch trained.
# Same arguments as the authors' script/Cross-Rag-zeroshot.sh, but one dataset per job.
#
#   sbatch --export=ALL,DATASET=ETTh1 run_zeroshot.sbatch
#
# datasets: ETTh1 ETTh2 ETTm1 ETTm2 weather exchange_rate electricity
#
# the first run for each dataset also builds cross-rag's retrieval database and neighbor file
# in scratch (*_X_space.pkl, *_retrieve_*.csv), so it's slower; later runs reuse them.
# electricity is far bigger than the rest:
#   sbatch --mem=128G --time=08:00:00 --export=ALL,DATASET=electricity run_zeroshot.sbatch
#   sbatch --export=ALL,DATASET=ETTh1,EVAL=1 run_zeroshot.sbatch   # also run eval_compare.py

#SBATCH --job-name=crossrag-zs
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

DATASET=${DATASET:?set DATASET}
TOP_K=15
MODEL_ID=${MODEL_ID:-pretrain_Chronos_lb512_k15_CrossRAG}   # same name as in pretrain.sbatch

REPO=$HOME/CROSSRAG-repo
DATA=${DATA:-/scratch/si650f26_class_root/si650f26_class/$USER/crossrag}
CKPT=./checkpoints/$MODEL_ID/best.pth

module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate

# zeroshot.py finds the *_X_space.pkl databases through RETRIEVE_SPACE; the model reads the other two
export RETRIEVE_SPACE=X INPUT_LEN=512 LAMBDA=0.7
export HF_HOME=$DATA/hf_cache WANDB_MODE=disabled MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_$SLURM_JOB_ID


# per-dataset settings, copied from their script
case $DATASET in
    ETTm1|ETTm2)               data=ett_m_retrieve;  freq=minute;     subdir=ETT-small ;;
    ETTh1|ETTh2)               data=ett_h_retrieve;  freq=hour;       subdir=ETT-small ;;
    electricity|exchange_rate) data=custom_retrieve; freq=hour;       subdir=$DATASET ;;
    weather)                   data=custom_retrieve; freq=10minutes;  subdir=weather ;;
    *) echo "unknown dataset $DATASET"; exit 1 ;;
esac


cd $REPO/cross-rag

# zeroshot.py only prints a warning for a missing checkpoint and then crashes later, so check here
if [ ! -f $CKPT ]; then
    echo "no checkpoint at cross-rag/$CKPT, has pretrain.sbatch finished?"
    exit 1
fi

nvidia-smi --query-gpu=name,memory.total --format=csv


# ------------------------------------------------------------------
# run Cross-RAG
# ------------------------------------------------------------------

# model_id has to contain "retrieve", that's what switches zeroshot.py into retrieval mode
python zeroshot.py \
    --root_path ../datasets/$subdir/ \
    --data_path $DATASET.csv \
    --model_id ${DATASET}_zeroshot_512_pred_64_512_retrieve_64_CrossRAG \
    --data $data \
    --top_k $TOP_K \
    --checkpoint_model_path $CKPT \
    --pretrained_model_path ./checkpoints/base \
    --seq_len 512 --label_len 0 --pred_len 64 --lookback_length 512 \
    --batch_size 256 --decay_fac 0.5 --freq 0 --percent 100 \
    --model ChronosBoltRetrieve --gpu_loc 0 --tmax 20 --cos 1 \
    --save_file_name zeroshot_crossrag_${DATASET}.txt \
    --retrieval_database_dir ../retrieval_database/ \
    --dimension 768 --embedding_model_type chronos \
    --metadata_frequency $freq --metadata_database_name $DATASET \
    --augment_mode moe

cat results/forecast_evaluation/zeroshot_crossrag_${DATASET}.txt

# ------------------------------------------------------------------
# Cross-RAG vs TS-RAG's mixer on the same neighbors vs plain chronos-bolt vs last value
# ------------------------------------------------------------------

if [ "${EVAL:-0}" = 1 ]; then
    # eval_compare.py sits outside cross-rag/ so it needs this to find their modules
    PYTHONPATH=$REPO/cross-rag python $REPO/eval_compare.py --dataset $DATASET --data $data \
        --root_path ../datasets/$subdir/ --metadata_frequency $freq \
        --checkpoint $CKPT --tsrag_checkpoint ./checkpoints/tsrag/best.pth \
        --out $REPO/results_${DATASET}.json
fi