#!/bin/bash
# Trains Cross-RAG's added layers (cross-attention + self-attention over the retrieved
# examples) on top of a frozen chronos-bolt-base, with the same settings as the authors'
# script/Cross-RAG-pretrain.sh. Needs prep_pretrain.sbatch to have finished first.
#
#   cd CROSSRAG-repo && sbatch pretrain.sbatch
#   sbatch --export=ALL,TRAIN_STEPS=200 --time=00:30:00 pretrain.sbatch   # quick test: speed + memory
#
# pretrain.py can't resume and only saves at steps 10k and 20k, so the full run has
# to finish inside one job. do the quick test first and set --time from its speed.

#SBATCH --job-name=crossrag-pretrain
#SBATCH --account=si650f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --output=/home/%u/CROSSRAG-repo/logs/%x-%j.out

set -euo pipefail


# ------------------------------------------------------------------
# settings
# ------------------------------------------------------------------

TRAIN_STEPS=${TRAIN_STEPS:-20000}
TOP_K=15

# the authors' script builds this name from a variable it never sets (so theirs comes out
# as pretrain_Chronos_lb_k15_CrossRAG). we spell it out; run_zeroshot.sbatch uses the same one
MODEL_ID=pretrain_Chronos_lb512_k${TOP_K}_CrossRAG
[ "$TRAIN_STEPS" = 20000 ] || MODEL_ID=${MODEL_ID}_test${TRAIN_STEPS}

REPO=$HOME/CROSSRAG-repo

module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate

# pretrain.py only imports the model class when MODEL is set
export MODEL=CrossRAG INPUT_LEN=512 LAMBDA=0.7
export WANDB_MODE=disabled TQDM_MININTERVAL=60   # progress bar once a minute instead of flooding the log

cd $REPO/cross-rag
nvidia-smi --query-gpu=name,memory.total --format=csv


# ------------------------------------------------------------------
# make sure prep_pretrain finished
# ------------------------------------------------------------------

DATA_DIR=../datasets/pretrain/pretrain_pairs_ctx512_X_space

n_in=$(ls ../datasets/pretrain/pretrain_pairs_ctx512/*.parquet | wc -l)
n_out=$(ls $DATA_DIR/*.parquet 2>/dev/null | wc -l)

if [ "$n_out" -ne "$n_in" ] || [ -d ${DATA_DIR}_partial ]; then
    echo "prep_pretrain isn't finished ($n_out/$n_in files), resubmit prep_pretrain.sbatch first"
    exit 1
fi


# ------------------------------------------------------------------
# train (arguments copied from their script)
# ------------------------------------------------------------------

python pretrain.py \
    --model_id $MODEL_ID \
    --top_k $TOP_K \
    --retrieve_lookback_length 512 \
    --retrieval_database_path ../retrieval_database/retrieval_database_512.parquet \
    --augment_mode moe \
    --context_length 512 --prediction_length 64 \
    --data_path $DATA_DIR \
    --train_steps $TRAIN_STEPS --evaluation_steps 10000 \
    --optimizer adamw --learning_rate 0.00003 --weight_decay 0.01 --tmax 20 \
    --drop_prob 0.0 --batch_size 256 --shuffle_buffer_length 10000 \
    --freeze_chronos_bolt \
    --model ChronosBoltRetrieve \
    --pretrained_model_path ./checkpoints/base \
    --checkpoints ./checkpoints/ \
    --gpu_loc 0


# ------------------------------------------------------------------
# zeroshot.py loads best.pth, pretrain.py only writes model_steps*.pth -> change name
# ------------------------------------------------------------------

final=./checkpoints/$MODEL_ID/model_steps$((TRAIN_STEPS - 1)).pth

if [ -f $final ]; then
    cp $final ./checkpoints/$MODEL_ID/best.pth
    echo "best.pth <- $final"
else
    echo "no final checkpoint (expected for a test run)"
fi