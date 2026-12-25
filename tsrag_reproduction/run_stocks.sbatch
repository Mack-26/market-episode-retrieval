#!/bin/bash
# TS-RAG zero-shot on the SI650 stock bars (19 tickers, 5-min close).
#   1. build retrieval DB (chronos-t5-base embeddings of train windows)
#   2. zeroshot.py: authors' pipeline -> retrieval CSV + official TS-RAG score
#   3. eval_compare.py: TS-RAG vs Chronos-Bolt vs last value on the same windows
# Retrieval CSV + a slim (no-embedding) DB are cached in $HOME so step 3 can be rerun
# without steps 1-2. Usage: sbatch run_stocks.sbatch
#SBATCH --job-name=tsrag-stocks
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
REPO=$HOME/TS-RAG-repo
CACHE=$REPO/stocks_cache
WORK=${TMPDIR:-/tmp}/tsrag_$SLURM_JOB_ID
CSV=stocks_retrieve_stocks_512_only_self_train_None.csv
PKL=stocks_5minutes_512.pkl

module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate
# helper scripts live outside TS-RAG/, so put it on the path for their imports
export PYTHONPATH=$WORK/TS-RAG
export TSRAG_EMBED_BATCH=64  # chronos-t5-base embedding batch; 512 OOMs a 16 GB V100
export HF_HOME=$WORK/hf_cache WANDB_MODE=disabled WANDB_DIR=$WORK MPLCONFIGDIR=$WORK/mpl

mkdir -p $WORK/datasets/stocks $WORK/retrieval_database $CACHE
df -h $WORK
rsync -a --exclude checkpoints --exclude results $REPO/TS-RAG/ $WORK/TS-RAG/
ln -s $REPO/TS-RAG/checkpoints $WORK/TS-RAG/checkpoints
cp $REPO/datasets/stocks/{stocks.csv,borders.json} $WORK/datasets/stocks/
cd $WORK/TS-RAG
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ -f $CACHE/$CSV.gz ]; then
    gunzip -c $CACHE/$CSV.gz > $WORK/datasets/stocks/$CSV
    cp $CACHE/$PKL $WORK/retrieval_database/
else
    time python $REPO/build_stocks_db.py ../datasets/stocks/ ../retrieval_database/
    time python zeroshot.py \
        --root_path ../datasets/stocks/ --data_path stocks.csv \
        --model_id stocks_zeroshot_512_pred_64_512_retrieve_64 \
        --data custom_retrieve --top_k 10 \
        --checkpoint_model_path ./checkpoints/chronos-bolt/best.pth \
        --pretrained_model_path ./checkpoints/base \
        --seq_len 512 --label_len 0 --pred_len 64 --lookback_length 512 \
        --batch_size 256 --decay_fac 0.5 --freq 0 --percent 100 \
        --model ChronosBoltRetrieve --gpu_loc 0 --tmax 20 --cos 1 \
        --save_file_name zeroshot_chronos.txt \
        --retrieval_database_dir ../retrieval_database/ \
        --dimension 768 --embedding_model_type chronos \
        --metadata_frequency 5minutes --metadata_database_name stocks \
        --augment_mode moe
    cat results/forecast_evaluation/* >> $REPO/TS-RAG/results/forecast_evaluation/zeroshot_chronos_stocks.txt
    gzip -c $WORK/datasets/stocks/$CSV > $CACHE/$CSV.gz
    # eval only needs raw_data from the DB; drop the multi-GB embeddings before caching
    python - <<EOF
from retrieve import load_database, save_database
db = load_database("../retrieval_database/$PKL")
save_database({v: {"raw_data": d["raw_data"]} for v, d in db.items()}, "$CACHE/$PKL")
EOF
fi

python $REPO/eval_compare.py --dataset stocks --data custom_retrieve \
    --root_path ../datasets/stocks/ --metadata_frequency 5minutes \
    --out $REPO/results_stocks.json
rm -rf $WORK
