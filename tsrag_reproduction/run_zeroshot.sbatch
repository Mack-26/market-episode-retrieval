#!/bin/bash
# TS-RAG zero-shot reproduction (Chronos-Bolt backbone), one dataset per job.
# Usage: sbatch --export=ALL,DATASET=ETTh1 run_zeroshot.sbatch
# Mirrors TS-RAG/script/zeroshot_chronos.sh, but stages data on node-local /tmp
# because $HOME has <1 GB free.
#SBATCH --job-name=tsrag-zs
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
DATASET=${DATASET:?set DATASET}
TOP_K=${TOP_K:-10}
PRED_LEN=${PRED_LEN:-64}
REPO=$HOME/TS-RAG-repo
WORK=${TMPDIR:-/tmp}/tsrag_$SLURM_JOB_ID

module load python/3.9.12 cuda/12.1.1
source $REPO/.venv/bin/activate
# helper scripts live outside TS-RAG/, so put it on the path for their imports
export PYTHONPATH=$WORK/TS-RAG
export HF_HOME=$WORK/hf_cache WANDB_MODE=disabled WANDB_DIR=$WORK MPLCONFIGDIR=$WORK/mpl

case $DATASET in
  ETTm1|ETTm2) data=ett_m_retrieve; freq=minute;    subdir=ETT-small ;;
  ETTh1|ETTh2) data=ett_h_retrieve; freq=hour;      subdir=ETT-small ;;
  electricity|exchange_rate) data=custom_retrieve; freq=hour; subdir=$DATASET ;;
  weather)     data=custom_retrieve; freq=10minutes; subdir=weather ;;
  *) echo "unknown dataset $DATASET"; exit 1 ;;
esac

# Layout expected by the code: WORK/{TS-RAG,datasets/<subdir>,retrieval_database}
mkdir -p $WORK/datasets/$subdir $WORK/retrieval_database
df -h $WORK
rsync -a --exclude checkpoints --exclude results $REPO/TS-RAG/ $WORK/TS-RAG/
ln -s $REPO/TS-RAG/checkpoints $WORK/TS-RAG/checkpoints

csv=${DATASET}_retrieve_${DATASET}_512_only_self_train_None.csv
pkl=${DATASET}_${freq}_512.pkl
python - <<EOF
from huggingface_hub import hf_hub_download
import shutil
for remote, local in [("datasets_512/$csv", "$WORK/datasets/$subdir/$csv"),
                      ("database_512/$pkl", "$WORK/retrieval_database/$pkl")]:
    p = hf_hub_download("nkh/TS-RAG-Data", remote, repo_type="dataset", local_dir="$WORK/hf_dl")
    shutil.move(p, local)
EOF

cd $WORK/TS-RAG
nvidia-smi --query-gpu=name,memory.total --format=csv
python zeroshot.py \
    --root_path ../datasets/$subdir/ \
    --data_path $DATASET.csv \
    --model_id ${DATASET}_zeroshot_512_pred_${PRED_LEN}_512_retrieve_${PRED_LEN} \
    --data $data \
    --top_k $TOP_K \
    --checkpoint_model_path ./checkpoints/chronos-bolt/best.pth \
    --pretrained_model_path ./checkpoints/base \
    --seq_len 512 --label_len 0 --pred_len $PRED_LEN --lookback_length 512 \
    --batch_size 256 --decay_fac 0.5 --freq 0 --percent 100 \
    --model ChronosBoltRetrieve --gpu_loc 0 --tmax 20 --cos 1 \
    --save_file_name zeroshot_chronos.txt \
    --retrieval_database_dir ../retrieval_database/ \
    --dimension 768 --embedding_model_type chronos \
    --metadata_frequency $freq --metadata_database_name $DATASET \
    --augment_mode moe

mkdir -p $REPO/TS-RAG/results/forecast_evaluation
cat results/forecast_evaluation/* >> $REPO/TS-RAG/results/forecast_evaluation/zeroshot_chronos_${DATASET}.txt

# Optional (EVAL=1): TS-RAG vs Chronos-Bolt vs last value on the same windows
if [ "${EVAL:-0}" = 1 ]; then
    python $REPO/eval_compare.py --dataset $DATASET --data $data \
        --root_path ../datasets/$subdir/ --metadata_frequency $freq \
        --out $REPO/results_${DATASET}.json
fi
rm -rf $WORK
