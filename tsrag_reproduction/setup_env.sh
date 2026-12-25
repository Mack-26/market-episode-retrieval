#!/bin/bash
# Sets up everything needed to rerun the TS-RAG zero-shot numbers on Great Lakes:
# the authors' code, a python env that actually installs, and their checkpoints.
#
# run it from the folder you want things in:   bash setup_env.sh

set -euo pipefail

TSRAG_COMMIT=73ac807789d2e61b8a3dfc8514e3fc947fe185cc   # the commit we ran against


# ------------------------------------------------------------------
# authors' code
# ------------------------------------------------------------------

if [ ! -d TS-RAG-repo ]; then
    git clone https://github.com/UConn-DSIS/TS-RAG.git TS-RAG-repo
fi

git -C TS-RAG-repo checkout -q $TSRAG_COMMIT


# ------------------------------------------------------------------
# python env
# ------------------------------------------------------------------

# their requirements.txt pulls in all of autogluon, and that dies building spacy,
# so we only install the time series part (that's all their code imports anyway)
module load python/3.9.12

python -m venv TS-RAG-repo/.venv
source TS-RAG-repo/.venv/bin/activate

pip install --no-cache-dir -U pip
pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

pip install --no-cache-dir "autogluon.timeseries==1.3.0" chronos-forecasting==1.5.1 faiss_gpu==1.7.2 \
    numpy==1.25.0 wandb==0.19.10 gdown huggingface_hub statsmodels matplotlib

# requirements-lock.txt has the full list of versions we ended up with, if anything drifts


# ------------------------------------------------------------------
# checkpoints (authors' google drive folder)
# ------------------------------------------------------------------

# base = chronos-bolt-base weights, chronos-bolt/best.pth = the trained TS-RAG model
CKPT=TS-RAG-repo/TS-RAG/checkpoints
mkdir -p $CKPT/base $CKPT/chronos-bolt

gdown -q 17eQkRjoLFnREBrFeXJPfL79b2f9FNNT8 -O $CKPT/base/autogluon_model.pth
gdown -q 1Aav3tYXUISKHN1znhoEyEEwTczhHJSEM -O $CKPT/base/config.json
gdown -q 1um5WTBNpM0zeLK_pedcQPiDHVJR-O2Kr -O $CKPT/base/model.safetensors
gdown -q 1O17Dl_x_YPSOAORsyW7PADREMHaze2w5 -O $CKPT/chronos-bolt/best.pth

# the datasets + retrieval databases are pulled per job from huggingface (see run_zeroshot.sbatch),
# they're ~60 GB total so we never keep them in home


# ------------------------------------------------------------------
# put our scripts next to their code
# ------------------------------------------------------------------

mkdir -p TS-RAG-repo/logs
cp run_zeroshot.sbatch eval_compare.py TS-RAG-repo/

echo "done. submit with:  cd TS-RAG-repo && sbatch --export=ALL,DATASET=ETTh1 run_zeroshot.sbatch"
