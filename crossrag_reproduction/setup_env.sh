#!/bin/bash
# Sets up everything needed to run CrossRAG on Great Lakes; 
#the authors' code, a python env that installs, and the base checkpoints. 
#The Cross-RAG weights themselves get trained by pretrain.sbatch.
#
# run it from your home folder (the sbatch files expect ~/CROSSRAG-repo):
#   cd ~ && bash ~/SI650-final-project/crossrag_reproduction/setup_env.sh

set -euo pipefail

CROSSRAG_COMMIT=193b28410b7524685e851d65f3f91874d8fc45b7  # the commit we ran against


# ------------------------------------------------------------------
# authors' code
# ------------------------------------------------------------------

if [ ! -d CROSSRAG-repo ]; then
    git clone https://github.com/seunghan96/cross-rag CROSSRAG-repo
fi

git -C CROSSRAG-repo checkout -q $CROSSRAG_COMMIT


# ------------------------------------------------------------------
# python env
# ------------------------------------------------------------------

# their requirements.txt pulls in all of autogluon, and that dies building spacy,
# so we only install the time series part (that's all their code imports anyway)
module load python/3.9.12

python -m venv CROSSRAG-repo/.venv
source CROSSRAG-repo/.venv/bin/activate

pip install --no-cache-dir -U pip
pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

pip install --no-cache-dir "autogluon.timeseries==1.3.0" chronos-forecasting==1.5.1 faiss_gpu==1.7.2 \
    numpy==1.25.0 wandb==0.19.10 gdown huggingface_hub statsmodels matplotlib pyarrow

# requirements-lock.txt has the full list of versions we ended up with, if anything drifts


# ------------------------------------------------------------------
# checkpoints (TS-RAG's authors' google drive folder)
# ------------------------------------------------------------------

# base = chronos-bolt-base weights, tsrag/best.pth = the TS-RAG model
CKPT=CROSSRAG-repo/cross-rag/checkpoints
mkdir -p $CKPT/base $CKPT/tsrag

gdown -q 17eQkRjoLFnREBrFeXJPfL79b2f9FNNT8 -O $CKPT/base/autogluon_model.pth
gdown -q 1Aav3tYXUISKHN1znhoEyEEwTczhHJSEM -O $CKPT/base/config.json
gdown -q 1um5WTBNpM0zeLK_pedcQPiDHVJR-O2Kr -O $CKPT/base/model.safetensors
gdown -q 1O17Dl_x_YPSOAORsyW7PADREMHaze2w5 -O $CKPT/tsrag/best.pth

#------------------------------------------------------------------
# raw datasets
# ------------------------------------------------------------------

# cross-rag builds its own retrieval databases from the raw csvs (ETTh1.csv etc.).
# the authors don't post raw weather/exchange_rate/electricity data in the github, but TS-RAG's
# *_retrieve_*.csv files on huggingface are just the raw data + neighbor columns
# so we can strip the neighbor columns off and use the same numbers TS-RAG was evaluated on.
#
# don't leave a *_retrieve_*.csv in datasets/ because cross-rag would silently use TS-RAG's neighbors

# ~5 GB with electricity data, so in scratch in Great Lakes instead of home
DATA=${DATA:-/scratch/si650f26_class_root/si650f26_class/$USER/crossrag}
mkdir -p $DATA/datasets $DATA/retrieval_database
export HF_HOME=$DATA/hf_cache

python - <<EOF
import os, tempfile
import pandas as pd
from huggingface_hub import hf_hub_download

subdirs = {"ETTh1": "ETT-small", "ETTh2": "ETT-small", "ETTm1": "ETT-small", "ETTm2": "ETT-small",
           "weather": "weather", "exchange_rate": "exchange_rate", "electricity": "electricity"}

for name, subdir in subdirs.items():
    out = os.path.join("$DATA/datasets", subdir, name + ".csv")
    if os.path.exists(out):
        continue

    with tempfile.TemporaryDirectory(dir="$DATA") as tmp:
        remote = f"datasets_512/{name}_retrieve_{name}_512_only_self_train_None.csv"
        path = hf_hub_download("nkh/TS-RAG-Data", remote, repo_type="dataset", local_dir=tmp)

        header = pd.read_csv(path, nrows=0).columns
        keep = [c for c in header if not c.startswith(("boundary_idx_", "timestamp_idx_", "distance_"))]

        os.makedirs(os.path.dirname(out), exist_ok=True)
        pd.read_csv(path, usecols=keep).to_csv(out, index=False)
        print(name, "->", out)
EOF

# code looks for ../datasets and ../retrieval_database next to cross-rag/
ln -sfn $DATA/datasets CROSSRAG-repo/datasets
ln -sfn $DATA/retrieval_database CROSSRAG-repo/retrieval_database




# ------------------------------------------------------------------
# put our scripts next to their code
# ------------------------------------------------------------------

# copied from the folder this script lives in, so it works no matter where you run it from
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p CROSSRAG-repo/logs
cp $HERE/{run_zeroshot.sbatch,eval_compare.py,prep_pretrain.py,prep_pretrain.sbatch,pretrain.sbatch} CROSSRAG-repo/

echo "done. then:  cd CROSSRAG-repo && sbatch prep_pretrain.sbatch"
echo "  after that finishes:  sbatch pretrain.sbatch"
echo "  then per dataset:     sbatch --export=ALL,DATASET=ETTh1 run_zeroshot.sbatch"
