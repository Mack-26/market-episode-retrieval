# Compares Cross-RAG against chronos-bolt with no retrieval and against just repeating
# the last value, on exactly the same test windows.
#
# Uses Cross-RAG's own data loader and the checkpoint pretrain.sbatch trained, so the Cross-RAG
# number here should come out the same as zeroshot.py's. Errors are on the loader's standardized
# scale (the "normalized" MSE/MAE in the paper), over the full 64 steps and the first 12.
#
# The Github repo this is based on does not have the raw data, so we use the same test windows and data as the TS-RAG reproduction.
# Chronos-Bolt and last value should match tsrag_reproduction/results/baselines_*.json.
#
# With --tsrag_checkpoint it also runs TS-RAG's released model on Cross-RAG's neighbors (raw-value
# retrieval, k=15). That isn't TS-RAG as published (the TS-RAG reproduction has that); it's the
# same retrieved examples going through TS-RAG's mixer instead of Cross-RAG's cross-attention,
# which separates "better neighbors" from "better use of neighbors".
#
# needs the *_X_space.pkl database and neighbor csv that zeroshot.py builds, so it runs after
# zeroshot.py (run_zeroshot.sbatch with EVAL=1). 
# run from inside cross-rag/, e.g.
#   PYTHONPATH=. python ../eval_compare.py --dataset ETTh1 --data ett_h_retrieve \
#       --root_path ../datasets/ETT-small/ --metadata_frequency hour \
#       --checkpoint ./checkpoints/pretrain_Chronos_lb512_k15_CrossRAG/best.pth \
#       --tsrag_checkpoint ./checkpoints/tsrag/best.pth --out ../results_ETTh1.json

import argparse
import json
import os
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoConfig

from data_provider.data_factory import data_provider
from models.ChronosBolt import ChronosBoltModelForForecastingWithRetrieval as TSRAGModel
from models.CrossRAG import ChronosBoltModelForForecastingWithRetrieval as CrossRAGModel
from retrieve_X import load_database
from utils.tools import quantiles


# ------------------------------------------------------------------
# arguments
# ------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--dataset", required=True)
p.add_argument("--data", required=True)
p.add_argument("--root_path", required=True)
p.add_argument("--metadata_frequency", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--tsrag_checkpoint", default=None)
p.add_argument("--retrieval_database_dir", default="../retrieval_database/")
p.add_argument("--top_k", type=int, default=15)
p.add_argument("--short_h", type=int, default=12)
p.add_argument("--out", required=True)

cli = p.parse_args()

SEQ_LEN, PRED_LEN = 512, 64


# the subset of zeroshot.py's arguments that the data loader actually reads
args = argparse.Namespace(
    data=cli.data,
    root_path=cli.root_path,
    data_path=f"{cli.dataset}_retrieve_{cli.dataset}_{SEQ_LEN}_only_self_train_None.csv",
    model_id=f"{cli.dataset}_zeroshot_{SEQ_LEN}_pred_{PRED_LEN}_{SEQ_LEN}_retrieve_{PRED_LEN}_CrossRAG",

    seq_len=SEQ_LEN, label_len=0, pred_len=PRED_LEN,
    features="M", target="OT", embed="timeF", freq="h",
    percent=100, max_len=-1,

    batch_size=256, num_workers=8,
    top_k=cli.top_k, mode="only_self_train",
)

device = torch.device("cuda")


# ------------------------------------------------------------------
# data
# ------------------------------------------------------------------

# the X-space database only stores the 512-long slices, so each series gets rebuilt from them
# (first slice + last value of every later one), then scaled over the whole series, as zeroshot.py does.
# float64 because zeroshot.py goes through python floats and the scaler should see the same numbers
db_path = os.path.join(cli.retrieval_database_dir, f"{cli.dataset}_{cli.metadata_frequency}_{SEQ_LEN}_X_space.pkl")
database = load_database(db_path)

raw = [database[v]["raw_data"] if "raw_data" in database[v]
       else np.concatenate([database[v]["slices"][0], database[v]["slices"][1:, -1]])
       for v in database]
raw = np.array(raw, dtype=np.float64).T

retriever_rawdata = StandardScaler().fit_transform(raw).T
del database, raw

test_data, test_loader = data_provider(args, "test", retriever_rawdata=retriever_rawdata)


# ------------------------------------------------------------------
# models
# ------------------------------------------------------------------

def load_retrieval_model(cls, checkpoint):
    config = AutoConfig.from_pretrained("./checkpoints/base")
    model = cls.from_pretrained("./checkpoints/base", config=config, augment="moe")

    state = torch.load(checkpoint, map_location="cpu")
    state = OrderedDict((k.replace("module.", ""), v) for k, v in state.items())
    model.load_state_dict(state)
    return model.to(device).eval()


# Cross-RAG: the model we trained; 
# train TS-RAG's released model on the same neighbors
retrieval_models = {"Cross-RAG": load_retrieval_model(CrossRAGModel, cli.checkpoint)}
if cli.tsrag_checkpoint:
    retrieval_models["TS-RAG mixer, Cross-RAG neighbors"] = load_retrieval_model(TSRAGModel, cli.tsrag_checkpoint)


# plain chronos-bolt with no retrieval
bolt = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda",
                                           torch_dtype=torch.float32)

median = int(np.abs(np.array(quantiles) - 0.5).argmin())   # we score the median quantile


# ------------------------------------------------------------------
# forecasts
# ------------------------------------------------------------------

preds = {name: [] for name in [*retrieval_models, "Chronos-Bolt", "Last value"]}
trues = []

with torch.no_grad():
    for batch_x, batch_y, _, _, retrieved_seqs, distances in tqdm(test_loader, mininterval=60):

        x = batch_x.float().to(device).squeeze(-1)
        y = batch_y.float().to(device).squeeze(-1)
        retrieved_seqs = retrieved_seqs.float().to(device)
        distances = distances.float().to(device)

        for name, model in retrieval_models.items():
            out = model(context=x, target=y, retrieved_seq=retrieved_seqs, distances=distances)
            preds[name].append(out.quantile_preds[:, median].float().cpu())

        preds["Chronos-Bolt"].append(bolt.predict(x.cpu(), prediction_length=PRED_LEN)[:, median].float())
        preds["Last value"].append(x[:, -1:].expand(-1, PRED_LEN).cpu())

        trues.append(y.cpu())


# ------------------------------------------------------------------
# scores
# ------------------------------------------------------------------

# the loader walks variable by variable, so this reshapes to [variable, window, step]
n_var = test_data.enc_in
true = torch.cat(trues).numpy().reshape(n_var, -1, PRED_LEN)

header = pd.read_csv(os.path.join(args.root_path, args.data_path), nrows=0).columns
variables = [c for c in header[1:] if not c.startswith(("boundary_idx_", "timestamp_idx_", "distance_"))]
assert len(variables) == n_var, (variables, n_var)


results = {"dataset": cli.dataset, "n_windows_per_var": true.shape[1], "n_vars": n_var,
           "top_k": cli.top_k, "checkpoint": cli.checkpoint, "models": {}}

for name, ps in preds.items():
    pred = torch.cat(ps).numpy().reshape(n_var, -1, PRED_LEN)
    err = pred - true

    r = {}
    for h in (PRED_LEN, cli.short_h):
        r[f"mse@{h}"] = float(np.mean(err[..., :h] ** 2))
        r[f"mae@{h}"] = float(np.mean(np.abs(err[..., :h])))

        per_var = np.mean(err[..., :h] ** 2, axis=(1, 2)).round(6).tolist()
        r[f"per_var_mse@{h}"] = dict(zip(variables, per_var))

    results["models"][name] = r

    summary = "  ".join(f"{k}={v:.4f}" for k, v in r.items() if not k.startswith("per_var"))
    print(f"{name:34s} {summary}")


with open(cli.out, "w") as f:
    json.dump(results, f, indent=2)

