"""Score TS-RAG, Chronos-Bolt (no retrieval) and a last-value forecast on identical test windows.

Uses TS-RAG's own data loader, retrieval CSV and checkpoint (same path as zeroshot.py /
utils.tools.test_retrieve), so the TS-RAG number must match zeroshot.py's. Metrics are
on the loader's train-standardised scale (the paper's "normalized" MSE/MAE), reported
over the full horizon and over its first SHORT_H steps, overall and per variable.

Run from TS-RAG/:
  python ../eval_compare.py --dataset stocks --data custom_retrieve \
      --root_path ../datasets/stocks/ --metadata_frequency 5minutes --out results.json
"""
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
from models.ChronosBolt import ChronosBoltModelForForecastingWithRetrieval
from retrieve import load_database
from utils.tools import quantiles

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--data", required=True)
p.add_argument("--root_path", required=True)
p.add_argument("--metadata_frequency", required=True)
p.add_argument("--retrieval_database_dir", default="../retrieval_database/")
p.add_argument("--top_k", type=int, default=10)
p.add_argument("--short_h", type=int, default=12)
p.add_argument("--out", required=True)
cli = p.parse_args()

SEQ_LEN, PRED_LEN = 512, 64
args = argparse.Namespace(
    data=cli.data, root_path=cli.root_path,
    data_path=f"{cli.dataset}_retrieve_{cli.dataset}_{SEQ_LEN}_only_self_train_None.csv",
    model_id=f"{cli.dataset}_zeroshot_{SEQ_LEN}_pred_{PRED_LEN}_{SEQ_LEN}_retrieve_{PRED_LEN}",
    seq_len=SEQ_LEN, label_len=0, pred_len=PRED_LEN, features="M", target="OT", embed="timeF",
    freq="h", percent=100, max_len=-1, batch_size=256, num_workers=8, top_k=cli.top_k,
    mode="only_self_train")
device = torch.device("cuda")

# Retrieved raw data, standardised over the full series exactly as in zeroshot.py.
database = load_database(os.path.join(
    cli.retrieval_database_dir, f"{cli.dataset}_{cli.metadata_frequency}_{SEQ_LEN}.pkl"))
raw = np.array([database[v]["raw_data"] for v in database]).T
retriever_rawdata = StandardScaler().fit_transform(raw).T
del database
test_data, test_loader = data_provider(args, "test", retriever_rawdata=retriever_rawdata)

tsrag = ChronosBoltModelForForecastingWithRetrieval.from_pretrained(
    "./checkpoints/base", config=AutoConfig.from_pretrained("./checkpoints/base"), augment="moe")
state = torch.load("./checkpoints/chronos-bolt/best.pth", map_location="cpu")
tsrag.load_state_dict(OrderedDict((k.replace("module.", ""), v) for k, v in state.items()))
tsrag.to(device).eval()
bolt = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda",
                                           torch_dtype=torch.float32)
central = int(np.abs(np.array(quantiles) - 0.5).argmin())

preds = {"TS-RAG": [], "Chronos-Bolt": [], "Last value": []}
trues = []
with torch.no_grad():
    for batch_x, batch_y, _, _, retrieved_seqs, distances in tqdm(test_loader, mininterval=60):
        x = batch_x.float().to(device).squeeze(-1)
        y = batch_y.float().to(device).squeeze(-1)
        out = tsrag(context=x, target=y, retrieved_seq=retrieved_seqs.float().to(device),
                    distances=distances.float().to(device))
        preds["TS-RAG"].append(out.quantile_preds[:, central].float().cpu())
        preds["Chronos-Bolt"].append(bolt.predict(x.cpu(), prediction_length=PRED_LEN)[:, central].float())
        preds["Last value"].append(x[:, -1:].expand(-1, PRED_LEN).cpu())
        trues.append(y.cpu())

# Loader order is index = var * n_windows + window_start, so reshape to [var, window, H].
n_var = test_data.enc_in
true = torch.cat(trues).numpy().reshape(n_var, -1, PRED_LEN)
header = pd.read_csv(os.path.join(args.root_path, args.data_path), nrows=0).columns
variables = [c for c in header[1:] if not c.startswith(("boundary_idx_", "timestamp_idx_", "distance_"))]
assert len(variables) == n_var, (variables, n_var)
results = {"dataset": cli.dataset, "n_windows_per_var": true.shape[1], "n_vars": n_var, "models": {}}
for name, ps in preds.items():
    pred = torch.cat(ps).numpy().reshape(n_var, -1, PRED_LEN)
    err = pred - true
    r = {}
    for h in (PRED_LEN, cli.short_h):
        r[f"mse@{h}"] = float(np.mean(err[..., :h] ** 2))
        r[f"mae@{h}"] = float(np.mean(np.abs(err[..., :h])))
        r[f"per_var_mse@{h}"] = dict(zip(variables, np.mean(err[..., :h] ** 2, axis=(1, 2)).round(6).tolist()))
    results["models"][name] = r
    print(f"{name:13s} " + "  ".join(f"{k}={v:.4f}" for k, v in r.items() if not k.startswith("per_var")))

with open(cli.out, "w") as f:
    json.dump(results, f, indent=2)
