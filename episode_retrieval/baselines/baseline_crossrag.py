import argparse
import os

import numpy as np
import pandas as pd

from eval_ranking import evaluate, load_labels

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")          # the episode_retrieval folder
ap.add_argument("--label_sets", nargs="+", default=["q12_h12", "q12_h12_scalefree"])
args = ap.parse_args()

ep_dir = f"{args.root}/data/processed/episodes/q12_h12"
ep = pd.read_parquet(f"{ep_dir}/episodes.parquet", columns=["episode_id"])
id2row = pd.Series(np.arange(len(ep)), index=ep["episode_id"].to_numpy())

# channel 0 of features_raw is 'ret' (5-minute log return). Cumulative sum = cumulative return path.
feats = np.load(f"{ep_dir}/features_raw.npy", mmap_mode="r")
cum = np.cumsum(np.asarray(feats[:, :, 0], dtype=np.float64), axis=1)      # (N, 12)
print("windows:", cum.shape)


def unit_rows(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(n > 0, n, 1)).astype(np.float32)


# Cross-RAG method, min-max normalise each window to [0,1], then cosine similarity
lo, hi = cum.min(1, keepdims=True), cum.max(1, keepdims=True)
rng_ = hi - lo
minmax = np.where(rng_ > 0, (cum - lo) / np.where(rng_ > 0, rng_, 1), 0.0)
W_minmax = unit_rows(minmax)

results = []
for ls in args.label_sets:
    lab = load_labels(f"{args.root}/data/processed/labels/{ls}/labels.parquet")
    q = id2row[lab["query_id"].to_numpy()].to_numpy()
    c = id2row[lab["candidate_id"].to_numpy()].to_numpy()
    methods = {
        "ideal_ranking": lab["grade"].to_numpy().astype(float), # ideal ranking NDCG@10 = 1
        "minmax_cosine (Cross-RAG method)": (W_minmax[q] * W_minmax[c]).sum(1), # the cross-rag method
    }
    for name, s in methods.items():
        r = evaluate(lab, s)
        r.insert(0, "method", name)
        r.insert(0, "label_set", ls)
        results.append(r)
          
    runs = [evaluate(lab, np.random.default_rng(s).random(len(lab)), seed=s) for s in range(50)]
    r = pd.concat(runs).groupby(["split", "metric"], as_index=False, sort=False)[["mean", "ci_lo", "ci_hi"]].mean()
    r.insert(0, "method", "random (mean of 50)")
    r.insert(0, "label_set", ls)
    results.append(r)
      

out = pd.concat(results, ignore_index=True)
os.makedirs(f"{args.root}/results_stock", exist_ok=True)
out.to_csv(f"{args.root}/results_stock/baseline_crossrag.csv", index=False)

pd.set_option("display.width", 200)
print(out[out.metric == "ndcg@10"].round(4).to_string(index=False))