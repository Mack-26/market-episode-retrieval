"""Retrieval as a forecast: average the futures of each query's top-k retrieved episodes.

For every labelled val/test query, each ranker's top K candidates (from the same 500-candidate
pool) give a forecast of the query's 12-step future cumulative log-return path:
  mean        plain average of the K candidates' future paths
  vol-scaled  each candidate path first multiplied by rv_query / rv_candidate (observed realised
              vols, both known at query time), then averaged
Rankers: Random (mean over 20 permutations), TS-RAG (price), BM25, Vol-match, and two oracles that
rank by the true distance (original RMSE, scale-free) as upper bounds. Baseline: the zero path
("no change", the random-walk forecast), whose MSE skill is 0 by definition.

Scores (over queries, per split):
  mse_skill     1 - MSE(forecast) / MSE(zero path), on the 12-step path; > 0 beats "no change"
  ic            Spearman correlation of forecast vs actual final-step return (direction signal)
  hit_rate      share of queries where the forecast's final-step sign matches the actual sign
  vol_ic        Spearman correlation of forecast vs actual future volatility, where the forecast
                volatility is the mean RMS of the K candidates' future step returns (size signal)
Selection decisions should use val; test is reported for completeness.

Run (CPU): python retrieval_forecast.py <si650_root> <results_dir> [--processed-dir P --tag T]
"""
import argparse

import numpy as np
import pandas as pd

from rank_utils import SEED, EpisodeData, order_by

K = 10
N_RANDOM = 20
RANKERS = ["TS-RAG (price)", "BM25", "Vol-match"]
ORACLES = ["Oracle (original)", "Oracle (scale-free)"]

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("results_dir")
ap.add_argument("--processed-dir")
ap.add_argument("--tag", default="q12_h12")
cli = ap.parse_args()
data = EpisodeData(cli.si650_root, cli.results_dir, cli.tag, cli.processed_dir)
y, rv = data.y, data.rv
step_rms = np.sqrt((np.diff(np.concatenate([np.zeros((len(y), 1)), y], 1), axis=1) ** 2).mean(1))

lab = data.labels("original")
shape_dist = data.labels("scalefree")[["query_id", "candidate_id", "distance"]].rename(
    columns={"distance": "shape_distance"})
lab = lab.merge(shape_dist, on=["query_id", "candidate_id"], validate="1:1")
lab["Oracle (original)"] = -lab.distance
lab["Oracle (scale-free)"] = -lab.shape_distance

rng = np.random.default_rng(SEED)
fc = {}  # (method, variant) -> list of (forecast path, forecast vol), one per query
queries, splits = [], []
for qid, grp in lab.groupby("query_id", sort=False):
    q = grp.q_row.iat[0]
    c = grp.c_row.to_numpy()
    tie = rng.permutation(len(c))
    picks = {m: c[order_by(grp[m].to_numpy(), tie)[:K]] for m in RANKERS + ORACLES}
    picks.update({f"Random#{i}": c[rng.permutation(len(c))[:K]] for i in range(N_RANDOM)})
    for m, top in picks.items():
        scale = (rv[q] / np.maximum(rv[top], 1e-12))[:, None]
        fc.setdefault((m, "mean"), []).append((y[top].mean(0), step_rms[top].mean()))
        fc.setdefault((m, "vol-scaled"), []).append(((y[top] * scale).mean(0), (step_rms[top] * scale[:, 0]).mean()))
    queries.append(q)
    splits.append(grp.query_split.iat[0])

queries, splits = np.array(queries), np.array(splits)
truth, truth_vol = y[queries], step_rms[queries]


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def score(key, m):
    path = np.stack([f[0] for f in fc[key]])[m]
    vol = np.array([f[1] for f in fc[key]])[m]
    t = truth[m]
    return {"mse_skill": 1 - np.mean((path - t) ** 2) / np.mean(t ** 2),
            "ic": spearman(path[:, -1], t[:, -1]),
            "hit_rate": float(np.mean(np.sign(path[:, -1]) == np.sign(t[:, -1]))),
            "vol_ic": spearman(vol, truth_vol[m])}


rows = []
for split in ("val", "test"):
    m = splits == split
    for variant in ("mean", "vol-scaled"):
        rand = [score((f"Random#{i}", variant), m) for i in range(N_RANDOM)]
        rows.append({"split": split, "variant": variant, "method": "Random", **pd.DataFrame(rand).mean().to_dict()})
        for meth in RANKERS + ORACLES:
            rows.append({"split": split, "variant": variant, "method": meth, **score((meth, variant), m)})

res = pd.DataFrame(rows)
res.to_csv(data.res / "retrieval_forecast.csv", index=False)
print(f"{cli.tag}: top-{K} analogue forecasts, {len(queries)} queries (zero-path forecast has mse_skill 0)")
for split in ("val", "test"):
    print(f"\n===== {split} =====")
    print(res[res.split == split].drop(columns="split").round(4).to_string(index=False))
