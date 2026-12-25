"""Proposal baselines on the SI650 episode-ranking task: Euclidean distance and cosine similarity.

Each episode's observed window (12 bars x F train-scaled features from features_scaled.npy) is
flattened into one vector. For every labelled (query, candidate) pair:
  Euclidean  score = -||q - c||_2        (closer = higher rank)
  Cosine     score = q.c / (|q| |c|)     (more similar = higher rank)
Two feature sets: "all" (ret, log_range, log_volume, rvol, clv) and "ret" (returns only).
Also Recency (proposal's "Recent History"): candidate obs_end, newest first, on the same pools.
Scores are evaluated on the val and test queries of both label sets with the same metrics,
tie-breaking and Random reference as evaluate_rankings.py; BM25 is re-scored alongside so
paired differences against it come from the same queries.

Run (CPU): python euclid_cosine_baselines.py <si650_root> <results_dir> [--processed-dir P --tag T]
  needs <results_dir>/scores_bm25.parquet; writes scores_euclid_cosine.parquet,
  per_query_euclid_cosine_<labels>.csv, euclid_cosine_summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KS = (5, 10, 20)
RELEVANT_GRADE = 2
N_RANDOM = 50
SEED = 650
CHUNK = 200_000

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("results_dir")
ap.add_argument("--processed-dir")
ap.add_argument("--tag", default="q12_h12")
cli = ap.parse_args()
si650, res = Path(cli.si650_root).expanduser(), Path(cli.results_dir).expanduser()
proc = Path(cli.processed_dir).expanduser() if cli.processed_dir else si650 / "data/processed"
ep_dir = proc / "episodes" / cli.tag

# ---- scores -------------------------------------------------------------------------------
pairs = pd.read_parquet(proc / "labels" / cli.tag / "labels.parquet", columns=["query_id", "candidate_id"])
episodes = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "obs_end"])
row_of = pd.Series(episodes.row.to_numpy(), index=episodes.episode_id)
obs_end_ns = pd.Series(pd.to_datetime(episodes.obs_end, utc=True).astype("int64").to_numpy(), index=episodes.episode_id)
feats = np.load(ep_dir / "features_scaled.npy", mmap_mode="r")
ids = pd.unique(pd.concat([pairs.query_id, pairs.candidate_id]))
rows = row_of[ids].to_numpy()
order = np.argsort(rows)
X = np.empty((len(rows),) + feats.shape[1:], dtype=np.float32)
X[order] = np.asarray(feats[rows[order]], dtype=np.float32)  # sorted read of the memmap
idx = pd.Series(np.arange(len(ids)), index=ids)
qi, ci = idx[pairs.query_id].to_numpy(), idx[pairs.candidate_id].to_numpy()
print(f"{len(pairs)} pairs, {len(ids)} episodes, features {X.shape}", flush=True)

FEATURE_SETS = {"all": slice(None), "ret": slice(0, 1)}
scores = pairs.copy()
for fs, sl in FEATURE_SETS.items():
    V = X[:, :, sl].reshape(len(X), -1).astype(np.float64)
    norm = np.linalg.norm(V, axis=1)
    out_e, out_c = np.empty(len(pairs)), np.empty(len(pairs))
    for s in range(0, len(pairs), CHUNK):
        q, c = qi[s:s + CHUNK], ci[s:s + CHUNK]
        a, b = V[q], V[c]
        out_e[s:s + CHUNK] = -np.linalg.norm(a - b, axis=1)
        den = norm[q] * norm[c]
        out_c[s:s + CHUNK] = np.where(den > 0, np.einsum("ij,ij->i", a, b) / np.maximum(den, 1e-12), 0.0)
    scores[f"Euclidean ({fs})"] = out_e.astype(np.float32)
    scores[f"Cosine ({fs})"] = out_c.astype(np.float32)
scores["Recency"] = (obs_end_ns[scores.candidate_id].to_numpy() / 1e9).astype(np.float64)  # newest first
scores.to_parquet(res / "scores_euclid_cosine.parquet", index=False)
scores = scores.merge(pd.read_parquet(res / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1")
methods = ["Recency"] + [f"{m} ({fs})" for fs in FEATURE_SETS for m in ("Euclidean", "Cosine")] + ["BM25"]


# ---- evaluation (identical definitions to evaluate_rankings.py) ----------------------------
def metrics(order, grade, ideal_dcg, n_rel):
    g = grade[order]
    r = {}
    for k in KS:
        dcg = np.sum((2.0 ** g[:k] - 1) / np.log2(np.arange(2, k + 2)))
        r[f"ndcg@{k}"] = dcg / ideal_dcg[k] if ideal_dcg[k] > 0 else np.nan
        r[f"recall@{k}"] = (g[:k] >= RELEVANT_GRADE).sum() / n_rel if n_rel else np.nan
    return r


def paired(w, a, b):
    d = (w[a] - w[b]).dropna()
    return {"diff": d.mean(), "ci_low": d.mean() - 1.96 * d.sem(), "ci_high": d.mean() + 1.96 * d.sem(), "n": len(d)}


summary = {"definition": __doc__}
for set_name, set_dir in {"original": cli.tag, "scalefree": f"{cli.tag}_scalefree"}.items():
    lab = pd.read_parquet(proc / "labels" / set_dir / "labels.parquet")
    lab = lab[lab.query_split.isin(["val", "test"])].merge(scores, on=["query_id", "candidate_id"], validate="1:1")
    rng = np.random.default_rng(SEED)
    out_rows = []
    for qid, grp in lab.groupby("query_id", sort=False):
        grade = grp.grade.to_numpy()
        ideal = np.sort(grade)[::-1]
        ideal_dcg = {k: np.sum((2.0 ** ideal[:k] - 1) / np.log2(np.arange(2, k + 2))) for k in KS}
        n_rel = int((grade >= RELEVANT_GRADE).sum())
        base = {"query_id": qid, "query_split": grp.query_split.iat[0]}
        tiebreak = rng.permutation(len(grade))
        for m in methods:
            out_rows.append({**base, "method": m,
                             **metrics(np.lexsort((tiebreak, -grp[m].to_numpy())), grade, ideal_dcg, n_rel)})
        rand = [metrics(rng.permutation(len(grade)), grade, ideal_dcg, n_rel) for _ in range(N_RANDOM)]
        out_rows.append({**base, "method": "Random", **pd.DataFrame(rand).mean().to_dict()})
    pq = pd.DataFrame(out_rows)
    pq.to_csv(res / f"per_query_euclid_cosine_{set_name}.csv", index=False)
    cols = [c for c in pq.columns if "@" in c]
    overall = pq.groupby(["query_split", "method"])[cols].mean()
    print(f"\n===== labels: {set_name} =====\n{overall.round(4).to_string()}")
    out = {"overall": {f"{s}|{m}": v for (s, m), v in overall.to_dict("index").items()}}
    for split in ("val", "test"):
        w = pq[pq.query_split == split].pivot(index="query_id", columns="method", values="ndcg@10")
        out[split] = {"vs_random": {m: paired(w, m, "Random") for m in methods},
                      "vs_bm25": {m: paired(w, m, "BM25") for m in methods if m != "BM25"}}
        print(f"{split} nDCG@10 vs Random:\n{pd.DataFrame(out[split]['vs_random']).T.round(4).to_string()}")
        print(f"{split} nDCG@10 vs BM25:\n{pd.DataFrame(out[split]['vs_bm25']).T.round(4).to_string()}")
    summary[set_name] = out

with open(res / "euclid_cosine_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=float)
