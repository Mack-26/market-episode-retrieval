"""Export a small, self-contained file for the demo app: the 1,000 labelled test queries, their 500-candidate
pools with grades, each episode's observed and future cumulative-return paths, and every method's top-10
(plain, and the 10 herded from its top-50, as delivered for the learned retriever).

Run on Great Lakes (CPU, ~32G RAM):
  python demo_export.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode \
      ~/learned_retriever/runs/final/r4_symctx_orglv_original_s0 ~/learned_retriever/demo_export
Writes <out>/demo_data.npz and <out>/demo_meta.json. Ties are broken by pool order (evaluate.py uses a fixed
random order), so a few per-query numbers can differ slightly from the result tables.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import cross_rag_vectors, herd_select

si650, base_dir, run_dir, out = (Path(a).expanduser() for a in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
proc = si650 / "data/processed"
ep_dir = proc / "episodes/q12_h12"

episodes = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "ticker", "obs_end", "split", "row"])
episodes = episodes.sort_values("row").reset_index(drop=True)
row_of = pd.Series(episodes.row.to_numpy(), index=episodes.episode_id)
ret0 = np.asarray(np.load(ep_dir / "features_raw.npy", mmap_mode="r")[:, :, 0], dtype=np.float64)
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == episodes.episode_id.to_numpy()).all()
Y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)

lab = {}
for name, sub in (("original", "q12_h12"), ("scalefree", "q12_h12_scalefree")):
    l = pd.read_parquet(proc / "labels" / sub / "labels.parquet", columns=["query_id", "candidate_id", "query_split", "grade"])
    lab[name] = l[l.query_split == "test"].drop(columns="query_split")
pairs = lab["original"].merge(lab["scalefree"], on=["query_id", "candidate_id"], suffixes=("_o", "_s"), validate="1:1")

scores = (pd.read_parquet(base_dir / "scores_bm25.parquet")
          .merge(pd.read_parquet(base_dir / "scores_tsrag.parquet")[["query_id", "candidate_id", "TS-RAG (price)"]],
                 on=["query_id", "candidate_id"], validate="1:1")
          .merge(pd.read_parquet(base_dir / "scores_euclid_cosine.parquet")[["query_id", "candidate_id", "Euclidean (ret)"]],
                 on=["query_id", "candidate_id"], validate="1:1")
          .merge(pd.read_parquet(run_dir / "scores.parquet").rename(columns={"score": "Learned retriever"}),
                 on=["query_id", "candidate_id"], validate="1:1"))
pairs = pairs.merge(scores, on=["query_id", "candidate_id"], validate="1:1")
q_row = row_of[pairs.query_id].to_numpy()
c_row = row_of[pairs.candidate_id].to_numpy()
W = cross_rag_vectors(ret0)
pairs["Cross-RAG"] = (W[q_row] * W[c_row]).sum(1)
rv = np.sqrt((ret0 ** 2).sum(1))
pairs["Vol-match"] = -np.abs(np.log(rv[q_row] + 1e-12) - np.log(rv[c_row] + 1e-12))
pairs["Flat future first (ignores query)"] = -np.sqrt((Y[c_row] ** 2).mean(1))
pairs["_c"] = c_row
METHODS = ["Learned retriever", "BM25", "Euclidean (ret)", "TS-RAG (price)", "Cross-RAG", "Vol-match",
           "Flat future first (ignores query)"]

qids = sorted(pairs.query_id.unique())
assert len(qids) == 1000
pairs = pairs.set_index("query_id").loc[qids].reset_index()
n_pool = pairs.groupby("query_id", sort=False).size()
assert (n_pool == 500).all()
P = 500
pool_rows = pairs._c.to_numpy().reshape(1000, P)
g_o = pairs.grade_o.to_numpy(np.int8).reshape(1000, P)
g_s = pairs.grade_s.to_numpy(np.int8).reshape(1000, P)

top_plain, top_herd = {}, {}
for m in METHODS:
    S = pairs[m].to_numpy(np.float64).reshape(1000, P)
    order = np.argsort(-S, axis=1, kind="stable")
    top_plain[m] = order[:, :10]
    top50 = order[:, :50]
    sel = herd_select(Y[pool_rows[np.arange(1000)[:, None], top50]], 10)
    top_herd[m] = np.take_along_axis(top50, sel, axis=1)
    print(m, flush=True)

# compact episode table: every episode that appears as a query or in a pool
q_rows = row_of[qids].to_numpy()
used = np.unique(np.concatenate([q_rows, pool_rows.ravel()]))
idx = pd.Series(np.arange(len(used)), index=used)
obs_path = np.cumsum(ret0[used], axis=1).astype(np.float32)
fut_path = Y[used].astype(np.float32)
ep = episodes.iloc[used]
np.savez_compressed(
    out / "demo_data.npz",
    query_ep=idx[q_rows].to_numpy(np.int32),
    pool_ep=idx[pool_rows.ravel()].to_numpy(np.int32).reshape(1000, P),
    grade_original=g_o, grade_scalefree=g_s,
    obs_path=obs_path, fut_path=fut_path,
    **{f"plain__{i}": top_plain[m].astype(np.int16) for i, m in enumerate(METHODS)},
    **{f"herd50__{i}": top_herd[m].astype(np.int16) for i, m in enumerate(METHODS)},
)
meta = {"methods": METHODS, "query_ids": qids,
        "episode_id": ep.episode_id.tolist(), "ticker": ep.ticker.tolist(),
        "obs_end": ep.obs_end.astype(str).tolist(), "split": ep.split.tolist(),
        "learned_run": run_dir.name, "note": "test split, 1,000 queries x 500 candidates; ties broken by pool order"}
(out / "demo_meta.json").write_text(json.dumps(meta))
print("episodes", len(used), "->", out)
