"""Size calibration of each retriever's top-10, on val (never test).

For every val query and method, the predicted move size is the mean RMS of the top-10 candidates' known
12-step future cumulative-return paths; the actual size is the RMS of the query's own future path.
  rho          Spearman(predicted, actual) over queries (how well the retrieved set ranks move size)
  rho|own-vol  Spearman of predicted size with the part of log actual size NOT explained by the query's own
               observed volatility (linear fit on the same queries): does retrieval add size information
               beyond what the query already shows?
  bias         mean log(predicted / actual)  (< 0: the set expects smaller moves than happen)
  MALE         mean |log(predicted / actual)|
Benchmark without retrieval: "Query's own past vol" (rho only; its log ratio is not on the same scale).
Rows are reported for all val, val-B and val Q4 (top train-vol quartile). 95% CI of rho via Fisher z.

usage: python sizecal.py <si650_root> <baseline_results_dir> <runs_root> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import cross_rag_vectors

si650, base_dir, R, out = (Path(a).expanduser() for a in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
proc = si650 / "data/processed"
ep_dir = proc / "episodes/q12_h12"

ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split"]).sort_values("row")
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
rv_all = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))
q_edges = np.quantile(rv_all[(ep.split == "train").to_numpy()], [0.25, 0.5, 0.75])
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
Y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
rms = np.sqrt((Y ** 2).mean(1))
row = pd.Series(ep.row.to_numpy(), index=ep.episode_id)

L = pd.read_parquet(proc / "labels/q12_h12/labels.parquet", columns=["query_id", "candidate_id", "query_split"])
L = L[L.query_split == "val"]
S = L.merge(pd.read_parquet(base_dir / "scores_tsrag.parquet"), on=["query_id", "candidate_id"], validate="1:1") \
     .merge(pd.read_parquet(base_dir / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1") \
     .merge(pd.read_parquet(base_dir / "scores_euclid_cosine.parquet"), on=["query_id", "candidate_id"], validate="1:1")
assert len(S) == 500_000
qr, cr = row[S.query_id].to_numpy(), row[S.candidate_id].to_numpy()
S["_crow"] = cr
S["Vol-match"] = -np.abs(np.log(rv_all[qr] + 1e-12) - np.log(rv_all[cr] + 1e-12))
W = cross_rag_vectors(ret[:, :, 0])
S["Cross-RAG"] = (W[qr] * W[cr]).sum(1)
del W
S["Calm prior"] = -rv_all[cr]
S["Flat-future prior"] = -rms[cr]
RUNS = {"Bi-encoder (r4)": [R / f"round4/r4_symctx_orglv_original_s{s}" for s in range(3)],
        "LambdaMART aware": [R / "rr/lmart/rr_lmart_aware_original_s0"],
        "LambdaMART blind": [R / "rr/lmart/rr_lmart_blind_original_s0"],
        "Cross-encoder": [R / f"rr/xenc/rr_xenc_original_s{s}" for s in range(3)]}
run_cols = {}
for name, dirs in RUNS.items():
    run_cols[name] = []
    for i, d in enumerate(dirs):
        c = f"{name}#{i}"
        S = S.merge(pd.read_parquet(d / "scores.parquet").rename(columns={"score": c}),
                    on=["query_id", "candidate_id"], how="left", validate="1:1")
        run_cols[name].append(c)
METHODS = ["TS-RAG (price)", "Cross-RAG", "BM25", "Euclidean (ret)", "Vol-match", "Calm prior", "Flat-future prior"] \
    + list(run_cols)

rng = np.random.default_rng(0)
recs = []
for qid, grp in S.groupby("query_id", sort=False):
    c = grp._crow.to_numpy()
    tb = rng.permutation(len(c))
    r = {"query_id": qid, "actual": np.log(rms[row[qid]]), "own_vol": np.log(rv_all[row[qid]]),
         "q4": rv_all[row[qid]] >= q_edges[2],
         "Random": np.mean([np.log(rms[c[rng.permutation(len(c))[:10]]].mean()) for _ in range(20)])}
    for m in METHODS:
        vals = [np.log(rms[c[np.lexsort((tb, -grp[col].to_numpy()))[:10]]].mean()) for col in run_cols.get(m, [m])]
        r[m] = np.mean(vals)
    recs.append(r)
D = pd.DataFrame(recs)
D.to_csv(out / "sizecal_per_query.csv", index=False)
dates = D.query_id.str.split("_").str[1]
ud = np.sort(dates.unique())
A = set(np.random.default_rng(8).permutation(ud)[: len(ud) // 2])
D["valB"] = ~dates.isin(A)


def spearman(a, b):
    return np.corrcoef(pd.Series(np.asarray(a)).rank(), pd.Series(np.asarray(b)).rank())[0, 1]


def fisher(rho, n):
    z, h = np.arctanh(rho), 1.96 / np.sqrt(n - 3)
    return f"{rho:+.3f} [{np.tanh(z - h):+.3f}, {np.tanh(z + h):+.3f}]"


lines = []
for name, sub in [("all val", D), ("val-B", D[D.valB]), ("val Q4 (volatile queries)", D[D.q4])]:
    n = len(sub)
    b = np.polyfit(sub.own_vol, sub.actual, 1)
    resid = sub.actual - np.polyval(b, sub.own_vol)
    lines.append(f"\n=== {name}, n={n}")
    lines.append(f"  {'method':28s}{'rho [95% CI]':>26s}{'rho|own-vol [95% CI]':>28s}{'bias':>9s}{'MALE':>8s}")
    lines.append(f"  {'Query own past vol (no retr.)':28s}{fisher(spearman(sub.own_vol, sub.actual), n):>26s}")
    for m in ["Random"] + METHODS:
        lr = sub[m] - sub.actual
        lines.append(f"  {m:28s}{fisher(spearman(sub[m], sub.actual), n):>26s}"
                     f"{fisher(spearman(sub[m], resid), n):>28s}{lr.mean():+9.3f}{lr.abs().mean():8.3f}")
txt = "\n".join(lines)
print(txt)
(out / "sizecal.txt").write_text(txt)
