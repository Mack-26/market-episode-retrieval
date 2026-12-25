"""Volatility-conditioned evaluation on val (never test).

Question: do the retrievers find good volatile neighbours for volatile queries once the "calm candidates first"
shortcut is taken away?

Views (nDCG@10, plain top-10, grades unchanged, ideal DCG recomputed inside the filtered pool):
  all        every val query, full 500-candidate pool (sanity check against evaluate.py)
  Q4         queries in the top train volatility quartile (observed-window RV), full pool
  Q4+obs50   Q4 queries, only candidates whose observed-window RV is at or above that pool's median
  Q4+fut50   Q4 queries, only candidates whose (already known, historical) future RMS is at or above the pool median
  all+fut50  every query, future-RMS filter
Plus a diagnostic: for Q4 queries, the relevant share (g>=2) by within-pool quintile of candidate future RMS.

usage: python voltest.py <si650_root> <baseline_results_dir> <runs_root> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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

S = pd.read_parquet(base_dir / "scores_tsrag.parquet").merge(
    pd.read_parquet(base_dir / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1").merge(
    pd.read_parquet(base_dir / "scores_euclid_cosine.parquet"), on=["query_id", "candidate_id"], validate="1:1")
qr, cr = row[S.query_id].to_numpy(), row[S.candidate_id].to_numpy()
S["Vol-match"] = -np.abs(np.log(rv_all[qr] + 1e-12) - np.log(rv_all[cr] + 1e-12))
S["Calm prior"] = -rv_all[cr]
S["Flat-future prior"] = -rms[cr]
S["_c_obsrv"], S["_c_futrms"], S["_q_rv"] = rv_all[cr], rms[cr], rv_all[qr]

RUNS = {"Bi-encoder (r4)": [R / f"round4/r4_symctx_orglv_original_s{s}" for s in range(3)]}
for lab in ["original", "scalefree"]:
    RUNS[f"LambdaMART aware [{lab}]"] = [R / f"rr/lmart/rr_lmart_aware_{lab}_s0"]
    RUNS[f"LambdaMART blind [{lab}]"] = [R / f"rr/lmart/rr_lmart_blind_{lab}_s0"]
    RUNS[f"Cross-encoder [{lab}]"] = [R / f"rr/xenc/rr_xenc_{lab}_s{s}" for s in range(3)]
run_cols = {}
for name, dirs in RUNS.items():
    cols = []
    for i, d in enumerate(dirs):
        c = f"{name}#{i}"
        S = S.merge(pd.read_parquet(d / "scores.parquet").rename(columns={"score": c}),
                    on=["query_id", "candidate_id"], how="left", validate="1:1")
        cols.append(c)
    run_cols[name] = cols
BASE = ["BM25", "TS-RAG (price)", "Euclidean (ret)", "Vol-match", "Calm prior", "Flat-future prior"]
for b in BASE:
    assert b in S, b


def ndcg10(order, g, ideal):
    gg = g[order[:10]]
    return np.sum((2.0 ** gg - 1) / np.log2(np.arange(2, len(gg) + 2))) / ideal if ideal > 0 else np.nan


rng = np.random.default_rng(0)
rows, diag = [], []
for lab, path in [("original", proc / "labels/q12_h12/labels.parquet"),
                  ("scalefree", proc / "labels/q12_h12_scalefree/labels.parquet")]:
    L = pd.read_parquet(path, columns=["query_id", "candidate_id", "query_split", "grade"])
    L = L[L.query_split == "val"].merge(S, on=["query_id", "candidate_id"], validate="1:1")
    assert len(L) == 500_000, len(L)
    methods = [b for b in BASE] + [n for n in run_cols if "[" not in n or n.endswith(f"[{lab}]")]
    for qid, grp in L.groupby("query_id", sort=False):
        q4 = grp._q_rv.iat[0] >= q_edges[2]
        g_all = grp.grade.to_numpy()
        views = {"all": np.ones(len(grp), bool),
                 "all+fut50": grp._c_futrms.to_numpy() >= np.median(grp._c_futrms)}
        if q4:
            views |= {"Q4": np.ones(len(grp), bool),
                      "Q4+obs50": grp._c_obsrv.to_numpy() >= np.median(grp._c_obsrv),
                      "Q4+fut50": grp._c_futrms.to_numpy() >= np.median(grp._c_futrms)}
            qt = pd.qcut(grp._c_futrms.rank(method="first"), 5, labels=False).to_numpy()
            for k in range(5):
                diag.append({"labels": lab, "query_id": qid, "fut_rms_quintile": k + 1,
                             "rel_share": (g_all[qt == k] >= 2).mean()})
        for v, mask in views.items():
            sub = grp[mask]
            g = sub.grade.to_numpy()
            ideal = np.sort(g)[::-1][:10]
            ideal = np.sum((2.0 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2)))
            tb = rng.permutation(len(sub))
            base = {"labels": lab, "view": v, "query_id": qid, "rel_share": (g >= 2).mean()}
            for m in methods:
                vals = [ndcg10(np.lexsort((tb, -sub[c].to_numpy())), g, ideal) for c in run_cols.get(m, [m])]
                rows.append({**base, "method": m, "ndcg10": np.mean(vals)})
            rows.append({**base, "method": "Random",
                         "ndcg10": np.mean([ndcg10(rng.permutation(len(sub)), g, ideal) for _ in range(20)])})

P = pd.DataFrame(rows)
P.to_csv(out / "per_query.csv", index=False)
dates = P.query_id.str.split("_").str[1]
ud = np.sort(dates.unique())
A = set(np.random.default_rng(8).permutation(ud)[: len(ud) // 2])
P["half"] = np.where(dates.isin(A), "A", "B")


def ci(d):
    d = d.dropna()
    return f"{d.mean():+.4f} [{d.mean() - 1.96 * d.sem():+.4f}, {d.mean() + 1.96 * d.sem():+.4f}]"


lines = []
for lab in ["original", "scalefree"]:
    T = P[P.labels == lab].pivot_table(index="method", columns=["view", "half"], values="ndcg10", aggfunc="mean")
    n = P[(P.labels == lab) & (P.method == "Random")].groupby(["view", "half"]).size()
    share = P[(P.labels == lab) & (P.method == "Random")].groupby(["view", "half"]).rel_share.mean()
    views = ["all", "Q4", "Q4+obs50", "Q4+fut50", "all+fut50"]
    lines.append(f"\n=== {lab} labels: nDCG@10 val-A / val-B")
    lines.append("  " + " " * 30 + "".join(f"{v:>18s}" for v in views))
    lines.append("  " + f"{'n queries':30s}" + "".join(f"{n[v]['A']:>9d}{n[v]['B']:>9d}" for v in views))
    lines.append("  " + f"{'share g>=2 in pool':30s}" + "".join(f"{share[v]['A']:9.3f}{share[v]['B']:9.3f}" for v in views))
    order = ["Random"] + BASE + [m for m in run_cols if m in T.index]
    for m in order:
        if m in T.index:
            lines.append("  " + f"{m:30s}" + "".join(f"{T.loc[m, (v, 'A')]:9.4f}{T.loc[m, (v, 'B')]:9.4f}" for v in views))
    W = P[(P.labels == lab)].pivot_table(index=["view", "query_id", "half"], columns="method", values="ndcg10")
    for v in ["Q4+obs50", "Q4+fut50"]:
        w = W.loc[v]
        wb = w[w.index.get_level_values("half") == "B"]
        lines.append(f"  val-B paired diffs, {v}:")
        for m in [c for c in order if c in wb and c not in ("Random", "Euclidean (ret)")]:
            lines.append(f"    {m:30s} - Euclidean (ret): {ci(wb[m] - wb['Euclidean (ret)'])}")
        lines.append(f"    {'Euclidean (ret)':30s} - Random:          {ci(wb['Euclidean (ret)'] - wb['Random'])}")
D = pd.DataFrame(diag).groupby(["labels", "fut_rms_quintile"]).rel_share.mean().unstack(0)
lines.append("\n=== Q4 val queries: share of candidates with grade>=2, by within-pool quintile of candidate future RMS (1 = calmest)")
lines.append(D.round(3).to_string())
txt = "\n".join(lines)
print(txt)
(out / "voltest.txt").write_text(txt)
