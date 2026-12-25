"""Faceted retrieval: several retrievers on the same query, each answering a different question, scored against
every relevance definition (val; test only with I_AM_ALLOWED_TO_SCORE_TEST=yes and --split test).

Facet retrievers (top-10 from the official 500-candidate pool, ties broken by a fixed random permutation):
  Size        Vol-match (|log RV difference|) and the learned bi-encoder (r4_symctx_orglv, seed 0)
  Shape       Cosine (ret): cosine of the 12 observed returns, blind to scale
  Same-scale  Euclidean (ret): distance of the 12 observed returns, scale included
  Context     Context-match: distance on z-scored market/time context (time of day, gap, return and RV since
              open, previous-day RV, SPY return and RV, sector return), train-split statistics
  Multi-facet round-robin over Vol-match, Cosine (ret), Euclidean (ret), Context-match until 10 distinct
              candidates (pick order size, shape, same-scale, context, size, shape, ...)
References: Random (20 draws), TS-RAG (price), Cross-RAG, BM25, Flat-future prior (ignores the query).

Metrics per query, then averaged:
  nDCG@10 orig / scale-free   graded pair relevance under the two stored label sets
  size IC     Spearman over queries of log mean RMS of the set's futures vs the query's log future RMS
  dir IC/hit  Spearman / sign agreement of the set's mean final cumulative return vs the query's
  ES skill    energy score of the set's 12-step future paths as a forecast of the query's path,
              1 - ES / ES(Random); "same-scale" on raw paths, "shape" on paths divided by their own RMS
  cov80 / width80   per step, is the query's path inside the 10th-90th percentile range of the set's 10 paths;
              averaged over the 12 steps; width = mean range in bp. Target 0.663, not 0.80: with K = 10 members and
              numpy linear-interpolated quantiles, an exchangeable draw lands inside [q10, q90] with prob 0.663
              (retrieval_metrics.COV80_TARGET; round 3 correction)
Val is split into val-A / val-B by session date (rng 8, as elsewhere); CIs are paired on val-B vs Random.
Head-to-head: per-query ES skill of each method minus the bi-encoder's and minus Euclidean's, on val-B (test: all),
95% CI from a bootstrap over session dates (2,000 draws).
--extra NAME=PATH (repeatable) adds a scored run (query_id, candidate_id, score), e.g. the rerankers; candidates it
did not score rank last.

usage: python facets.py <si650_root> <baseline_results_dir> <runs_root> <out_dir> [--split val|test] [--extra N=P ...]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import cross_rag_vectors

ap = argparse.ArgumentParser()
ap.add_argument("si650_root"), ap.add_argument("base_dir"), ap.add_argument("runs_root"), ap.add_argument("out")
ap.add_argument("--split", default="val", choices=["val", "test"])
ap.add_argument("--extra", action="append", default=[], help="NAME=PATH of a scores.parquet")
cli = ap.parse_args()
if cli.split == "test":
    assert os.environ.get("I_AM_ALLOWED_TO_SCORE_TEST") == "yes", "test is scored once, with a frozen config"
si650, base_dir, R, out = (Path(a).expanduser() for a in (cli.si650_root, cli.base_dir, cli.runs_root, cli.out))
out.mkdir(parents=True, exist_ok=True)
proc = si650 / "data/processed"
ep_dir = proc / "episodes/q12_h12"

ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split"]).sort_values("row")
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
is_train = (ep.split == "train").to_numpy()
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
r0 = np.asarray(ret[:, :, 0], dtype=np.float64)
rv_all = np.sqrt((r0 ** 2).sum(1))
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
Y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
rms = np.sqrt((Y ** 2).mean(1))
U = Y / np.where(rms > 0, rms, 1)[:, None]
row = pd.Series(ep.row.to_numpy(), index=ep.episode_id)

ctx = pd.read_parquet(ep_dir / "context_features.parquet").sort_values("row").reset_index(drop=True)
assert (ctx.row.to_numpy() == np.arange(len(ep))).all()
C = pd.DataFrame({"tod": ctx.tod_min, "gap": ctx.gap, "ret_open": ctx.ret_since_open,
                  "lrv_open": np.log(ctx.rv_since_open + 1e-6), "lrv_prev": np.log(ctx.rv_prev_day + 1e-6),
                  "spy_ret": ctx.spy_ret, "lspy_rv": np.log(ctx.spy_rv + 1e-6), "sector": ctx.sector_ret})
C = C.fillna(C[is_train].median())
C = ((C - C[is_train].mean()) / C[is_train].std()).to_numpy(np.float64)
del ctx

S = pd.read_parquet(base_dir / "scores_tsrag.parquet").merge(
    pd.read_parquet(base_dir / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1").merge(
    pd.read_parquet(base_dir / "scores_euclid_cosine.parquet"), on=["query_id", "candidate_id"], validate="1:1")
bienc = R / ("round4" if cli.split == "val" else "final") / "r4_symctx_orglv_original_s0" / "scores.parquet"
S = S.merge(pd.read_parquet(bienc).rename(columns={"score": "Bi-encoder (ours)"}),
            on=["query_id", "candidate_id"], how="left", validate="1:1")
qr, cr = row[S.query_id].to_numpy(), row[S.candidate_id].to_numpy()
S["_q"], S["_c"] = qr, cr
S["Vol-match"] = -np.abs(np.log(rv_all[qr] + 1e-12) - np.log(rv_all[cr] + 1e-12))
S["Context-match"] = -np.sqrt(((C[qr] - C[cr]) ** 2).sum(1))
W = cross_rag_vectors(ret[:, :, 0])
S["Cross-RAG"] = (W[qr] * W[cr]).sum(1)
del W
S["Flat-future prior"] = -rms[cr]
EXTRA = []
for spec in cli.extra:
    name, path = spec.split("=", 1)
    x = pd.read_parquet(Path(path).expanduser(), columns=["query_id", "candidate_id", "score"])
    S = S.merge(x.rename(columns={"score": name}), on=["query_id", "candidate_id"], how="left", validate="1:1")
    print(f"extra {name}: {S[name].notna().mean():.3f} of pairs scored", flush=True)
    S[name] = S[name].fillna(-np.inf)
    EXTRA.append(name)

FACETS = {"Vol-match": "size", "Bi-encoder (ours)": "size", "Cosine (ret)": "shape",
          "Euclidean (ret)": "same-scale", "Context-match": "context"}
REFS = ["TS-RAG (price)", "Cross-RAG", "BM25", "Flat-future prior"] + EXTRA
RR = ["Vol-match", "Cosine (ret)", "Euclidean (ret)", "Context-match"]
METHODS = list(FACETS) + ["Multi-facet (round-robin)"] + REFS

labs = {}
for name, path in [("orig", proc / "labels/q12_h12/labels.parquet"),
                   ("sf", proc / "labels/q12_h12_scalefree/labels.parquet")]:
    L = pd.read_parquet(path, columns=["query_id", "candidate_id", "query_split", "grade"])
    labs[name] = L[L.query_split == cli.split].rename(columns={"grade": f"g_{name}"}).drop(columns="query_split")
D = labs["orig"].merge(labs["sf"], on=["query_id", "candidate_id"], validate="1:1").merge(
    S, on=["query_id", "candidate_id"], validate="1:1")
assert len(D) == 500_000, len(D)
assert D["Bi-encoder (ours)"].notna().all()


def ndcg(g_sel, g_all):
    disc = 1 / np.log2(np.arange(2, 12))
    ideal = ((2.0 ** np.sort(g_all)[::-1][:10] - 1) * disc).sum()
    return ((2.0 ** g_sel - 1) * disc[:len(g_sel)]).sum() / ideal if ideal > 0 else np.nan


def energy(X, y):
    a = np.sqrt(((X - y) ** 2).sum(1)).mean()
    b = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2)).mean()
    return a - 0.5 * b


def cover(X, y):
    lo, hi = np.quantile(X, [0.1, 0.9], axis=0)
    return np.mean((y >= lo) & (y <= hi)), np.mean(hi - lo) * 1e4


rng = np.random.default_rng(0)
recs = []
for qid, grp in D.groupby("query_id", sort=False):
    q = grp._q.iat[0]
    c = grp._c.to_numpy()
    tb = rng.permutation(len(c))
    go, gs = grp.g_orig.to_numpy(), grp.g_sf.to_numpy()
    order = {m: np.lexsort((tb, -grp[m].to_numpy())) for m in set(FACETS) | set(REFS)}
    sel = {m: o[:10] for m, o in order.items()}
    picks, ptr = [], {m: 0 for m in RR}
    while len(picks) < 10:
        for m in RR:
            if len(picks) == 10:
                break
            while order[m][ptr[m]] in picks:
                ptr[m] += 1
            picks.append(order[m][ptr[m]])
    sel["Multi-facet (round-robin)"] = np.array(picks)
    base = {"query_id": qid, "act_size": np.log(rms[q]), "act_dir": Y[q, -1]}
    rand = [rng.permutation(len(c))[:10] for _ in range(20)]
    es_r = np.mean([energy(Y[c[s]], Y[q]) for s in rand])
    esu_r = np.mean([energy(U[c[s]], U[q]) for s in rand])
    for m, s in list(sel.items()) + [("Random", None)]:
        if m == "Random":
            r = {"nDCG orig": np.mean([ndcg(go[x], go) for x in rand]), "nDCG sf": np.mean([ndcg(gs[x], gs) for x in rand]),
                 "pred_size": np.mean([np.log(rms[c[x]].mean()) for x in rand]),
                 "pred_dir": np.mean([Y[c[x], -1].mean() for x in rand]), "ES": es_r, "ESu": esu_r}
            cw = np.mean([cover(Y[c[x]], Y[q]) for x in rand], 0)
        else:
            cs = c[s]
            r = {"nDCG orig": ndcg(go[s], go), "nDCG sf": ndcg(gs[s], gs), "pred_size": np.log(rms[cs].mean()),
                 "pred_dir": Y[cs, -1].mean(), "ES": energy(Y[cs], Y[q]), "ESu": energy(U[cs], U[q])}
            cw = cover(Y[cs], Y[q])
        r["cov80"], r["width80"] = cw
        recs.append({**base, "method": m, "ES_rand": es_r, "ESu_rand": esu_r, **r})

P = pd.DataFrame(recs)
P.to_csv(out / f"facets_per_query_{cli.split}.csv", index=False)
dates = P.query_id.str.split("_").str[1]
ud = np.sort(dates.unique())
A = set(np.random.default_rng(8).permutation(ud)[: len(ud) // 2])
P["half"] = np.where(dates.isin(A), "A", "B") if cli.split == "val" else "all"


def spear(a, b):
    return np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]


def summarise(sub):
    rows = {}
    for m, g in sub.groupby("method", sort=False):
        rows[m] = {"facet": FACETS.get(m, "multi" if m.startswith("Multi") else "ref"),
                   "nDCG orig": g["nDCG orig"].mean(), "nDCG sf": g["nDCG sf"].mean(),
                   "size IC": spear(g.pred_size, g.act_size), "dir IC": spear(g.pred_dir, g.act_dir),
                   "dir hit": np.mean(np.sign(g.pred_dir) == np.sign(g.act_dir)),
                   "ES skill": 1 - g.ES.mean() / g.ES_rand.mean(), "ES skill shape": 1 - g.ESu.mean() / g.ESu_rand.mean(),
                   "cov80": g.cov80.mean(), "width80 bp": g.width80.mean()}
    return pd.DataFrame(rows).T


lines = []
for half in sorted(P.half.unique()):
    T = summarise(P[P.half == half])
    T = T.loc[["Random"] + METHODS]
    lines.append(f"\n=== {cli.split} {half} (n={P[(P.half == half) & (P.method == 'Random')].shape[0]})")
    lines.append(T.to_string(float_format=lambda v: f"{v:+.4f}"))
sub = P[P.half == ("B" if cli.split == "val" else "all")]
lines.append(f"\npaired ES skill vs Random on {'val-B' if cli.split == 'val' else 'test'} "
             "(per-query 1 - ES/ES_random averaged; 95% CI):")
for m in METHODS:
    g = sub[sub.method == m]
    for col, ref, lab in [("ES", "ES_rand", "same-scale"), ("ESu", "ESu_rand", "shape")]:
        d = 1 - g[col] / g[ref]
        lines.append(f"  {m:28s} {lab:10s} {d.mean():+.4f} [{d.mean() - 1.96 * d.sem():+.4f}, {d.mean() + 1.96 * d.sem():+.4f}]")

# head-to-head: per-query same-scale ES skill, method minus reference, date-clustered bootstrap
sk = sub.assign(skill=1 - sub.ES / sub.ES_rand, date=sub.query_id.str.split("_").str[1])
wide = sk.pivot(index="query_id", columns="method", values="skill")
qdate = sk.drop_duplicates("query_id").set_index("query_id").date.loc[wide.index].to_numpy()
udates = np.unique(qdate)
idx_by_date = [np.flatnonzero(qdate == d) for d in udates]
brng = np.random.default_rng(650)
draws = [np.concatenate([idx_by_date[j] for j in brng.integers(0, len(udates), len(udates))]) for _ in range(2000)]
for ref in ["Bi-encoder (ours)", "Euclidean (ret)"]:
    lines.append(f"\nhead-to-head, same-scale ES skill minus {ref} ({'val-B' if cli.split == 'val' else 'test'}, "
                 f"{len(wide)} queries, {len(udates)} dates; 95% date-clustered CI; * = excludes 0):")
    for m in ["Random"] + METHODS:
        if m == ref:
            continue
        d = (wide[m] - wide[ref]).to_numpy()
        bs = np.array([d[x].mean() for x in draws])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        lines.append(f"  {m:28s} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]{' *' if lo > 0 or hi < 0 else ''}")
txt = "\n".join(lines)
print(txt)
(out / f"facets_{cli.split}.txt").write_text(txt)
