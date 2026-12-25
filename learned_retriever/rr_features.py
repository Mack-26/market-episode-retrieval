"""Two-stage retrieval, stage 1 + reranker features.

Stage 1 (hybrid candidate generation): for each query, the union of the top-K (default 100) of its 500-candidate pool
under three first-stage retrievers: the frozen bi-encoder (r4_symctx_orglv seed 0), Euclidean distance on the 12
observed returns, and BM25. Recall@K of the relevant candidates (grade >= 2) is reported for each and for the union.

Features of every union pair (decision-time information only; no candidate future is used anywhere):
  first-stage scores and their within-pool ranks (bi-encoder, BM25, Euclidean ret / all, cosine ret / all, Cross-RAG)
  query-vs-candidate differences of volatility, time of day, context features (log ratios for vol-type columns),
  same ticker, same instrument type (index fund vs stock), log candidate age
  query context (its own volatility, time of day, minutes to close, market volatility)
Candidate-only columns (prefix c_) are written too, for the query-blind control only.

python rr_features.py <si650_root> official <out_dir>   # the labelled val + test pools (1,000 queries each)
python rr_features.py <si650_root> fit|ce <out_dir>     # reranker pools from rr_pools.py (runs/rr/<name>)
writes <out_dir>/rr_features_<pool>.parquet and <out_dir>/rr_stage1_<pool>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

K = 100
INDEX_FUNDS = {"SPY", "QQQ", "IWM"}
si650, POOL, out = Path(sys.argv[1]).expanduser(), sys.argv[2], Path(sys.argv[3]).expanduser()
out.mkdir(parents=True, exist_ok=True)
proc = si650 / "data/processed"
ep_dir = proc / "episodes/q12_h12"
R = Path.home() / "learned_retriever/runs"
BASE = Path.home() / "TS-RAG-repo/results_episode"

ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "ticker", "obs_end", "row"]).sort_values("row")
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
Xs = np.load(ep_dir / "features_scaled.npy", mmap_mode="r")
ret0 = np.asarray(np.load(ep_dir / "features_raw.npy", mmap_mode="r")[:, :, 0], dtype=np.float64)
ctx = pd.read_parquet(ep_dir / "context_features.parquet").sort_values("row").reset_index(drop=True)
assert (ctx.row.to_numpy() == np.arange(len(ep))).all()
obs_t = ((ep.obs_end - pd.Timestamp("2020-01-01", tz="UTC")).dt.total_seconds() / 86400.0).to_numpy()  # days
tick = ep.ticker.astype(str).to_numpy()
is_fund = np.isin(tick, list(INDEX_FUNDS))

if POOL == "official":
    lab = pd.read_parquet(proc / "labels/q12_h12/labels.parquet", columns=["query_id", "candidate_id", "query_split", "grade"])
    sf = pd.read_parquet(proc / "labels/q12_h12_scalefree/labels.parquet", columns=["query_id", "candidate_id", "grade"])
    lab = lab[lab.query_split.isin(["val", "test"])].merge(sf.rename(columns={"grade": "grade_sf"}),
                                                           on=["query_id", "candidate_id"], validate="1:1")
    bienc = pd.read_parquet(R / "final/r4_symctx_orglv_original_s0/scores.parquet")
    bm25 = pd.read_parquet(BASE / "scores_bm25.parquet")
else:
    P = R / "rr" / POOL
    lab = pd.read_parquet(P / "processed/labels/q12_h12/labels.parquet",
                          columns=["query_id", "candidate_id", "query_split", "grade", "grade_sf"])
    bienc = pd.read_parquet(R / f"round4/r4_symctx_orglv_original_s0/scores_rr_{POOL}.parquet")
    bm25 = pd.read_parquet(P / "baselines/scores_bm25.parquet")
df = (lab.merge(bienc.rename(columns={"score": "s_bienc"}), on=["query_id", "candidate_id"], validate="1:1")
      .merge(bm25.rename(columns={"BM25": "s_bm25"}), on=["query_id", "candidate_id"], validate="1:1"))
assert len(df) == len(lab), "stage-1 scores missing for some pairs"
df = df.sort_values(["query_id", "candidate_id"], kind="stable").reset_index(drop=True)
n_per = df.groupby("query_id", sort=False).size()
assert (n_per == 500).all()
q = row_of[df.query_id].to_numpy()
c = row_of[df.candidate_id].to_numpy()


def pairwise(fn, chunk=1_000_000):
    o = np.empty(len(q), dtype=np.float64)
    for s in range(0, len(q), chunk):
        o[s:s + chunk] = fn(q[s:s + chunk], c[s:s + chunk])
    return o


def flat(rows, chans):
    return np.asarray(Xs[rows][:, :, chans], dtype=np.float64).reshape(len(rows), -1)


def cos(a, b):
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    return (a * b).sum(1) / np.where(na * nb > 0, na * nb, 1)


ALL, RET = [0, 1, 2, 3, 4], [0]
df["s_eu_ret"] = pairwise(lambda a, b: -np.linalg.norm(flat(a, RET) - flat(b, RET), axis=1))
df["s_eu_all"] = pairwise(lambda a, b: -np.linalg.norm(flat(a, ALL) - flat(b, ALL), axis=1))
df["s_cos_ret"] = pairwise(lambda a, b: cos(flat(a, RET), flat(b, RET)))
df["s_cos_all"] = pairwise(lambda a, b: cos(flat(a, ALL), flat(b, ALL)))
cum = np.cumsum(ret0, axis=1)
lo, hi = cum.min(1, keepdims=True), cum.max(1, keepdims=True)
mm = np.where(hi - lo > 0, (cum - lo) / np.where(hi - lo > 0, hi - lo, 1), 0.0)
W = mm / np.where(np.linalg.norm(mm, axis=1, keepdims=True) > 0, np.linalg.norm(mm, axis=1, keepdims=True), 1)
df["s_crossrag"] = pairwise(lambda a, b: (W[a] * W[b]).sum(1))

if POOL == "official":
    # the recomputed Euclidean / cosine must equal the stored proposal baselines
    st = pd.read_parquet(BASE / "scores_euclid_cosine.parquet")
    chk = df[["query_id", "candidate_id", "s_eu_ret", "s_cos_all"]].merge(st, on=["query_id", "candidate_id"], validate="1:1")
    for a, b in (("s_eu_ret", "Euclidean (ret)"), ("s_cos_all", "Cosine (all)")):
        gap = float(np.max(np.abs(chk[a] - chk[b])))
        print(f"check {a} vs stored {b}: max abs diff {gap:.2e}", flush=True)
        assert gap < 1e-3

# within-pool ranks (0 = best; ties by pool order) and the stage-1 union
G = len(n_per)
STAGE1 = {"bienc": "s_bienc", "eu_ret": "s_eu_ret", "bm25": "s_bm25"}
for name, col in {**STAGE1, "eu_all": "s_eu_all", "cos_all": "s_cos_all", "crossrag": "s_crossrag"}.items():
    S = df[col].to_numpy().reshape(G, 500)
    r = np.empty_like(S, dtype=np.int32)
    np.put_along_axis(r, np.argsort(-S, axis=1, kind="stable"), np.arange(500, dtype=np.int32)[None], axis=1)
    df[f"rank_{name}"] = r.ravel()
union = np.zeros(len(df), bool)
for name in STAGE1:
    union |= df[f"rank_{name}"].to_numpy() < K
df["in_union"] = union

# stage-1 recall@K of relevant candidates, per split and label set
rec = {}
for split, sp in df.groupby("query_split"):
    for gcol in ("grade", "grade_sf"):
        rel = sp[gcol].to_numpy() >= 2
        qid = sp.query_id.to_numpy()
        nrel = pd.Series(rel).groupby(qid).sum()
        ok = nrel > 0
        r = {}
        for name in list(STAGE1) + ["union"]:
            hit = (sp.in_union.to_numpy() if name == "union" else sp[f"rank_{name}"].to_numpy() < K) & rel
            r[name] = float((pd.Series(hit).groupby(qid).sum()[ok] / nrel[ok]).mean())
        r["union_size_mean"] = float(sp.groupby("query_id").in_union.sum().mean())
        r["random_expected"] = K / 500
        rec[f"{split}|{gcol}"] = r
print(json.dumps(rec, indent=1), flush=True)
(out / f"rr_stage1_{POOL}.json").write_text(json.dumps(rec, indent=1))

df = df[df.in_union].reset_index(drop=True)
q = row_of[df.query_id].to_numpy()
c = row_of[df.candidate_id].to_numpy()
rv = np.sqrt((ret0 ** 2).sum(1))
lrv = np.log(rv + 1e-7)
F = {}
F["d_logrv"] = lrv[c] - lrv[q]
F["ad_logrv"] = np.abs(F["d_logrv"])
F["d_tod"] = ctx.tod_min.to_numpy()[c] - ctx.tod_min.to_numpy()[q]
F["ad_tod"] = np.abs(F["d_tod"])
F["same_ticker"] = (tick[c] == tick[q]).astype(np.float64)
F["same_type"] = (is_fund[c] == is_fund[q]).astype(np.float64)
F["log_age_days"] = np.log1p(np.maximum(obs_t[q] - obs_t[c], 0))
VOLC = ["rv_since_open", "rv_prev_day", "rv_prev_5d", "win_rv", "spy_rv"]
LEVC = ["ret_since_open", "gap", "win_ret", "spy_ret", "rel_ret", "sector_ret", "trend", "mom_last3", "ac1",
        "pos_in_range", "vol_abn"]
for col in VOLC:
    v = np.log(ctx[col].to_numpy() + 1e-7)
    F[f"d_log_{col}"] = v[c] - v[q]
for col in LEVC:
    v = ctx[col].to_numpy()
    F[f"d_{col}"] = v[c] - v[q]
F["q_logrv"] = lrv[q]
F["q_tod"] = ctx.tod_min.to_numpy()[q]
F["q_min_to_close"] = ctx.min_to_close.to_numpy()[q]
F["q_log_spy_rv"] = np.log(ctx.spy_rv.to_numpy()[q] + 1e-7)
F["q_log_rv_prev_day"] = np.log(ctx.rv_prev_day.to_numpy()[q] + 1e-7)
F["q_is_fund"] = is_fund[q].astype(np.float64)
# candidate-only columns: for the query-blind control, never for the query-aware rerankers
F["c_logrv"] = lrv[c]
F["c_tod"] = ctx.tod_min.to_numpy()[c]
F["c_is_fund"] = is_fund[c].astype(np.float64)
for col in VOLC:
    F[f"c_log_{col}"] = np.log(ctx[col].to_numpy()[c] + 1e-7)
for col in LEVC:
    F[f"c_{col}"] = ctx[col].to_numpy()[c]
for k, v in F.items():
    df[k] = np.asarray(v, dtype=np.float32)
for col in [x for x in df.columns if x.startswith("s_")]:
    df[col] = df[col].astype(np.float32)
df.to_parquet(out / f"rr_features_{POOL}.parquet", index=False)
print(f"wrote {len(df):,} union pairs, {df.query_id.nunique():,} queries -> {out}", flush=True)
