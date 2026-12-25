"""Two-stage retrieval, stage 2a: LambdaMART reranker over the stage-1 hybrid union (rr_features.py).

Fit on the reranker fit pool (8,000 train queries, Oct-Dec 2024: the bi-encoder never trained on them). Tune on
val-A (the official val queries whose session dates fall in the first half of default_rng(8).permutation(dates), the
split used since round 8), report val-B. Feature sets:
  aware   first-stage scores and ranks + query-vs-candidate differences + query context (the reranker)
  stage1  first-stage scores and ranks only (what the reranker adds beyond fusing stage-1 signals)
  blind   candidate-only columns (c_*): the query-blind control; it may only learn which candidates are "good for all"
Labels: original or scalefree grades (gain 2^g - 1, LightGBM lambdarank, ndcg@10).

Scores for evaluate.py: a union candidate gets its reranker score; a candidate outside the union is placed below every
union candidate, in order of its best stage-1 rank. Writes <out>/<name>_<labels>_s0/{scores.parquet, run.json}.

python rr_lambdamart.py <feat_dir> <out_dir> --features aware --labels original            # tune on val-A, write val
python rr_lambdamart.py <feat_dir> <out_dir> --frozen FILE --final-dir DIR                 # test, gated, once
"""
import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("feat_dir")
ap.add_argument("out_dir")
ap.add_argument("--features", choices=["aware", "stage1", "blind"])
ap.add_argument("--labels", choices=["original", "scalefree"])
ap.add_argument("--frozen", help="json with the val-A picks; with --final-dir scores the test pools (gated)")
ap.add_argument("--final-dir")
cli = ap.parse_args()
feat_dir, out_dir = Path(cli.feat_dir).expanduser(), Path(cli.out_dir).expanduser()
out_dir.mkdir(parents=True, exist_ok=True)

fit = pd.read_parquet(feat_dir / "rr_features_fit.parquet")
off = pd.read_parquet(feat_dir / "rr_features_official.parquet")
cols = list(fit.columns)
STAGE1 = [c for c in cols if c.startswith(("s_", "rank_"))]
PAIR = [c for c in cols if c.startswith(("d_", "ad_", "q_")) or c in ("same_ticker", "same_type", "log_age_days")]
BLIND = [c for c in cols if c.startswith("c_")]
FEATS = {"aware": STAGE1 + PAIR, "stage1": STAGE1, "blind": BLIND}
assert not set(FEATS["aware"]) & set(BLIND)

val = off[off.query_split == "val"].reset_index(drop=True)
dates = val.query_id.str.split("_").str[1]
ud = np.sort(dates.unique())
A_dates = set(np.random.default_rng(8).permutation(ud)[: len(ud) // 2])
inA = dates.isin(A_dates).to_numpy()


def groups(df):
    return df.groupby("query_id", sort=False).size().to_numpy()


def _dcg10(s, g):
    o = np.argsort(-s, kind="stable")[:10]
    return ((2.0 ** g[o] - 1) / np.log2(np.arange(2, len(o) + 2))).sum()


def dcg10(df, score, gcol):
    """Mean DCG@10 over the queries' union lists (the ideal is the same for every method, so it ranks configs)."""
    return df.assign(_s=score).groupby("query_id", sort=False).apply(
        lambda g: _dcg10(g._s.to_numpy(), g[gcol].to_numpy()), include_groups=False).mean()


def train(feats, gcol, params, n_rounds, valid=None):
    ds = lgb.Dataset(fit[feats], label=fit[gcol], group=groups(fit), free_raw_data=False)
    p = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "label_gain": [0, 1, 3, 7],
         "learning_rate": 0.05, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
         "lambdarank_truncation_level": 20, "verbose": -1, "seed": 0, "num_threads": os.cpu_count() or 4, **params}
    kw = {}
    if valid is not None:
        vd = lgb.Dataset(valid[feats], label=valid[gcol], group=groups(valid), reference=ds)
        kw = {"valid_sets": [vd], "callbacks": [lgb.early_stopping(100, verbose=False)]}
    return lgb.train(p, ds, num_boost_round=n_rounds, **kw)


def pool_pairs(split):
    """All 500 pairs of the official pools of a split, with each pair's best stage-1 rank."""
    lab = pd.read_parquet(Path.home() / "SI650_intraday_retrieval/data/processed/labels/q12_h12/labels.parquet",
                          columns=["query_id", "candidate_id", "query_split"])
    lab = lab[lab.query_split == split][["query_id", "candidate_id"]]
    rk = off[off.query_split == split][["query_id", "candidate_id", "rank_bienc", "rank_eu_ret", "rank_bm25"]]
    lab = lab.merge(rk, on=["query_id", "candidate_id"], how="left", validate="1:1")
    lab["best_rank"] = lab[["rank_bienc", "rank_eu_ret", "rank_bm25"]].min(1).fillna(500) + 100  # non-union: >= 100
    return lab[["query_id", "candidate_id", "best_rank"]]


def write_run(name, labels, df_union, s, split_pairs, run_root, extra):
    d = run_root / f"{name}_{labels}_s0"
    d.mkdir(parents=True, exist_ok=True)
    u = df_union[["query_id", "candidate_id"]].copy()
    u["score"] = (s - s.min() + 1.0).astype(np.float64)  # every union score >= 1
    allp = split_pairs.merge(u, on=["query_id", "candidate_id"], how="left", validate="1:1")
    miss = allp.score.isna()
    allp.loc[miss, "score"] = -allp.loc[miss, "best_rank"].to_numpy() / 1000.0  # < 0: below every union pair
    f = d / "scores.parquet"
    assert not f.exists(), f"{f} exists"
    allp[["query_id", "candidate_id", "score"]].to_parquet(f, index=False)
    (d / "run.json").write_text(json.dumps({"name": name, "labels": labels, "seed": 0,
                                            "args": {"exp": name, "labels": labels, "seed": 0}, **extra}, indent=1))
    return d


if cli.final_dir:
    assert os.environ.get("I_AM_ALLOWED_TO_SCORE_TEST") == "yes", "the reranker test pass is gated"
    fz = json.loads(Path(cli.frozen).read_text())
    test = off[off.query_split == "test"].reset_index(drop=True)
    pp = pool_pairs("test")
    for e in fz["lambdamart"]:
        m = train(FEATS[e["features"]], e["gcol"], e["params"], e["best_iter"])
        write_run(f"rr_lmart_{e['features']}", e["labels"], test, m.predict(test[FEATS[e["features"]]]), pp,
                  Path(cli.final_dir).expanduser(), {"frozen": cli.frozen, **e})
        print("scored test:", e["features"], e["labels"], flush=True)
    raise SystemExit

gcol = {"original": "grade", "scalefree": "grade_sf"}[cli.labels]
feats = FEATS[cli.features]
A = val[inA].reset_index(drop=True)
GRID = [{"num_leaves": nl, "min_data_in_leaf": md} for nl in (15, 63) for md in (100, 500)]
res = []
for prm in GRID:
    m = train(feats, gcol, prm, 3000, valid=A)
    sA = dcg10(A, m.predict(A[feats], num_iteration=m.best_iteration), gcol)
    res.append({"params": prm, "best_iter": int(m.best_iteration), "valA_union_dcg10": float(sA)})
    print(cli.features, cli.labels, prm, "iter", m.best_iteration, "val-A DCG@10", round(sA, 4), flush=True)
best = max(res, key=lambda r: r["valA_union_dcg10"])
m = train(feats, gcol, best["params"], best["best_iter"])
imp = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
d = write_run(f"rr_lmart_{cli.features}", cli.labels, val, m.predict(val[feats]), pool_pairs("val"), out_dir,
              {"features": cli.features, "gcol": gcol, "params": best["params"], "best_iter": best["best_iter"],
               "grid": res})
imp.round(1).to_csv(d / "feature_gain.csv")
print("picked", best, "->", d, "\ntop features by gain:\n", imp.head(12).round(1).to_string(), flush=True)
