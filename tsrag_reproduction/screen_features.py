"""Screen candidate relevance features on VAL queries (test stays untouched).

Each feature f becomes a single-feature ranker: score(q, c) = -|f(q) - f(c)| (on log f for the
positive volatility features), i.e. "rank candidates whose f is closest to the query's first".
A pair with a missing f on either side is ranked last. For reference the existing rankers
(TS-RAG (price), BM25) are scored the same way from results_episode/scores_*.parquet.

Scored against both label sets (q12_h12, q12_h12_scalefree) with the metrics of
evaluate_rankings.py (nDCG@10, gain 2^grade - 1; seeded random tie-breaking). Reported: mean
val nDCG@10, its paired difference from Random (mean of 50 seeded permutations) with a normal
95% CI, and the same difference on the most volatile quartile of queries (train quartile edges).

Run (CPU): python screen_features.py <si650_root> <results_dir> [--processed-dir P --tag T]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

K = 10
N_RANDOM = 50
SEED = 650
LOG_FEATURES = {"rv_since_open", "rv_prev_day", "rv_prev_5d", "win_rv", "spy_rv"}

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("results_dir")
ap.add_argument("--processed-dir", help="default: <si650_root>/data/processed")
ap.add_argument("--tag", default="q12_h12", help="episode / label directory name")
cli = ap.parse_args()
si650, res = Path(cli.si650_root).expanduser(), Path(cli.results_dir).expanduser()
proc = Path(cli.processed_dir).expanduser() if cli.processed_dir else si650 / "data/processed"
ep_dir = proc / "episodes" / cli.tag
ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split"])
ctx = pd.read_parquet(ep_dir / "context_features.parquet")
assert (ctx.row.to_numpy() == ep.row.to_numpy()).all()
features = [c for c in ctx.columns if c != "row"]
LABEL_SETS = {"original": cli.tag, "scalefree": f"{cli.tag}_scalefree"}
F = ctx[features].to_numpy(np.float64, copy=True)
for j, f in enumerate(features):
    if f in LOG_FEATURES:
        F[:, j] = np.log(np.maximum(F[:, j], 1e-12))
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
rv_edge = np.quantile(ctx.win_rv.to_numpy()[(ep.split == "train").to_numpy()], 0.75)
ref = pd.read_parquet(res / "scores_tsrag.parquet", columns=["query_id", "candidate_id", "TS-RAG (price)"]).merge(
    pd.read_parquet(res / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1")
rankers = features + ["TS-RAG (price)", "BM25"]


def ndcg(order, grade, idcg):
    g = grade[order[:K]]
    return np.sum((2.0 ** g - 1) / np.log2(np.arange(2, K + 2))) / idcg


tables = {}
for set_name, set_dir in LABEL_SETS.items():
    lab = pd.read_parquet(proc / "labels" / set_dir / "labels.parquet")
    lab = lab[lab.query_split == "val"].merge(ref, on=["query_id", "candidate_id"], validate="1:1")
    rng = np.random.default_rng(SEED)
    rows = []
    for qid, grp in lab.groupby("query_id", sort=False):
        grade = grp.grade.to_numpy()
        idcg = np.sum((2.0 ** np.sort(grade)[::-1][:K] - 1) / np.log2(np.arange(2, K + 2)))
        if idcg == 0:
            continue
        qr, cr = row_of[qid], row_of[grp.candidate_id].to_numpy()
        tie = rng.permutation(len(grade))
        rec = {"query_id": qid, "volatile": F[qr, features.index("win_rv")] > np.log(rv_edge),
               "Random": np.mean([ndcg(rng.permutation(len(grade)), grade, idcg) for _ in range(N_RANDOM)])}
        for j, f in enumerate(features):
            sc = -np.abs(F[cr, j] - F[qr, j])
            sc = np.where(np.isnan(sc), -np.inf, sc)
            rec[f] = ndcg(np.lexsort((tie, -sc)), grade, idcg)
        for m in ("TS-RAG (price)", "BM25"):
            rec[m] = ndcg(np.lexsort((tie, -grp[m].to_numpy())), grade, idcg)
        rows.append(rec)
    pq = pd.DataFrame(rows)
    out = []
    for m in rankers:
        d, dv = pq[m] - pq.Random, (pq[m] - pq.Random)[pq.volatile]
        out.append({"ranker": m, "ndcg@10": pq[m].mean(), "vs_random": d.mean(),
                    "ci_low": d.mean() - 1.96 * d.sem(), "ci_high": d.mean() + 1.96 * d.sem(),
                    "vs_random_Q4": dv.mean(), "Q4_ci_low": dv.mean() - 1.96 * dv.sem(),
                    "Q4_ci_high": dv.mean() + 1.96 * dv.sem()})
    t = pd.DataFrame(out).sort_values("vs_random", ascending=False)
    t.to_csv(res / f"feature_screen_{set_name}.csv", index=False)
    tables[set_name] = t
    print(f"\n===== {set_name} labels, VAL ({len(pq)} queries, {int(pq.volatile.sum())} in Q4); "
          f"Random nDCG@10 = {pq.Random.mean():.4f} =====")
    print(t.round(4).to_string(index=False))
