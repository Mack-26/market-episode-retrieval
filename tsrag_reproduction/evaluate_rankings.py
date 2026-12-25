"""Evaluate episode rankers against the SI650 relevance labels, overall and by query volatility.

Rankers (scores per labelled (query, candidate) pair, higher = more similar):
  TS-RAG (price), TS-RAG (ret)   scores_tsrag.parquet  (tsrag_episode_retrieval.py)
  BM25                           scores_bm25.parquet   (bm25_episode_retrieval.py)
  Vol-match                      diagnostic: -|log rv_q - log rv_c|, rv = sqrt(sum of the
                                 observed squared bar returns); measures how much of a label
                                 set is explained by matching observed volatility alone
  Random                         mean over N_RANDOM seeded permutations
Ties are broken by a seeded random order.

Label sets (same pairs): <tag> (original RMSE) and <tag>_scalefree (scalefree_labels.py).
Metrics per query over its candidate pool: nDCG@k (gain 2^grade - 1, log2 discount, ideal =
best ordering of the pool; undefined if no candidate has grade >= 1) and Recall@k (share of
grade >= 2 candidates in the top k; undefined if there are none).
Volatility quartiles: query rv cut at the quartiles of rv over all TRAIN episodes.

Run (CPU): python evaluate_rankings.py <si650_root> <results_dir> [--processed-dir P --tag T]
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
QUARTILES = ["Q1 (calmest)", "Q2", "Q3", "Q4 (most volatile)"]

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("results_dir")
ap.add_argument("--processed-dir", help="default: <si650_root>/data/processed")
ap.add_argument("--tag", default="q12_h12", help="episode / label directory name")
cli = ap.parse_args()
si650, res = Path(cli.si650_root).expanduser(), Path(cli.results_dir).expanduser()
proc = Path(cli.processed_dir).expanduser() if cli.processed_dir else si650 / "data/processed"
ep_dir = proc / "episodes" / cli.tag
LABEL_SETS = {"original": cli.tag, "scalefree": f"{cli.tag}_scalefree"}

scores = pd.read_parquet(res / "scores_tsrag.parquet").merge(
    pd.read_parquet(res / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1")
episodes = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split"])
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
rv_all = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))
rv = pd.Series(rv_all[episodes.row.to_numpy()], index=episodes.episode_id)
q_edges = np.quantile(rv[(episodes.split == "train").to_numpy()], [0.25, 0.5, 0.75])
log_rv = np.log(rv + 1e-12)
scores["Vol-match"] = -np.abs(log_rv[scores.query_id].to_numpy() - log_rv[scores.candidate_id].to_numpy())
methods = ["TS-RAG (price)", "TS-RAG (ret)", "BM25", "Vol-match"]


def metrics(order, grade, ideal_dcg, n_rel):
    g = grade[order]
    r = {}
    for k in KS:
        dcg = np.sum((2.0 ** g[:k] - 1) / np.log2(np.arange(2, k + 2)))
        r[f"ndcg@{k}"] = dcg / ideal_dcg[k] if ideal_dcg[k] > 0 else np.nan
        r[f"recall@{k}"] = (g[:k] >= RELEVANT_GRADE).sum() / n_rel if n_rel else np.nan
    return r


def paired(w, m, mask=None):
    d = (w[m] - w["Random"])
    d = (d[mask] if mask is not None else d).dropna()
    return {"diff": d.mean(), "ci_low": d.mean() - 1.96 * d.sem(), "ci_high": d.mean() + 1.96 * d.sem(), "n": len(d)}


summary = {"tag": cli.tag, "n_episodes": episodes.split.value_counts().to_dict(),
           "train_rv_quartile_edges": q_edges.tolist()}
for set_name, set_dir in LABEL_SETS.items():
    labels = pd.read_parquet(proc / "labels" / set_dir / "labels.parquet")
    labels = labels[labels.query_split.isin(["val", "test"])].merge(
        scores, on=["query_id", "candidate_id"], validate="1:1")
    rng = np.random.default_rng(SEED)
    rows = []
    for qid, grp in labels.groupby("query_id", sort=False):
        grade = grp.grade.to_numpy()
        ideal = np.sort(grade)[::-1]
        ideal_dcg = {k: np.sum((2.0 ** ideal[:k] - 1) / np.log2(np.arange(2, k + 2))) for k in KS}
        n_rel = int((grade >= RELEVANT_GRADE).sum())
        base = {"query_id": qid, "query_split": grp.query_split.iat[0], "pool": len(grade), "n_relevant": n_rel,
                "n_grade3": int((grade == 3).sum()), "query_rv": rv[qid],
                "vol_quartile": QUARTILES[int(np.searchsorted(q_edges, rv[qid]))]}
        tiebreak = rng.permutation(len(grade))
        for m in methods:
            order = np.lexsort((tiebreak, -grp[m].to_numpy()))
            rows.append({**base, "method": m, **metrics(order, grade, ideal_dcg, n_rel)})
        rand = [metrics(rng.permutation(len(grade)), grade, ideal_dcg, n_rel) for _ in range(N_RANDOM)]
        rows.append({**base, "method": "Random", **pd.DataFrame(rand).mean().to_dict()})
    pq = pd.DataFrame(rows)
    pq.to_csv(res / f"per_query_{set_name}.csv", index=False)

    cols = [c for c in pq.columns if "@" in c]
    overall = pq.groupby(["query_split", "method"])[cols].mean()
    out = {"overall": {f"{s}|{m}": v for (s, m), v in overall.to_dict("index").items()}}
    print(f"\n===== {cli.tag} | labels: {set_name} ({set_dir}) =====")
    print(overall.round(4).to_string())
    for split in ("val", "test"):
        sp = pq[pq.query_split == split]
        by_q = sp.pivot_table(index="vol_quartile", columns="method", values="ndcg@10", aggfunc="mean")
        qinfo = sp[sp.method == "Random"]
        pool = qinfo.groupby("vol_quartile")[["n_grade3", "n_relevant"]].mean().assign(
            n_queries=qinfo.vol_quartile.value_counts().sort_index())
        w = sp.pivot(index="query_id", columns="method", values="ndcg@10")
        q4 = (qinfo.set_index("query_id").vol_quartile == QUARTILES[-1]).reindex(w.index)
        vs_rand = {m: paired(w, m) for m in methods}
        vs_rand_q4 = {m: paired(w, m, q4) for m in methods}
        print(f"\n{split} nDCG@10 by query volatility quartile:")
        print(by_q[["Random"] + methods].round(4).to_string())
        print(f"{split} relevant candidates per query by quartile (pool {int(qinfo.pool.mean())}):")
        print(pool.round(1).to_string())
        print(f"{split} nDCG@10 minus Random (paired, 95% CI), all queries | Q4 only:")
        print(pd.concat([pd.DataFrame(vs_rand).T, pd.DataFrame(vs_rand_q4).T.add_suffix("_Q4")], axis=1)
              .round(4).to_string())
        out[split] = {"ndcg10_by_quartile": by_q.to_dict("index"), "pool_by_quartile": pool.to_dict("index"),
                      "vs_random": vs_rand, "vs_random_Q4": vs_rand_q4,
                      "n_queries": int(qinfo.query_id.nunique()), "pool_size": float(qinfo.pool.mean())}
    summary[set_name] = out

with open(res / "ranking_summary.json", "w") as f:
    json.dump({"definition": __doc__, **summary}, f, indent=2, default=float)
