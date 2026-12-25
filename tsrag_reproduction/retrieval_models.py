"""Classic IR retrieval models on the episode-ranking task, built from the stored ranker scores.

All parameters are the textbook defaults, fixed in advance (no tuning):
  RRF (BM25 + TS-RAG)            reciprocal rank fusion, score = sum_r 1 / (60 + rank_r)
  RRF (BM25 + TS-RAG + Vol)      the same with Vol-match as a third ranking
  BM25 -> TS-RAG (top 100)       two-stage: BM25 picks its top 100, TS-RAG (price) re-ranks them;
                                 the rest keep BM25 order below
  BM25 + Rocchio PRF             pseudo-relevance feedback in BM25 term space:
                                 q' = 1.0 * q + 0.75 * mean(query vectors of BM25's top 10), then
                                 BM25-style scoring W_d . q'
  BM25 + MMR (lambda 0.7)        maximal marginal relevance over BM25's top 50: greedily pick
                                 argmax 0.7 * rel(d) - 0.3 * max_sim(d, picked), rel = BM25 score
                                 min-max scaled within the pool, sim = cosine of BM25 term vectors;
                                 the rest keep BM25 order
References: BM25, TS-RAG (price), Random.
Metrics: nDCG@10 and Recall@10 (rank_utils), paired difference vs BM25 and vs Random, and top-10
diversity: distinct tickers, distinct sessions, and the mean pairwise scale-free distance of the
top-10 candidates' futures (higher = more varied outcomes; evaluation only).

Run (CPU): python retrieval_models.py <si650_root> <results_dir> [--processed-dir P --tag T]
"""
import argparse

import numpy as np
import pandas as pd

from rank_utils import SEED, EpisodeData, bm25_term_weights, ndcg, order_by, paired_vs, recall

RRF_K = 60
STAGE1 = 100
PRF_K, PRF_ALPHA, PRF_BETA = 10, 1.0, 0.75
MMR_POOL, MMR_LAMBDA = 50, 0.7
N_RANDOM = 20

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("results_dir")
ap.add_argument("--processed-dir")
ap.add_argument("--tag", default="q12_h12")
cli = ap.parse_args()
data = EpisodeData(cli.si650_root, cli.results_dir, cli.tag, cli.processed_dir)

base = data.labels("original")
rows_needed = np.unique(np.concatenate([base.q_row.to_numpy(), base.c_row.to_numpy()]))
W, Qv = bm25_term_weights(data.ep_dir, data.ep, rows_needed)
pos = pd.Series(np.arange(len(rows_needed)), index=rows_needed)
Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
ticker = data.ep.ticker.to_numpy()
session = data.ep.session_date.astype(str).to_numpy()

# future shapes (scale-free) for the outcome-diversity measure
y = data.y
r = np.sqrt((y ** 2).mean(1, keepdims=True))
z = np.where(r > 0, y / np.where(r > 0, r, 1.0), 0.0)  # flat future -> z = 0


def ranks(score, tie):
    r = np.empty(len(score))
    r[order_by(score, tie)] = np.arange(1, len(score) + 1)
    return r


def rankings(grp, tie):
    """Candidate orderings (indices into grp) for every method."""
    q = pos[grp.q_row.iat[0]]
    c = pos[grp.c_row.to_numpy()].to_numpy()
    bm, ts, vm = grp["BM25"].to_numpy(), grp["TS-RAG (price)"].to_numpy(), grp["Vol-match"].to_numpy()
    r_bm, r_ts, r_vm = ranks(bm, tie), ranks(ts, tie), ranks(vm, tie)
    out = {"BM25": order_by(bm, tie), "TS-RAG (price)": order_by(ts, tie)}
    out["RRF (BM25 + TS-RAG)"] = order_by(1 / (RRF_K + r_bm) + 1 / (RRF_K + r_ts), tie)
    out["RRF (BM25 + TS-RAG + Vol)"] = order_by(1 / (RRF_K + r_bm) + 1 / (RRF_K + r_ts) + 1 / (RRF_K + r_vm), tie)

    first = out["BM25"][:STAGE1]
    out["BM25 -> TS-RAG (top 100)"] = np.concatenate([first[order_by(ts[first], tie[first])], out["BM25"][STAGE1:]])

    fb = out["BM25"][:PRF_K]
    q_new = PRF_ALPHA * Qv[q] + PRF_BETA * Qv[c[fb]].mean(0)
    out["BM25 + Rocchio PRF"] = order_by(W[c] @ q_new, tie)

    cand = list(out["BM25"][:MMR_POOL])
    rel = (bm - bm.min()) / max(bm.max() - bm.min(), 1e-12)
    picked = [cand.pop(0)]
    while cand and len(picked) < 10:
        sims = Wn[c[cand]] @ Wn[c[picked]].T
        mmr = MMR_LAMBDA * rel[cand] - (1 - MMR_LAMBDA) * sims.max(1)
        picked.append(cand.pop(int(np.argmax(mmr))))
    chosen = set(picked)
    out["BM25 + MMR (lambda 0.7)"] = np.array(picked + [i for i in out["BM25"] if i not in chosen])
    return out


def diversity(grp, order):
    top = grp.c_row.to_numpy()[order[:10]]
    zz = z[top]
    d = np.sqrt(((zz[:, None, :] - zz[None, :, :]) ** 2).mean(2))
    return {"distinct_tickers": len(set(ticker[top])), "distinct_sessions": len(set(zip(ticker[top], session[top]))),
            "future_spread": d[np.triu_indices(10, 1)].mean()}


for label_set in ("original", "scalefree"):
    lab = data.labels(label_set)
    rng = np.random.default_rng(SEED)
    rows = []
    for qid, grp in lab.groupby("query_id", sort=False):
        g = grp.grade.to_numpy()
        tie = rng.permutation(len(g))
        meta = {"query_id": qid, "query_split": grp.query_split.iat[0]}
        for m, order in rankings(grp, tie).items():
            rows.append({**meta, "method": m, "ndcg@10": ndcg(g[order], g), "recall@10": recall(g[order], g),
                         **diversity(grp, order)})
        rand = []
        for _ in range(N_RANDOM):
            o = rng.permutation(len(g))
            rand.append({"ndcg@10": ndcg(g[o], g), "recall@10": recall(g[o], g), **diversity(grp, o)})
        rows.append({**meta, "method": "Random", **pd.DataFrame(rand).mean().to_dict()})
    pq = pd.DataFrame(rows)
    pq.to_csv(data.res / f"retrieval_models_per_query_{label_set}.csv", index=False)

    print(f"\n===== {cli.tag} | {label_set} labels =====")
    for split in ("val", "test"):
        sp = pq[pq.query_split == split]
        t = sp.groupby("method")[["ndcg@10", "recall@10", "distinct_tickers", "distinct_sessions", "future_spread"]].mean()
        ci = {m: paired_vs(sp, m, "BM25") for m in t.index if m != "BM25"}
        t["vs_BM25"] = [ci[m]["diff"] if m in ci else 0.0 for m in t.index]
        t["vs_BM25_ci"] = [f"[{ci[m]['ci_low']:.4f}, {ci[m]['ci_high']:.4f}]" if m in ci else "" for m in t.index]
        t["vs_Random"] = [paired_vs(sp, m, "Random")["diff"] if m != "Random" else 0.0 for m in t.index]
        print(f"\n{split}:")
        print(t.sort_values("ndcg@10", ascending=False).round(4).to_string())
