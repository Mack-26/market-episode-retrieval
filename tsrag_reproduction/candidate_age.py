"""Does retrieval quality depend on how far back a candidate episode is? (proposal: candidate age)

Candidate age = query obs_end - candidate future_end, in calendar days (always >= 0 by the label
config's availability rule). Candidates of each labelled val/test query are put into AGE_BUCKETS.

  1. relevance by age: P(grade >= 2) and P(grade = 3) per bucket, both label sets
  2. rankers by age: per query and bucket, SAMPLE_PER_BUCKET candidates are drawn (seeded) from
     that bucket only and ranked by each ranker; nDCG@10 on that sub-pool (ideal = the sub-pool's
     best ordering), averaged over queries that have enough candidates in the bucket. Every bucket
     gets the same pool size, so the numbers are comparable across ages.
  Rankers: Random (mean of 20 permutations), Recency (newest first; the proposal's "Recent History"
  baseline), TS-RAG (price), BM25, Vol-match.

Run (CPU): python candidate_age.py <si650_root> <results_dir> [--processed-dir P --tag T]
"""
import argparse

import numpy as np
import pandas as pd

from rank_utils import SEED, EpisodeData, ndcg, order_by

AGE_BUCKETS = [(0, 90, "< 3 months"), (90, 365, "3-12 months"), (365, 730, "1-2 years"), (730, 10**5, "> 2 years")]
SAMPLE_PER_BUCKET = 30
N_RANDOM = 20
RANKERS = ["Recency", "TS-RAG (price)", "BM25", "Vol-match"]

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("results_dir")
ap.add_argument("--processed-dir")
ap.add_argument("--tag", default="q12_h12")
cli = ap.parse_args()
data = EpisodeData(cli.si650_root, cli.results_dir, cli.tag, cli.processed_dir)
obs_end = data.ep.obs_end.to_numpy()
fut_end = data.ep.future_end.to_numpy()

out_rel, out_rank = [], []
for label_set in ("original", "scalefree"):
    lab = data.labels(label_set)
    age = (obs_end[lab.q_row.to_numpy()] - fut_end[lab.c_row.to_numpy()]) / np.timedelta64(1, "D")
    assert (age >= 0).all()
    lab["age_days"] = age
    lab["bucket"] = pd.cut(age, [b[0] for b in AGE_BUCKETS] + [AGE_BUCKETS[-1][1]], right=False,
                           labels=[b[2] for b in AGE_BUCKETS])
    lab["Recency"] = -lab.age_days

    rel = lab.groupby(["query_split", "bucket"], observed=True).agg(
        share_of_pool=("grade", "size"), p_grade_ge2=("grade", lambda g: (g >= 2).mean()),
        p_grade3=("grade", lambda g: (g == 3).mean()))
    rel["share_of_pool"] /= rel.groupby(level=0).share_of_pool.transform("sum")
    out_rel.append(rel.assign(label_set=label_set))

    rng = np.random.default_rng(SEED)
    rows = []
    for (qid, bucket), grp in lab.groupby(["query_id", "bucket"], observed=True, sort=False):
        if len(grp) < SAMPLE_PER_BUCKET:
            continue
        sub = grp.iloc[rng.choice(len(grp), SAMPLE_PER_BUCKET, replace=False)]
        g = sub.grade.to_numpy()
        tie = rng.permutation(len(g))
        rec = {"query_id": qid, "query_split": sub.query_split.iat[0], "bucket": bucket,
               "Random": np.nanmean([ndcg(g[rng.permutation(len(g))], g) for _ in range(N_RANDOM)])}
        for m in RANKERS:
            rec[m] = ndcg(g[order_by(sub[m].to_numpy(), tie)], g)
        rows.append(rec)
    pq = pd.DataFrame(rows)
    pq.to_csv(data.res / f"candidate_age_per_query_{label_set}.csv", index=False)
    summ = pq.groupby(["query_split", "bucket"], observed=True)[["Random"] + RANKERS].mean()
    summ["n_queries"] = pq.groupby(["query_split", "bucket"], observed=True).size()
    out_rank.append(summ.assign(label_set=label_set))

    print(f"\n===== {cli.tag} | {label_set} labels =====")
    print("relevance by candidate age:")
    print(rel.round(4).to_string())
    print(f"\nnDCG@10 within an age bucket ({SAMPLE_PER_BUCKET} sampled candidates per query and bucket):")
    print(summ.round(4).to_string())

pd.concat(out_rel).to_csv(data.res / "candidate_age_relevance.csv")
pd.concat(out_rank).to_csv(data.res / "candidate_age_ranking.csv")
