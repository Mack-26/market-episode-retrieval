"""Print the markdown tables used in RESULTS.md from the per-query result files in results/.

Every difference is paired per query (method minus reference on the same query) with a normal 95% CI
(mean +/- 1.96 standard errors); queries where a metric is undefined are dropped from that pair.

Run locally: python summarize_results.py [results_dir]   (default: results/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
Q_ORDER = ["Q1 (calmest)", "Q2", "Q3", "Q4 (most volatile)"]


def ci(d):
    d = d.dropna()
    return d.mean(), d.mean() - 1.96 * d.sem(), d.mean() + 1.96 * d.sem(), len(d)


def fmt_ci(d):
    m, lo, hi, _ = ci(d)
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def md(df, floatfmt=".4f"):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def section(title):
    print(f"\n\n#### {title}\n")


# ---- main ranking results (both label sets) -------------------------------------------------
for ls in ("original", "scalefree"):
    pq = pd.read_csv(R / f"ranking/per_query_{ls}.csv")
    for split in ("val", "test"):
        sp = pq[pq.query_split == split]
        w = sp.pivot(index="query_id", columns="method", values="ndcg@10")
        t = sp.groupby("method")[["ndcg@5", "ndcg@10", "ndcg@20", "recall@10", "recall@20"]].mean()
        t["nDCG@10 - Random [95% CI]"] = [fmt_ci(w[m] - w.Random) if m != "Random" else "-" for m in t.index]
        t = t.loc[["Random", "TS-RAG (price)", "TS-RAG (ret)", "BM25", "Vol-match"]]
        t.index.name = "method"
        section(f"{ls} labels, {split}: overall ({sp.query_id.nunique()} queries)")
        print(md(t))

        print(f"\nBM25 - TS-RAG (price): {fmt_ci(w['BM25'] - w['TS-RAG (price)'])};  "
              f"Vol-match - BM25: {fmt_ci(w['Vol-match'] - w['BM25'])}")

        bq = sp.pivot_table(index="vol_quartile", columns="method", values="ndcg@10").reindex(Q_ORDER)
        info = sp[sp.method == "Random"].groupby("vol_quartile").agg(
            queries=("query_id", "size"), grade3=("n_grade3", "mean"), grade_ge2=("n_relevant", "mean")).reindex(Q_ORDER)
        tq = pd.concat([info, bq[["Random", "TS-RAG (price)", "TS-RAG (ret)", "BM25", "Vol-match"]]], axis=1)
        tq["queries"] = tq.queries.astype(int)
        tq.index.name = "query volatility"
        section(f"{ls} labels, {split}: nDCG@10 by query volatility quartile (train quartile edges)")
        print(md(tq, ".4f").replace(".0000 |", " |"))

        q4 = sp[(sp.method == "Random") & (sp.vol_quartile == Q_ORDER[-1])].query_id
        wq = w.loc[w.index.isin(q4)]
        print("\nmost volatile quartile, nDCG@10 - Random: " + "; ".join(
            f"{m} {fmt_ci(wq[m] - wq.Random)}" for m in ["TS-RAG (price)", "BM25", "Vol-match"]))

# ---- feature screen ---------------------------------------------------------------------------
for ls in ("original", "scalefree"):
    t = pd.read_csv(R / f"ranking/feature_screen_{ls}.csv").set_index("ranker")
    t["vs Random [95% CI]"] = [f"{r.vs_random:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]" for r in t.itertuples()]
    t["vs Random, Q4 [95% CI]"] = [f"{r.vs_random_Q4:+.4f} [{r.Q4_ci_low:+.4f}, {r.Q4_ci_high:+.4f}]" for r in t.itertuples()]
    section(f"feature screen, {ls} labels (val)")
    print(md(t[["ndcg@10", "vs Random [95% CI]", "vs Random, Q4 [95% CI]"]]))

# ---- candidate age ----------------------------------------------------------------------------
rel = pd.read_csv(R / "extras/candidate_age_relevance.csv")
rank = pd.read_csv(R / "extras/candidate_age_ranking.csv")
buckets = ["< 3 months", "3-12 months", "1-2 years", "> 2 years"]
for split in ("val", "test"):
    r = rel[rel.query_split == split].pivot(index="bucket", columns="label_set",
                                            values=["share_of_pool", "p_grade_ge2", "p_grade3"]).reindex(buckets)
    r.columns = [f"{a} ({b})" for a, b in r.columns]
    r = r[["share_of_pool (original)", "p_grade_ge2 (original)", "p_grade3 (original)",
           "p_grade_ge2 (scalefree)", "p_grade3 (scalefree)"]]
    r.index.name = "candidate age"
    section(f"candidate age, {split}: relevance by age")
    print(md(r))
    for ls in ("original", "scalefree"):
        k = rank[(rank.query_split == split) & (rank.label_set == ls)].set_index("bucket").reindex(buckets)
        k = k[["n_queries", "Random", "Recency", "TS-RAG (price)", "BM25", "Vol-match"]]
        k["n_queries"] = k.n_queries.astype(int)
        k.index.name = "candidate age"
        section(f"candidate age, {split}, {ls} labels: nDCG@10 within an age bucket (30 candidates each)")
        print(md(k).replace(".0000 |", " |"))

# ---- retrieval as forecast ----------------------------------------------------------------------
fc = pd.read_csv(R / "extras/retrieval_forecast.csv")
for split in ("val", "test"):
    f = fc[fc.split == split].set_index(["variant", "method"])[["mse_skill", "ic", "hit_rate", "vol_ic"]]
    f.index = [f"{m} ({v})" for v, m in f.index]
    f.index.name = "top-10 forecast"
    section(f"retrieval as forecast, {split}")
    print(md(f))

# ---- retrieval models ----------------------------------------------------------------------------
order = ["Random", "TS-RAG (price)", "BM25", "RRF (BM25 + TS-RAG)", "RRF (BM25 + TS-RAG + Vol)",
         "BM25 -> TS-RAG (top 100)", "BM25 + Rocchio PRF", "BM25 + MMR (lambda 0.7)"]
for ls in ("original", "scalefree"):
    pq = pd.read_csv(R / f"extras/retrieval_models_per_query_{ls}.csv")
    for split in ("val", "test"):
        sp = pq[pq.query_split == split]
        w = sp.pivot(index="query_id", columns="method", values="ndcg@10")
        t = sp.groupby("method")[["ndcg@10", "recall@10", "distinct_tickers", "distinct_sessions", "future_spread"]].mean()
        t["vs BM25 [95% CI]"] = [fmt_ci(w[m] - w.BM25) if m != "BM25" else "-" for m in t.index]
        t = t.loc[order]
        t.index.name = "method"
        section(f"retrieval models, {ls} labels, {split}")
        print(md(t))
