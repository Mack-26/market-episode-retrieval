"""Date-clustered 95% CIs for the three pre-declared primary test metrics (reporting only; nothing is tuned).
usage: python primary_ci.py <facets_per_query_test.csv>"""
import sys

import numpy as np
import pandas as pd

P = pd.read_csv(sys.argv[1])
P["date"] = P.query_id.str.split("_").str[1]
qd = P[P.method == "Random"].set_index("query_id").date
qids, dts = qd.index.to_numpy(), qd.to_numpy()
ud = np.unique(dts)
rng = np.random.default_rng(650)
byd = {d: np.flatnonzero(dts == d) for d in ud}
draws = [np.concatenate([byd[d] for d in rng.choice(ud, len(ud))]) for _ in range(2000)]
W = {c: P.pivot(index="query_id", columns="method", values=c).loc[qids]
     for c in ["ES", "ES_rand", "cov80", "pred_size", "act_size"]}


def sp(a, b):
    return np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]


def ci(g):
    full = g(np.arange(len(qids)))
    lo, hi = np.percentile([g(d) for d in draws], [2.5, 97.5])
    return f"{full:+.3f} [{lo:+.3f}, {hi:+.3f}]"


B = "Bi-encoder (ours)"
eb = W["ES"][B].to_numpy()
print(f"{'method':26s}{'cov80 (target 0.663)':>26s}{'skill, vol-weighted':>26s}{'size IC':>26s}{'skill minus bi-enc':>26s}")
for m in ["Bi-encoder (ours)", "Context-match", "BM25", "Euclidean (ret)", "Vol-match", "Multi-facet (round-robin)",
          "TS-RAG (price)", "Cross-RAG", "LambdaMART aware", "LambdaMART blind", "Cross-encoder", "Flat-future prior"]:
    es, er, cv = W["ES"][m].to_numpy(), W["ES_rand"][m].to_numpy(), W["cov80"][m].to_numpy()
    ps, a = W["pred_size"][m].to_numpy(), W["act_size"][m].to_numpy()
    row = [ci(lambda d: cv[d].mean()), ci(lambda d: 1 - es[d].sum() / er[d].sum()), ci(lambda d: sp(ps[d], a[d])),
           "" if m == B else ci(lambda d: (eb[d].sum() - es[d].sum()) / er[d].sum())]
    print(f"{m:26s}" + "".join(f"{x:>26s}" for x in row))
