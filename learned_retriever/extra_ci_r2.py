"""Round 2 extra paired nDCG@10 CIs (val, seed-averaged per query, mean +- 1.96 SE) from evaluate.py's per-query files.

r2_es and r2_es_obs are trained on the original labels but are label-agnostic (ES on raw paths), so under
the scale-free labels they are compared with r1_prior [scalefree], the prior of the label set being scored.

python extra_ci_r2.py <round2_dir>   (reads per_query_<labels>.csv, writes extra_ci.json)
"""
import json
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1]).expanduser()
pairs = [("r2_asymobs_lam [{L}]", "r1_asymobs [{L}]"), ("r2_asymobs_lam [{L}]", "Calm prior"),
         ("r2_asymobs_lam [{L}]", "BM25"), ("r2_resid_lam [{L}]", "r2_resid_sm [{L}]"),
         ("r2_resid_lam [{L}]", "r1_prior [{L}]"), ("r2_resid_sm [{L}]", "r1_prior [{L}]"),
         ("r2_es [original]", "r1_prior [{L}]"), ("r2_es_obs [original]", "r1_prior [{L}]"),
         ("r2_es [original]", "r2_es_obs [original]"), ("r2_es_obs [original]", "r1_asymobs [{L}]"),
         ("r2_es_obs [original]", "BM25"), ("r2_es_obs [original]", "TS-RAG (price)"),
         ("r2_es_obs [original]", "Cross-RAG"), ("r2_es [original]", "BM25")]
out = {}
for L in ("original", "scalefree"):
    pq = pd.read_csv(d / f"per_query_{L}.csv")
    pq = pq[pq.query_split == "val"]
    pq["model"] = pq.method.str.replace(r" s\d+$", "", regex=True)
    w = pq.groupby(["query_id", "model"])["ndcg@10"].mean().unstack()
    q4 = pq.drop_duplicates("query_id").set_index("query_id").vol_quartile.reindex(w.index) == "Q4 (most volatile)"
    for a, b in pairs:
        a, b = a.format(L=L), b.format(L=L)
        for nm, m in (("all", slice(None)), ("Q4", q4)):
            x = (w[a] - w[b])[m].dropna()
            s = f"{x.mean():+.4f} [{x.mean() - 1.96 * x.sem():+.4f}, {x.mean() + 1.96 * x.sem():+.4f}]"
            out[f"{L} | {a} - {b} | {nm}"] = s
            print(L, "|", a, "-", b, "|", nm, s)
(d / "extra_ci.json").write_text(json.dumps(out, indent=1))
