"""Round 3 extra paired CIs on val nDCG@10 (mean +- 1.96 SE over queries, seed-averaged per query), from the
per_query_<labels>.csv files written by evaluate.py. Compares each round-3 model with its round-1 counterpart
on each label set (E13: the cost of one model for both label sets).

python extra_ci_r3.py <eval_dir>   -> <eval_dir>/extra_ci_r3.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1]).expanduser()
PAIRS = [("r3_both_symctx [both]", "r1_symctx"), ("r3_both_asymobs [both]", "r1_asymobs"),
         ("r3_both_ples_symctx [both]", "r1_symctx"), ("r3_ples_symctx [original]", "r1_symctx"),
         ("r3_ples_symctx_ws [original]", "r1_symctx"), ("r3_ples_asymobs [original]", "r1_asymobs"),
         ("r3_both_symctx [both]", "r3_both_asymobs"), ("r3_both_ples_symctx [both]", "r3_both_symctx")]
out = {}
for labels in ("original", "scalefree"):
    pq = pd.read_csv(d / f"per_query_{labels}.csv")
    pq = pq[pq.query_split == "val"]
    pq["model"] = pq.method.str.replace(r" s\d+$", "", regex=True)
    w = pq.groupby(["query_id", "model"])["ndcg@10"].mean().unstack()
    q4 = pq.drop_duplicates("query_id").set_index("query_id").vol_quartile.reindex(w.index) == "Q4 (most volatile)"
    for a, b in PAIRS:
        # a round-1 counterpart is the one trained on this label set; a [both] one is used as is
        bb = b if "[" in b else f"{b} [{labels}]"
        if bb not in w and f"{b} [both]" in w:
            bb = f"{b} [both]"
        if a not in w or bb not in w:
            continue
        r = {}
        for sub, m in (("all", slice(None)), ("Q4", q4)):
            x = (w[a] - w[bb])[m].dropna()
            r[sub] = {"diff": x.mean(), "ci_low": x.mean() - 1.96 * x.sem(), "ci_high": x.mean() + 1.96 * x.sem(),
                      "n": len(x)}
        out[f"{labels}: {a} - {bb}"] = r
(d / "extra_ci_r3.json").write_text(json.dumps(out, indent=2, default=float))
for k, v in out.items():
    print(f"{k}: all {v['all']['diff']:+.4f} [{v['all']['ci_low']:+.4f}, {v['all']['ci_high']:+.4f}] | "
          f"Q4 {v['Q4']['diff']:+.4f} [{v['Q4']['ci_low']:+.4f}, {v['Q4']['ci_high']:+.4f}]")
