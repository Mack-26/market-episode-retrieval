# extra paired CIs for round 1 from evaluate.py per-query files (val only, seed-averaged per query)
import pandas as pd, numpy as np, json
out = {}
pairs = [("r1_symctx [{L}]", "r1_sym [{L}]"), ("r1_fa_volq [{L}]", "r1_fa [{L}]"), ("r1_asymobs [{L}]", "Calm prior"),
         ("r1_fa [{L}]", "r1_fa_noctx [{L}]"), ("r1_asymobs [{L}]", "r1_sym [{L}]"), ("r1_fa [{L}]", "r1_asymobs [{L}]"),
         ("r1_fa_noctx [{L}]", "r1_prior [{L}]"), ("r1_sym [{L}]", "LR-all [{L}]")]
r0 = {L: pd.read_csv(f"/home/aromanan/learned_retriever/runs/round1/round0_eval/per_query_{L}.csv") for L in ("original", "scalefree")}
for L in ("original", "scalefree"):
    pq = pd.read_csv(f"/home/aromanan/learned_retriever/runs/round1/per_query_{L}.csv")
    pq = pd.concat([pq, r0[L][r0[L].method.str.startswith("LR-all")]])
    pq = pq[pq.query_split == "val"]
    pq["model"] = pq.method.str.replace(r" s\d+$", "", regex=True)
    w = pq.groupby(["query_id", "model"])["ndcg@10"].mean().unstack()
    q4 = pq.drop_duplicates("query_id").set_index("query_id").vol_quartile.reindex(w.index) == "Q4 (most volatile)"
    for a, b in pairs:
        a, b = a.format(L=L), b.format(L=L)
        for nm, m in (("all", slice(None)), ("Q4", q4)):
            d = (w[a] - w[b])[m].dropna()
            s = f"{d.mean():+.4f} [{d.mean()-1.96*d.sem():+.4f}, {d.mean()+1.96*d.sem():+.4f}]"
            out[f"{L} | {a} - {b} | {nm}"] = s
            print(L, "|", a, "-", b, "|", nm, s)
json.dump(out, open("/home/aromanan/learned_retriever/runs/round1/extra_ci.json", "w"), indent=1)
