import pandas as pd, numpy as np
def load(h, lab):
    pq = pd.read_csv(f"final_euclid/ndcg_h{h}/per_query_{lab}.csv")
    pq["method"] = pq.method.str.replace(r" s\d$", "", regex=True)
    return pq.groupby(["query_id","query_split","vol_quartile","method"])["ndcg@10"].mean().reset_index()
def ci(d):
    d = d.dropna(); return f"{d.mean():+.4f} [{d.mean()-1.96*d.sem():+.4f}, {d.mean()+1.96*d.sem():+.4f}]"
for lab in ["original","scalefree"]:
    a, b = load(10, lab), load(50, lab)
    for split in ["val","test"]:
        A = a[a.query_split==split].pivot(index="query_id", columns="method", values="ndcg@10")
        B = b[b.query_split==split].pivot(index="query_id", columns="method", values="ndcg@10")
        q4 = a[a.query_split==split].drop_duplicates("query_id").set_index("query_id").vol_quartile.reindex(A.index).str.startswith("Q4")
        pick = [c for c in A.columns if c.startswith("r4_symctx_orglv")][0]
        print(f"\n== {lab} {split}  pick={pick}")
        for m in ["Random","BM25","Euclidean (ret)","Euclidean (all)","Cosine (all)","Cosine (ret)","Recency", pick]:
            hb = B[m].mean() if m in B else np.nan
            print(f"  {m:28s} plain {A[m].mean():.4f} (Q4 {A[m][q4].mean():.4f})   herd50 {hb:.4f}")
        print("  pick plain  - Euclid(ret) plain :", ci(A[pick]-A["Euclidean (ret)"]), " Q4", ci((A[pick]-A["Euclidean (ret)"])[q4]))
        print("  pick herd50 - Euclid(ret) plain :", ci(B[pick]-A["Euclidean (ret)"]), " Q4", ci((B[pick]-A["Euclidean (ret)"])[q4]))
        print("  pick herd50 - Euclid(ret) herd50:", ci(B[pick]-B["Euclidean (ret)"]), " Q4", ci((B[pick]-B["Euclidean (ret)"])[q4]))
