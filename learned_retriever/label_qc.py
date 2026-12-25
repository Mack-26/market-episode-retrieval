# Share of grade>=2 candidates by query volatility quartile x candidate volatility quartile, per query split.
import numpy as np, pandas as pd
P = "/home/aromanan/SI650_intraday_retrieval/data/processed"
ep = pd.read_parquet(f"{P}/episodes/q12_h12/episodes.parquet", columns=["episode_id", "split", "row"]).sort_values("row")
r = np.load(f"{P}/episodes/q12_h12/features_raw.npy", mmap_mode="r")
rv = np.sqrt((np.asarray(r[:, :, 0], dtype=float) ** 2).sum(1))
edges = np.quantile(rv[ep.split.to_numpy() == "train"], [.25, .5, .75])
row = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
out = []
for name, d in [("original", "q12_h12"), ("scalefree", "q12_h12_scalefree")]:
    lab = pd.read_parquet(f"{P}/labels/{d}/labels.parquet")
    lab["qq"] = np.searchsorted(edges, rv[row[lab.query_id].to_numpy()])
    lab["cq"] = np.searchsorted(edges, rv[row[lab.candidate_id].to_numpy()])
    t = lab.assign(rel=lab.grade >= 2).groupby(["query_split", "qq", "cq"]).rel.mean().reset_index()
    t["labels"] = name
    out.append(t)
pd.concat(out).to_csv("label_qc.csv", index=False)
print(pd.concat(out).query("query_split=='test'").pivot_table(index=["labels", "qq"], columns="cq", values="rel").round(3))
