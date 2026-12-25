# Why do val/test pools have more relevant candidates than train? (GSI feedback)
import numpy as np, pandas as pd
P = "/home/aromanan/SI650_intraday_retrieval/data/processed"
ep = pd.read_parquet(f"{P}/episodes/q12_h12/episodes.parquet", columns=["episode_id", "split", "row", "session_date"]).sort_values("row")
y = pd.read_parquet(f"{P}/episodes/q12_h12/targets.parquet").filter(like="fut_cum").to_numpy()
r = np.load(f"{P}/episodes/q12_h12/features_raw.npy", mmap_mode="r")
rv = np.sqrt((np.asarray(r[:, :, 0], dtype=float) ** 2).sum(1))
frms = np.sqrt((y ** 2).mean(1))
sp = ep.split.to_numpy()
edges = np.quantile(rv[sp == "train"], [.25, .5, .75])
print("== all episodes by split: median observed rv, median future rms, share in train quartiles Q1..Q4")
for s in ["train", "val", "test"]:
    m = sp == s
    q = np.bincount(np.searchsorted(edges, rv[m]), minlength=4) / m.sum()
    print(f"{s:5s} n={m.sum():7d} rv={np.median(rv[m]):.5f} fut_rms={np.median(frms[m]):.5f} quartiles={np.round(q, 3)}")
ep["year"] = pd.to_datetime(ep.session_date).dt.year
print("== by year: median rv, median future rms")
print(ep.assign(rv=rv, frms=frms).groupby("year")[["rv", "frms"]].median().round(5).to_string())

lab = pd.read_parquet(f"{P}/labels/q12_h12/labels.parquet")
row = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
lab["qr"] = row[lab.query_id].to_numpy(); lab["cr"] = row[lab.candidate_id].to_numpy()
lab["q_frms"] = frms[lab.qr]; lab["c_frms"] = frms[lab.cr]
lab["qq"] = np.searchsorted(edges, rv[lab.qr])
print("== label pools by query split: share grade 0..3, median query future rms, median candidate future rms")
for s, g in lab.groupby("query_split"):
    sh = g.grade.value_counts(normalize=True).sort_index().round(3).to_dict()
    print(s, sh, f"q_frms={g.q_frms.median():.5f} c_frms={g.c_frms.median():.5f}", "query quartile shares", np.round(np.bincount(g.drop_duplicates('query_id').qq, minlength=4) / 1000, 3))
print("== share grade>=2 by query split x query quartile")
print(lab.assign(rel=lab.grade >= 2).pivot_table(index="query_split", columns="qq", values="rel", aggfunc="mean").round(3).to_string())
print("== share grade>=2 by query split x candidate split")
print(lab.assign(rel=lab.grade >= 2).pivot_table(index="query_split", columns="candidate_split", values="rel", aggfunc="mean").round(3).to_string())
# counterfactual: val/test queries matched to train-era query volatility -> reweight queries to train quartile mix
print("== grade>=2 share among val/test queries, reweighted to the train query-quartile mix")
tq = np.bincount(lab[lab.query_split == "train"].drop_duplicates("query_id").qq, minlength=4) / 1000
for s in ["val", "test"]:
    g = lab[lab.query_split == s]
    per_q = g.assign(rel=g.grade >= 2).groupby("qq").rel.mean()
    print(s, "raw", round((g.grade >= 2).mean(), 3), "reweighted", round(float((per_q * tq).sum()), 3))
