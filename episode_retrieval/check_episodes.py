# check to ensure that episode rebuilding results match previously generated labels


import numpy as np
import pandas as pd

ep_dir = "data/processed/episodes/q12_h12"
lab_dir = "data/processed/labels/q12_h12"

ep = pd.read_parquet(f"{ep_dir}/episodes.parquet")
tgt = pd.read_parquet(f"{ep_dir}/targets.parquet")
lab = pd.read_parquet(f"{lab_dir}/labels.parquet")

print("episodes:", len(ep), ep["split"].value_counts().to_dict())
print("expected: train 682408 / val 239942 / test 185063 / embargo 2041")

# Check 1: every ID in the labels exists in the rebuilt episodes
ids = set(ep["episode_id"])
missing_q = (~lab["query_id"].isin(ids)).sum()
missing_c = (~lab["candidate_id"].isin(ids)).sum()
print("label rows with missing query id:", missing_q, "| missing candidate id:", missing_c)

# Check 2: recompute the RMSE of the future paths and compare to the stored distance
ycols = [c for c in tgt.columns if c not in ("episode_id", "split")]
y = tgt.set_index("episode_id")[ycols]
yq = y.loc[lab["query_id"]].to_numpy(float)
yc = y.loc[lab["candidate_id"]].to_numpy(float)
d = np.sqrt(np.mean((yq - yc) ** 2, axis=1))
diff = np.abs(d - lab["distance"].to_numpy(float))
print("max |recomputed - stored distance|:", diff.max())
print("rows differing by more than 1e-6:", (diff > 1e-6).sum())