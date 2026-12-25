"""Dump one worked example for the report: a test query, BM25's top 3 candidates and the
oracle best candidate, with observed and future cumulative-return paths and grades.

Query choice (deterministic): among test queries, the one whose number of grade >= 2 candidates
is closest to the median, ties -> first in sorted query_id order.

Run: python dump_example_query.py <si650_root> <results_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

si650, res, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), Path(sys.argv[3])
proc = si650 / "data/processed"
ep_dir = proc / "episodes/q12_h12"
ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "ticker", "session_date", "obs_start", "obs_end", "row"])
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
meta = ep.set_index("episode_id")
lab = pd.read_parquet(proc / "labels/q12_h12/labels.parquet")
lab = lab[lab.query_split == "test"].merge(pd.read_parquet(res / "scores_bm25.parquet"), on=["query_id", "candidate_id"])
nrel = lab.assign(r=lab.grade >= 2).groupby("query_id").r.sum().sort_index()
gap = (nrel - nrel.median()).abs()
qid = gap[gap == gap.min()].index[0]
g = lab[lab.query_id == qid]

ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
tg = pd.read_parquet(ep_dir / "targets.parquet")
fut_cols = sorted([c for c in tg.columns if c.startswith("fut_cum_ret_h")], key=lambda c: int(c.rsplit("h", 1)[1]))
tg_by_id = tg.set_index("episode_id") if "episode_id" in tg.columns else None


def future(eid):
    if tg_by_id is not None:
        return tg_by_id.loc[eid, fut_cols].astype(float).tolist()
    return tg.iloc[int(row_of[eid])][fut_cols].astype(float).tolist()


def episode(eid, extra=None):
    r = int(row_of[eid])
    m = meta.loc[eid]
    d = {"episode_id": eid, "ticker": m.ticker, "session_date": str(m.session_date)[:10],
         "obs_start": str(m.obs_start), "obs_end": str(m.obs_end),
         "observed_cum": np.cumsum(np.asarray(ret[r, :, 0], dtype=float)).tolist(),
         "future_cum": future(eid)}
    return {**d, **(extra or {})}


bm = g.sort_values("BM25", ascending=False).head(3)
dist_col = next((c for c in ("distance", "dist", "d") if c in g.columns), None)
best = g.sort_values(dist_col).head(1) if dist_col else g.sort_values("grade", ascending=False).head(1)
res_json = {"query": episode(qid), "n_relevant_grade_ge2": int(nrel[qid]), "pool": len(g),
            "bm25_top3": [episode(r.candidate_id, {"grade": int(r.grade), "rank": i + 1}) for i, r in enumerate(bm.itertuples())],
            "oracle_best": [episode(r.candidate_id, {"grade": int(r.grade)}) for r in best.itertuples()],
            "label_columns": list(lab.columns), "target_columns": list(tg.columns)[:16]}
out.write_text(json.dumps(res_json, indent=1, default=str))
print({k: res_json[k] for k in ("n_relevant_grade_ge2", "pool", "label_columns")})
print(qid, [(e["ticker"], e["session_date"], e["grade"]) for e in res_json["bm25_top3"]],
      [(e["ticker"], e["session_date"], e["grade"]) for e in res_json["oracle_best"]])
