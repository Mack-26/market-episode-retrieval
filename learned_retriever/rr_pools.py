"""Reranker pools: train-period queries with 500 candidates each, graded under both label sets.

Same sampling rule as build_relevance_labels.py / make_es_pool.py: candidates uniform without replacement over all
episodes whose future_end <= the query's obs_end, the query's own ticker-session excluded. Grades use the stored
train-only thresholds (labels/q12_h12*/label_config.json): original = RMSE of the 12-step future cumulative paths,
scalefree = the same after dividing each path by its own RMS.

  fit   : LambdaMART training queries, train sessions in [2024-10-02, 2024-12-31] (the bi-encoder's dev period;
          the bi-encoder never trained on these queries, it only picked its epoch there)
  ce    : cross-encoder training queries, train sessions <= 2024-09-30 (the bi-encoder's training period)

python rr_pools.py <si650_root> <out_root> --name fit --date-from 2024-10-02 --date-to 2024-12-31 --n 8000 --seed 660
python rr_pools.py <si650_root> <out_root> --name ce --date-to 2024-09-30 --n 20000 --seed 662
writes <out_root>/<name>/processed/labels/q12_h12/labels.parquet
       (query_id, candidate_id, query_split, distance, grade, distance_sf, grade_sf)
and a symlink <out_root>/<name>/processed/episodes -> <si650_root>/data/processed/episodes
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

K = 500
ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("out_root")
ap.add_argument("--name", required=True)
ap.add_argument("--date-from", default="2000-01-01")
ap.add_argument("--date-to", required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--seed", type=int, required=True, help="query draw; candidates use seed + 1")
cli = ap.parse_args()

proc = Path(cli.si650_root).expanduser() / "data/processed"
ep_dir = proc / "episodes/q12_h12"
out = Path(cli.out_root).expanduser() / cli.name / "processed"
(out / "labels/q12_h12").mkdir(parents=True, exist_ok=True)
if not (out / "episodes").exists():
    os.symlink(proc / "episodes", out / "episodes")

ep = pd.read_parquet(ep_dir / "episodes.parquet",
                     columns=["episode_id", "ticker", "session_date", "obs_end", "future_end", "split", "row"])
ep = ep.sort_values("row").reset_index(drop=True)
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
order = np.argsort(ep.future_end.to_numpy(), kind="stable")
pool = np.searchsorted(ep.future_end.to_numpy()[order], ep.obs_end.to_numpy(), side="right")
obs_end, fut_end = ep.obs_end.to_numpy(), ep.future_end.to_numpy()
key = pd.factorize(ep.ticker.astype(str) + "|" + ep.session_date.astype(str))[0]
sess = pd.to_datetime(ep.session_date).dt.strftime("%Y-%m-%d").to_numpy()

labelled = set(pd.read_parquet(proc / "labels/q12_h12/labels.parquet", columns=["query_id"]).query_id.unique())
ok = ((ep.split.to_numpy() == "train") & (sess >= cli.date_from) & (sess <= cli.date_to) & (pool >= 2 * K)
      & ~ep.episode_id.isin(labelled).to_numpy())
idx = np.flatnonzero(ok)
q_sel = np.sort(np.random.default_rng(cli.seed).choice(idx, size=cli.n, replace=False))
print(f"eligible queries {len(idx):,}; drew {len(q_sel):,} ({sess[q_sel].min()} .. {sess[q_sel].max()})", flush=True)

srt = np.argsort(key, kind="stable")
bounds = np.searchsorted(key[srt], np.arange(key.max() + 2))


def sample_candidates(rng, pool_size, k, exclude):
    """Copy of build_relevance_labels.sample_candidates."""
    chosen, seen = [], set()
    while len(chosen) < k:
        draw = rng.integers(0, pool_size, size=2 * (k - len(chosen)) + 8)
        for p in draw:
            r = int(order[p])
            if r in seen or r in exclude:
                continue
            seen.add(r)
            chosen.append(r)
            if len(chosen) == k:
                break
    return np.array(chosen, dtype=np.int64)


rng = np.random.default_rng(cli.seed + 1)
c = np.concatenate([sample_candidates(rng, int(pool[q]), K, set(srt[bounds[key[q]]:bounds[key[q] + 1]].tolist()))
                    for q in q_sel])
q = np.repeat(q_sel, K)
assert (fut_end[c] <= obs_end[q]).all(), "candidate availability violated"
assert (key[c] != key[q]).all(), "a candidate from the query's own ticker-session"

Y = pd.read_parquet(ep_dir / "targets.parquet").filter(like="fut_cum_ret_h").to_numpy(np.float64)
rms = np.sqrt((Y ** 2).mean(1))
U = np.where(rms[:, None] > 0, Y / np.where(rms > 0, rms, 1)[:, None], 0.0)


def grade(d, cfg_dir):
    t = json.loads((proc / "labels" / cfg_dir / "label_config.json").read_text())["grade_thresholds"]
    return np.select([d <= t["grade3_max_distance"], d <= t["grade2_max_distance"], d <= t["grade1_max_distance"]],
                     [3, 2, 1], 0).astype(np.int8)


d_o = np.empty(len(q)); d_s = np.empty(len(q))
for s in range(0, len(q), 2_000_000):
    e = s + 2_000_000
    d_o[s:e] = np.sqrt(((Y[q[s:e]] - Y[c[s:e]]) ** 2).mean(1))
    d_s[s:e] = np.sqrt(((U[q[s:e]] - U[c[s:e]]) ** 2).mean(1))
ids = ep.episode_id.to_numpy()
df = pd.DataFrame({"query_id": ids[q], "candidate_id": ids[c], "query_split": "train",
                   "distance": d_o.astype(np.float32), "grade": grade(d_o, "q12_h12"),
                   "distance_sf": d_s.astype(np.float32), "grade_sf": grade(d_s, "q12_h12_scalefree")})
df.to_parquet(out / "labels/q12_h12/labels.parquet", index=False)
print(f"wrote {len(df):,} pairs; grade shares original {np.bincount(df.grade, minlength=4) / len(df)}, "
      f"scalefree {np.bincount(df.grade_sf, minlength=4) / len(df)}", flush=True)
