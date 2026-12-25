"""Round 3 (E11): an independent val pool for the ensemble metrics (ES / CRPS / coverage). No labels.

Queries: 8,000 val episodes drawn with default_rng(651) from the val episodes whose available pool is at
least 2 x 500 (the same eligibility rule as build_relevance_labels.py), leaving out the 1,000 labelled val
queries. Candidates: 500 per query with default_rng(652), drawn exactly like
build_relevance_labels.sample_candidates (copied here, the SI650 file is not imported or changed): uniform
without replacement over ALL episodes sorted by future_end, restricted to future_end <= the query's
obs_end, with the query's own ticker-session excluded.

python make_es_pool.py <si650_root> <out_root> [--split val|test --query-seed 651 --cand-seed 652]
Final round: --split test --query-seed 653 --cand-seed 654 builds the test ES pool by the same rule, leaving out
the 1,000 labelled test queries.
Round 5 (E21): --exclude FILE leaves out more query ids (one episode id per line, or a parquet with a query_id
column), e.g. the E11 queries: --split val --query-seed 656 --cand-seed 657 --exclude e11_ids.txt.
writes <out_root>/processed/labels/q12_h12/labels.parquet (query_id, candidate_id, query_split) and a
read-only symlink <out_root>/processed/episodes -> <si650_root>/data/processed/episodes
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

N_QUERIES = 8000
K = 500
Q_SEED, C_SEED = 651, 652

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("out_root")
ap.add_argument("--split", choices=["val", "test"], default="val")
ap.add_argument("--query-seed", type=int, default=Q_SEED)
ap.add_argument("--cand-seed", type=int, default=C_SEED)
ap.add_argument("--exclude", help="file of episode ids that must not be queries (txt lines or parquet query_id)")
cli = ap.parse_args()
SPLIT = cli.split
proc = Path(cli.si650_root).expanduser() / "data/processed"
ep_dir = proc / "episodes/q12_h12"
out = Path(cli.out_root).expanduser() / "processed"
(out / "labels/q12_h12").mkdir(parents=True, exist_ok=True)
link = out / "episodes"
if not link.exists():
    os.symlink(proc / "episodes", link)

ep = pd.read_parquet(ep_dir / "episodes.parquet",
                     columns=["episode_id", "ticker", "session_date", "obs_end", "future_end", "split", "row"])
ep = ep.sort_values("row").reset_index(drop=True)
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
order = np.argsort(ep.future_end.to_numpy(), kind="stable")
fe_sorted = ep.future_end.to_numpy()[order]
obs_end = ep.obs_end.to_numpy()
fut_end = ep.future_end.to_numpy()
pool = np.searchsorted(fe_sorted, obs_end, side="right")
key = pd.factorize(ep.ticker.astype(str) + "|" + ep.session_date.astype(str))[0]
split = ep.split.to_numpy()

labelled = pd.read_parquet(proc / "labels/q12_h12/labels.parquet", columns=["query_id", "query_split"])
labelled_val = set(labelled.query_id[labelled.query_split == SPLIT].unique())
assert len(labelled_val) == 1000
del labelled
is_lab = ep.episode_id.isin(labelled_val).to_numpy()
extra_ex = set()
if cli.exclude:
    f = Path(cli.exclude).expanduser()
    if f.suffix == ".parquet":
        extra_ex = set(pd.read_parquet(f, columns=["query_id"]).query_id.unique())
    else:
        extra_ex = set(x.strip() for x in f.read_text().split() if x.strip())
    is_lab = is_lab | ep.episode_id.isin(extra_ex).to_numpy()
    print(f"--exclude: {len(extra_ex):,} more ids left out of the queries", flush=True)
idx = np.flatnonzero((split == SPLIT) & (pool >= 2 * K) & ~is_lab)
q_sel = np.sort(np.random.default_rng(cli.query_seed).choice(idx, size=N_QUERIES, replace=False))
print(f"eligible {SPLIT} queries (not labelled) {len(idx):,}; drew {len(q_sel):,}", flush=True)

# rows of every ticker-session, for the exclusion sets
srt = np.argsort(key, kind="stable")
bounds = np.searchsorted(key[srt], np.arange(key.max() + 2))


def same_session(q):
    return set(srt[bounds[key[q]]:bounds[key[q] + 1]].tolist())


def sample_candidates(rng, pool_size, k, exclude, order):
    """Copy of build_relevance_labels.sample_candidates: k distinct rows of order[:pool_size], skipping exclude."""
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


rng = np.random.default_rng(cli.cand_seed)
qs, cs = [], []
for q in q_sel:
    c = sample_candidates(rng, int(pool[q]), K, same_session(q), order)
    qs.append(np.full(K, q))
    cs.append(c)
q, c = np.concatenate(qs), np.concatenate(cs)

# availability and the session exclusion, for every pair
assert (fut_end[c] <= obs_end[q]).all(), "candidate availability violated"
assert (key[c] != key[q]).all(), "a candidate from the query's own ticker-session"
assert len(np.unique(q * len(ep) + c)) == len(q), "duplicate pairs"
assert not np.isin(ep.episode_id.to_numpy()[q_sel], list(labelled_val)).any()
assert not np.isin(ep.episode_id.to_numpy()[q_sel], list(extra_ex)).any(), "an excluded id was drawn as a query"
assert (split[q_sel] == SPLIT).all()

df = pd.DataFrame({"query_id": ep.episode_id.to_numpy()[q], "candidate_id": ep.episode_id.to_numpy()[c],
                   "query_split": SPLIT})
df.to_parquet(out / "labels/q12_h12/labels.parquet", index=False)

ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
rv = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))
edges = np.quantile(rv[split == "train"], [0.25, 0.5, 0.75])
quart = np.searchsorted(edges, rv[q_sel], side="right")
cs_split = pd.Series(split[c]).value_counts().to_dict()
print(f"wrote {len(df):,} pairs; train rv edges {np.round(edges, 5).tolist()}; queries per quartile Q1..Q4 "
      f"{np.bincount(quart, minlength=4).tolist()}; candidate splits {cs_split}", flush=True)
