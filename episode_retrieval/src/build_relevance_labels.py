"""Stage 5 (optional): future-outcome relevance labels for sampled query/candidate pairs.

This is an experimental operational definition of relevance, not objective ground truth.

For query q and candidate i (episodes from data/processed/episodes/q12_h12):
  d(q, i) = sqrt( mean_h (y_q[h] - y_i[h])^2 ),  y = 12-step future cumulative log returns
            read from the separate targets table.
  grade   = 3 / 2 / 1 / 0 for d <= Q(p1) / Q(p2) / Q(p3) / otherwise, where the quantiles are
            computed from TRAIN-query x TRAIN-candidate distances only (labels.grade_quantiles).
  score   = exp(-d / T), T = median train-train distance (or labels.temperature if a number).

Candidate availability (realistic historical deployment):
  candidate.future_end <= query.obs_end  -- the candidate's whole outcome is known at query time.
  Optionally candidates from the query's own ticker-session are excluded.
  This makes train queries see only train candidates, and val/test queries see only history
  that precedes them (train + embargo + earlier same-split episodes). Candidates are drawn
  uniformly at random (seeded) from the available pool; NO future outcome is used to choose
  candidates. Futures are used only to compute the labels.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .build_episodes import episode_dir, target_columns
from .common import cfg_path, load_config, setup_logging, write_json

log = setup_logging("labels")
SPLIT_ORDER = {"train": 0, "embargo": 1, "val": 1, "test": 2}


def available_pool_sizes(future_end_sorted: np.ndarray, obs_end: np.ndarray) -> np.ndarray:
    return np.searchsorted(future_end_sorted, obs_end, side="right")


def sample_candidates(rng: np.random.Generator, pool_size: int, k: int, exclude: set[int],
                      order: np.ndarray) -> np.ndarray:
    """Uniformly sample k distinct rows from order[:pool_size], skipping rows in `exclude`."""
    chosen: list[int] = []
    seen: set[int] = set()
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


def generate_pairs(ep: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lcfg = cfg["labels"]
    rng = np.random.default_rng(int(lcfg["seed"]))
    k = int(lcfg["candidates_per_query"])
    order = np.argsort(ep["future_end"].to_numpy(), kind="stable")
    fe_sorted = ep["future_end"].to_numpy()[order]
    obs_end = ep["obs_end"].to_numpy()
    pool = available_pool_sizes(fe_sorted, obs_end)
    key = (ep["ticker"].astype(str) + "|" + ep["session_date"].astype(str)).to_numpy()
    rows = []
    for split in ["train", "val", "test"]:
        idx = np.flatnonzero((ep["split"] == split).to_numpy() & (pool >= 2 * k))
        if len(idx) == 0:
            log.warning("%s: no queries with an available pool >= %d", split, 2 * k)
            continue
        q_sel = np.sort(rng.choice(idx, size=min(int(lcfg["queries_per_split"]), len(idx)), replace=False))
        for q in q_sel:
            if lcfg.get("exclude_same_ticker_session", True):
                excl = set(np.flatnonzero(key == key[q]).tolist())
            else:
                excl = {int(q)}
            cands = sample_candidates(rng, int(pool[q]), k, excl, order)
            rows.append(pd.DataFrame({"q_row": q, "c_row": cands}))
        log.info("%s: %d queries x %d candidates", split, len(q_sel), k)
    return pd.concat(rows, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    lcfg = cfg["labels"]
    q_bars, h_bars = int(lcfg["query_bars"]), int(cfg["episodes"]["horizon_bars"])
    edir = episode_dir(cfg, q_bars, h_bars)
    ep = pd.read_parquet(edir / "episodes.parquet")
    tgt = pd.read_parquet(edir / "targets.parquet")
    if not (tgt["episode_id"].to_numpy() == ep["episode_id"].to_numpy()).all():
        raise AssertionError("targets table is not row-aligned with episodes; rebuild episodes")
    y = tgt[target_columns(h_bars)].to_numpy(float)

    pairs = generate_pairs(ep, cfg)
    q, c = pairs["q_row"].to_numpy(), pairs["c_row"].to_numpy()
    # Safety: every candidate's outcome must be known at query time, and splits never look forward.
    if not (ep["future_end"].to_numpy()[c] <= ep["obs_end"].to_numpy()[q]).all():
        raise AssertionError("candidate availability violated")
    qs = ep["split"].to_numpy()[q]
    cs = ep["split"].to_numpy()[c]
    if not all(SPLIT_ORDER[b] <= SPLIT_ORDER[a] for a, b in zip(qs, cs)):
        raise AssertionError("a candidate comes from a later split than its query")

    if lcfg["distance"] != "rmse":
        raise ValueError(f"unsupported distance {lcfg['distance']}")
    dist = np.sqrt(np.mean((y[q] - y[c]) ** 2, axis=1))
    train_pairs = (qs == "train") & (cs == "train")
    thresholds = np.quantile(dist[train_pairs], lcfg["grade_quantiles"])
    grade = np.zeros(len(dist), dtype=np.int8)
    for g, thr in zip([3, 2, 1], thresholds):
        grade[(grade == 0) & (dist <= thr)] = g
    temp = float(np.median(dist[train_pairs])) if lcfg["temperature"] == "train_median" else float(lcfg["temperature"])
    labels = pd.DataFrame({
        "query_id": ep["episode_id"].to_numpy()[q], "candidate_id": ep["episode_id"].to_numpy()[c],
        "query_split": qs, "candidate_split": cs, "distance": dist.astype(np.float32),
        "grade": grade, "score": np.exp(-dist / temp).astype(np.float32),
    })
    out = cfg_path(cfg, "processed_dir") / "labels" / f"q{q_bars:02d}_h{h_bars:02d}"
    out.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out / "labels.parquet", index=False)
    grade_counts = {s: {int(k): int(v) for k, v in labels[labels.query_split == s]["grade"]
                        .value_counts().sort_index().items()} for s in ["train", "val", "test"]}
    cand_counts = labels.groupby(["query_split", "candidate_split"]).size().unstack(fill_value=0)
    write_json(out / "label_config.json", {
        "definition": "RMSE between 12-step future cumulative log-return trajectories; graded by train-only "
                      "distance quantiles; score = exp(-d/T)",
        "labels_config": lcfg, "episode_dir": str(edir.name),
        "grade_thresholds": {"grade3_max_distance": float(thresholds[0]),
                             "grade2_max_distance": float(thresholds[1]),
                             "grade1_max_distance": float(thresholds[2])},
        "temperature": temp,
        "n_pairs": int(len(labels)),
        "n_queries": {s: int(labels[labels.query_split == s]["query_id"].nunique()) for s in ["train", "val", "test"]},
        "grade_counts_by_query_split": grade_counts,
        "candidate_split_counts_by_query_split": {i: {k: int(v) for k, v in r.items()}
                                                  for i, r in cand_counts.iterrows()},
        "availability_rule": "candidate.future_end <= query.obs_end; same ticker-session excluded",
    })
    log.info("wrote %d labelled pairs to %s; thresholds=%s T=%.6f", len(labels), out, thresholds, temp)


if __name__ == "__main__":
    main()
