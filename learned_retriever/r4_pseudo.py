"""Round 4 (E18): pseudo-runs built from existing score files, so evaluate.py and forecast_eval.py read them
like any other run (scores.parquet on the official val pool, scores_esval.parquet on the E11 pool, run.json).

  ens   r4_ens_original_s{K}: per query, z-score the 500 scores of each member run (seed K) and average them.
        Members: r1_symctx [original], r3_symctx_slow [original], r3_both_symctx [both].
  fuse  r4_fuse_<tag>_l<100*lambda>_original_s{K}: s = (1 - lambda) pct(X_sK) + lambda pct(Vol-match), with pct
        the per-query average-rank percentile and Vol-match = -|log rv_q - log rv_c| (observed windows only).

No new training and no new inputs: the members only ever saw observation-time features, and Vol-match uses the
observed 12 bars of query and candidate.

python r4_pseudo.py ens  <si650_root> <runs_root> <out_dir>
python r4_pseudo.py fuse <si650_root> <runs_root> <out_dir> --x-dir DIR_WITH_{seed} --tag NAME --lams 0.25 0.5 0.75
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["ens", "fuse"])
ap.add_argument("si650_root")
ap.add_argument("runs_root")
ap.add_argument("out_dir")
ap.add_argument("--x-dir", help="fuse: run folder with {seed} in it, e.g. round1/r1_symctx_original_s{seed}")
ap.add_argument("--tag", help="fuse: short name of X")
ap.add_argument("--lams", nargs="*", type=float, default=[0.25, 0.5, 0.75])
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
cli = ap.parse_args()
R = Path(cli.runs_root).expanduser()
out = Path(cli.out_dir).expanduser()
FILES = ("scores.parquet", "scores_esval.parquet")
MEMBERS = ["round1/r1_symctx_original_s{seed}", "round3/r3_symctx_slow_original_s{seed}",
           "round3/r3_both_symctx_both_s{seed}"]


def load(path):
    """score file -> (keys frame sorted by query then candidate, (nq, k) score matrix)."""
    s = pd.read_parquet(path).sort_values(["query_id", "candidate_id"], kind="stable").reset_index(drop=True)
    k = s.groupby("query_id").size()
    assert (k == k.iloc[0]).all()
    return s[["query_id", "candidate_id"]], s.score.to_numpy(np.float64).reshape(-1, int(k.iloc[0]))


def write(name, seed, keys, mats, meta):
    d = out / f"{name}_original_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    for f, (kf, m) in zip(FILES, zip(keys, mats)):
        o = kf.copy()
        o["score"] = m.ravel().astype(np.float32)
        o.to_parquet(d / f, index=False)
    run = {"name": name, "labels": "original", "seed": seed, "pseudo_run": True,
           "args": {"exp": name, "labels": "original", "seed": seed}, **meta}
    (d / "run.json").write_text(json.dumps(run, indent=2))
    print(f"wrote {d}", flush=True)


if cli.mode == "ens":
    for seed in cli.seeds:
        keys, mats = [], []
        for f in FILES:
            parts = [load(R / m.format(seed=seed) / f) for m in MEMBERS]
            for kf, _ in parts[1:]:
                assert kf.equals(parts[0][0]), f"{f}: member pairs differ"
            z = [(s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-12) for _, s in parts]
            keys.append(parts[0][0])
            mats.append(np.mean(z, 0))
        write("r4_ens", seed, keys, mats, {"ensemble": True, "members": [m.format(seed=seed) for m in MEMBERS],
                                            "combine": "mean of per-query z-scored scores"})
else:
    ep_dir = Path(cli.si650_root).expanduser() / "data/processed/episodes/q12_h12"
    ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row"]).sort_values("row")
    row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
    ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
    lrv = np.log(np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1)) + 1e-12)
    pct = lambda m: pd.DataFrame(m).rank(axis=1, method="average").to_numpy() / m.shape[1]
    for seed in cli.seeds:
        xd = R / cli.x_dir.format(seed=seed)
        keys, px, pv = [], [], []
        for f in FILES:
            kf, sx = load(xd / f)
            q = row_of[kf.query_id].to_numpy().reshape(sx.shape)
            c = row_of[kf.candidate_id].to_numpy().reshape(sx.shape)
            keys.append(kf)
            px.append(pct(sx))
            pv.append(pct(-np.abs(lrv[q] - lrv[c])))
        for lam in cli.lams:
            write(f"r4_fuse_{cli.tag}_l{int(round(100 * lam))}", seed, keys,
                  [(1 - lam) * a + lam * b for a, b in zip(px, pv)],
                  {"fusion": True, "x_run": str(xd), "lambda": lam,
                   "combine": "(1 - lambda) pct(X) + lambda pct(Vol-match), per query"})
