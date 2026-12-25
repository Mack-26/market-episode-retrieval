"""Round 5 (E22): retrieval x volatility hybrids on the E11 pool, from stored scores (no training).

For one retriever X (a learned run with scores_esval.parquet per seed, BM25, Vol-match, or the FHS control =
random train episodes instead of retrieved ones) and each seed:
  top-N   the N best-scored pool candidates, with forecast_eval's per-query tie-break (default_rng(650 + position
          of the query in the sorted pool), first permutation)
  (a) beta   each member path x_c is multiplied by (sigma_q / sigma_c)^beta, sigma = exp(ls_<vol model>) from
             volfc.parquet (train candidates: out-of-fold; val / embargo candidates: the full-train fit)
  (b) lambda the pool of N is the first N - round(lambda N) retrieved members plus round(lambda N) Gaussian draws
             with per-step sd c * sigma_q * w_h (c and the shape w from param_eval's train-dev tuning of
             "gauss x <vol model> (<shape>)"; the same draws for every X), then 10 members are herded from it
  (c) kappa  after herding, members are spread around their mean: m + kappa (x - m)
Scores per query (retrieval_metrics.ensemble_scores + log_rms_ratio) go to
<out>/hybrid_<tag>.npz under "<X>|s<seed>|N<N>|b<beta>|l<lambda>|k<kappa>|<metric>", plus query_id.

python hybrid_eval.py <si650_root> <pool_processed_dir> <baselines_dir> <volfc_dir> <param_tuning.json> <out>
    --x "r4_symctx_orglv [original]" --runs-dirs runs/round4 [--vol-model predvol --gauss-shape flat]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_metrics import ensemble_scores, herd_select, log_rms_ratio  # noqa: E402

SEED = 650
H = 12

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("pool_dir")
ap.add_argument("baselines_dir")
ap.add_argument("volfc_dir")
ap.add_argument("param_tuning")
ap.add_argument("out")
ap.add_argument("--x", required=True, help='"name [labels]" of a learned model, or BM25, Vol-match, FHS')
ap.add_argument("--runs-dirs", nargs="*", default=[])
ap.add_argument("--score-file", default="scores_esval.parquet")
ap.add_argument("--vol-model", default="predvol")
ap.add_argument("--gauss-shape", default="flat", choices=["flat", "tod"])
ap.add_argument("--ns", nargs="+", type=int, default=[50, 100])
ap.add_argument("--betas", nargs="+", type=float, default=[0.0, 0.5, 1.0])
ap.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
ap.add_argument("--kappas", nargs="+", type=float, default=[1.0, 1.1, 1.2, 1.3])
ap.add_argument("--max-queries", type=int, default=0, help="smoke test only")
ap.add_argument("--tag", help="output name (default from --x)")
cli = ap.parse_args()
t0 = time.time()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)
ep_dir = Path(cli.si650_root).expanduser() / "data/processed/episodes/q12_h12"


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split", "ticker"]).sort_values("row")
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
n = len(ep)
train = (ep.split == "train").to_numpy()
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
del tgt
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
rv = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))
vf = pd.read_parquet(Path(cli.volfc_dir).expanduser() / "volfc.parquet")
assert (vf.row.to_numpy() == np.arange(n)).all()
sig = np.exp(vf[f"ls_{cli.vol_model}"].to_numpy(np.float64))
del vf

lab = pd.read_parquet(Path(cli.pool_dir).expanduser() / "labels/q12_h12/labels.parquet",
                      columns=["query_id", "candidate_id", "query_split"])
assert (lab.query_split == "val").all()
lab = lab.drop(columns="query_split").sort_values("query_id", kind="stable").reset_index(drop=True)
k = int(lab.groupby("query_id").size().iloc[0])
all_ids = lab.query_id.to_numpy()[::k]
qpos = pd.Series(np.arange(len(all_ids)), index=all_ids)
if cli.max_queries:
    lab = lab[lab.query_id.isin(all_ids[:cli.max_queries])].reset_index(drop=True)
nq = len(lab) // k
qids = lab.query_id.to_numpy()[::k]
Q = row_of[qids].to_numpy()
C = row_of[lab.candidate_id].to_numpy().reshape(nq, k)
yQ = y[Q]
NMAX = max(cli.ns)

tie = np.empty((nq, k), dtype=np.int64)
for qi, pos in enumerate(qpos[qids].to_numpy()):
    tie[qi] = np.random.default_rng(SEED + int(pos)).permutation(k)

# the Gaussian component: tuned c and shape from param_eval, the same draws for every X
tun = json.loads(Path(cli.param_tuning).expanduser().read_text())
cfg_g = f"gauss x {cli.vol_model} ({cli.gauss_shape})"
c_g = tun[cfg_g]["c"]
if cli.gauss_shape == "tod":
    from param_shape import TodShape  # noqa: E402
    w = TodShape(cli.si650_root)(Q)
else:
    w = np.ones((nq, H))
G = np.cumsum(np.random.default_rng(720).standard_normal((nq, NMAX, H)) * (c_g * sig[Q][:, None] * w)[:, None, :], -1)
log(f"{nq} queries; Gaussian component {cfg_g} c {c_g}")

# score matrices of X, one per seed
if cli.x == "FHS":
    rows_by_seed = {0: np.random.default_rng(710).choice(np.flatnonzero(train), (nq, NMAX))}
else:
    if cli.x in ("BM25", "Vol-match"):
        if cli.x == "BM25":
            b = pd.read_parquet(Path(cli.baselines_dir).expanduser() / "scores_bm25.parquet")
            b = lab[["query_id", "candidate_id"]].merge(b, on=["query_id", "candidate_id"], how="left", validate="1:1")
            assert b.BM25.notna().all()
            mats = {0: b.BM25.to_numpy().reshape(nq, k)}
        else:
            lrv = np.log(rv + 1e-12)
            mats = {0: -np.abs(lrv[Q][:, None] - lrv[C])}
    else:
        mats = {}
        for d in cli.runs_dirs:
            for p in sorted(Path(d).expanduser().iterdir()):
                if not (p / cli.score_file).exists() or not (p / "run.json").exists():
                    continue
                meta = json.loads((p / "run.json").read_text())
                if f"{meta['name']} [{meta['labels']}]" != cli.x:
                    continue
                s = pd.read_parquet(p / cli.score_file)
                s = lab[["query_id", "candidate_id"]].merge(s, on=["query_id", "candidate_id"], how="left", validate="1:1")
                assert s.score.notna().all(), p
                mats[int(meta["seed"])] = s.score.to_numpy().reshape(nq, k)
        assert mats, f"no runs found for {cli.x}"
    rows_by_seed = {sd: np.take_along_axis(C, np.lexsort((tie, -m), axis=-1)[:, :NMAX], 1) for sd, m in mats.items()}
log(f"X = {cli.x}: seeds {sorted(rows_by_seed)}")

res = {"query_id": qids}
for sd, R in rows_by_seed.items():
    for beta in cli.betas:
        Xr = y[R] * ((sig[Q][:, None] / sig[R]) ** beta)[..., None]
        for N in cli.ns:
            for lam in cli.lams:
                ng = int(round(lam * N))
                pool = np.concatenate([Xr[:, :N - ng], G[:, :ng]], 1)
                if beta != cli.betas[0] and ng == N:
                    # a pure Gaussian pool does not depend on beta: copy the first one
                    for kap in cli.kappas:
                        for met in ("es", "es_fair", "crps", "cov80", "log_rms_ratio"):
                            src = f"{cli.x}|s{sd}|N{N}|b{cli.betas[0]:g}|l{lam:g}|k{kap:g}|{met}"
                            res[f"{cli.x}|s{sd}|N{N}|b{beta:g}|l{lam:g}|k{kap:g}|{met}"] = res[src]
                    continue
                M = np.take_along_axis(pool, herd_select(pool, 10)[..., None], 1)
                mu = M.mean(1, keepdims=True)
                for kap in cli.kappas:
                    Mk = mu + kap * (M - mu)
                    s = ensemble_scores(Mk, yQ)
                    s["log_rms_ratio"] = log_rms_ratio(Mk, yQ)
                    for met in ("es", "es_fair", "crps", "cov80", "log_rms_ratio"):
                        res[f"{cli.x}|s{sd}|N{N}|b{beta:g}|l{lam:g}|k{kap:g}|{met}"] = s[met].astype(np.float32)
        log(f"  seed {sd} beta {beta:g} done")
tag = cli.tag or cli.x.replace(" ", "_").replace("[", "").replace("]", "")
np.savez_compressed(out / f"hybrid_{tag}.npz", **res)
log(f"wrote {out / f'hybrid_{tag}.npz'} ({len(res) - 1} arrays)")
