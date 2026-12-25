"""Round 5 (E20b): parametric path forecasts built on the E20 volatility forecasts, scored like the retrievers.

For a query with log sigma-hat p (vol_baselines.py, volfc.parquet) the per-step sd is c * exp(p) * w_h, where
w_h = 1 (flat) or the time-of-day shape of the 12 future 5-minute bars (tod): sqrt of the train mean squared
5-min return by ticker x bar end minute (observed bars of train episodes before 2024-10-01), normalised so
that its rms over the 12 steps is 1. Path = cumulative sum of the steps. Laws:
  gauss  N(0, sd_h^2) steps
  t      Student-t steps scaled to unit variance, df from {3, 4, 6, 10}
  fhs    filtered historical simulation: the 5-min steps of random train episodes divided by their own
         (out-of-fold) sd forecast, times the query's sd
c (and df) are picked on 20,000 train-dev queries (sessions 2024-10-01..12-31) by mean CRPS over the 12
horizons (analytic for gauss, sample-based with 200 draws otherwise; FHS donors there come from train before
2024-10-01). Grid c in 0.70..1.50 step 0.05.

Delivery, as for the retrievers: N in {10, 50, 100, 200} draws per query (the first N of a fixed set of 200,
common random numbers across vol models), 10 members herded from the N (retrieval_metrics.herd_select; N = 10 is
the raw 10 draws). Scored on the E11 pool queries with retrieval_metrics.ensemble_scores (es, es_fair, crps,
cov80, cov_minmax) and log_rms_ratio. The full law is also scored with M = 1,000 draws: es_full (unbiased:
mean ||x - y|| - 1/2 mean ||x_i - x_i'|| over 500 disjoint pairs), crps_full (analytic for gauss, the fair sample
formula otherwise), cov80_full (10-90% band, target 0.8).

python param_eval.py <si650_root> <e11_labels.parquet> <volfc_dir> <out_dir> --models har histgb ...
writes <out_dir>/param_<model>.npz (per-query arrays, key "<config>|N<N>|<metric>", plus query_id) and
param_<model>_tuning.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_metrics import ensemble_scores, herd_select, log_rms_ratio  # noqa: E402

DEV_START = "2024-10-01"
C_GRID = np.round(np.arange(0.70, 1.501, 0.05), 2)
DFS = [3, 4, 6, 10]
H = 12

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("e11_labels")
ap.add_argument("volfc_dir")
ap.add_argument("out_dir")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--ns", nargs="+", type=int, default=[10, 50, 100, 200])
ap.add_argument("--full-m", type=int, default=1000)
ap.add_argument("--n-tune", type=int, default=20000)
ap.add_argument("--max-queries", type=int, default=0, help="smoke test: only the first queries")
ap.add_argument("--dists", nargs="+", default=["gauss", "t", "fhs"])
ap.add_argument("--shapes", nargs="+", default=["flat", "tod"])
ap.add_argument("--replica", action="store_true", help="also the explorer's gauss x model at c = 1.1, flat, no tuning")
cli = ap.parse_args()
t0 = time.time()
out = Path(cli.out_dir).expanduser()
out.mkdir(parents=True, exist_ok=True)
ep_dir = Path(cli.si650_root).expanduser() / "data/processed/episodes/q12_h12"


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split", "ticker", "session_date"])
ep = ep.sort_values("row").reset_index(drop=True)
n = len(ep)
train = (ep.split == "train").to_numpy()
sess = ep.session_date.astype(str).to_numpy()
fit_pre = train & (sess < DEV_START)
tdev = train & (sess >= DEV_START)
tick = ep.ticker.astype(str).to_numpy()
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
del tgt
steps = np.diff(np.concatenate([np.zeros((n, 1)), y], 1), axis=1)
ret = np.asarray(np.load(ep_dir / "features_raw.npy", mmap_mode="r")[:, :, 0], dtype=np.float64)
tod = pd.read_parquet(ep_dir / "context_features.parquet", columns=["row", "tod_min"]).sort_values("row")
tod = tod.tod_min.to_numpy().astype(int)
vf = pd.read_parquet(Path(cli.volfc_dir).expanduser() / "volfc.parquet")
assert (vf.row.to_numpy() == np.arange(n)).all()

# time-of-day step shape, from observed bars of train episodes before the dev period
tk_codes, tk_names = pd.factorize(tick)
end_min = tod[:, None] - 55 + 5 * np.arange(12)[None]              # minute (from the open) each observed bar ends
mm = fit_pre[:, None] & np.ones((1, 12), bool)
tab = pd.DataFrame({"k": (tk_codes[:, None] * 1000 + end_min)[mm], "r2": (ret ** 2)[mm]}).groupby("k").r2.mean()
glob = pd.DataFrame({"m": np.broadcast_to(end_min, ret.shape)[mm], "r2": (ret ** 2)[mm]}).groupby("m").r2.mean()
del mm


def tod_shape(rows):
    """(len(rows), 12) per-step relative sd for the future bars of these episodes, rms 1 over the 12 steps."""
    m = tod[rows][:, None] + 5 * np.arange(1, H + 1)[None]
    v = pd.Series((tk_codes[rows][:, None] * 1000 + m).ravel()).map(tab).to_numpy()
    g = pd.Series(m.ravel()).map(glob).to_numpy()
    v = np.where(np.isfinite(v), v, g)
    v = np.where(np.isfinite(v), v, np.nanmean(glob.to_numpy())).reshape(m.shape)
    w = np.sqrt(v)
    return w / np.sqrt((w ** 2).mean(1, keepdims=True))


def crps_gauss_cum(sd_cum, yy):
    """Analytic CRPS of N(0, sd_cum_h^2) per horizon, mean over the 12 horizons -> per query."""
    z = yy / sd_cum
    return (sd_cum * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))).mean(1)


def crps_sample(x, yy):
    """Fair sample CRPS per query: x (n, M, H) draws, yy (n, H); mean over H."""
    M = x.shape[1]
    a = np.abs(x - yy[:, None, :]).mean(1)
    xs = np.sort(x, axis=1)
    wts = (2 * np.arange(M) - M + 1)[None, :, None]
    b = (wts * xs).sum(1) / (M * (M - 1))     # = 1/2 E|X - X'| with the fair denominator
    return (a - b).mean(1)


def crps_sample_parts(base, yy):
    """For draws c * base: CRPS(c) = mean|c base - y| - c * spread. Returns the spread (n,) and a callable."""
    M = base.shape[1]
    xs = np.sort(base, axis=1)
    wts = (2 * np.arange(M) - M + 1)[None, :, None]
    spread = ((wts * xs).sum(1) / (M * (M - 1))).mean(1)
    return spread, lambda c: np.abs(c * base - yy[:, None, :]).mean((1, 2)) - c * spread


def unit_t(r, df, shape):
    return r.standard_t(df, shape) / np.sqrt(df / (df - 2))


def std_steps(rows, model, shape):
    """Steps of donor episodes over their own sd forecast (and tod shape) -> unit-scale steps."""
    s = np.exp(vf[f"ls_{model}"].to_numpy()[rows].astype(np.float64))
    z = steps[rows] / s[..., None]
    if shape == "tod":
        z = z / tod_shape(rows.ravel()).reshape(z.shape)
    return z


def scale_of(rows, model, shape):
    """(len(rows), 12) per-step sd before the multiplier c."""
    s = np.exp(vf[f"ls_{model}"].to_numpy()[rows].astype(np.float64))[:, None]
    return s * (tod_shape(rows) if shape == "tod" else np.ones((1, H)))


# ---- tuning queries (train-dev) and E11 queries
r_t = np.random.default_rng(680)
TQ = np.sort(r_t.choice(np.flatnonzero(tdev), cli.n_tune, replace=False))
yT = y[TQ]
lab = pd.read_parquet(Path(cli.e11_labels).expanduser(), columns=["query_id"])
qids = np.sort(lab.query_id.unique())
if cli.max_queries:
    qids = qids[:cli.max_queries]
Q = row_of[qids].to_numpy()
yQ = y[Q]
nq = len(Q)
NMAX = max(cli.ns)
log(f"{nq} E11 queries, {len(TQ)} train-dev tuning queries, models {cli.models}")

# common random numbers: the same unit draws for every vol model
rT = np.random.default_rng(681)
baseT = {"gauss": rT.standard_normal((len(TQ), 200, H))}
for df in DFS:
    baseT[f"t{df}"] = unit_t(rT, df, (len(TQ), 200, H))
donT = np.random.default_rng(682).choice(np.flatnonzero(fit_pre), (len(TQ), 200))
rq = np.random.default_rng(690)
baseQ = {"gauss": rq.standard_normal((nq, NMAX, H))}
for df in DFS:
    baseQ[f"t{df}"] = unit_t(np.random.default_rng(691 + df), df, (nq, NMAX, H))
donQ = np.random.default_rng(692).choice(np.flatnonzero(train), (nq, NMAX))

res = {"query_id": qids}
tuning = {}


def score_members(X, tagname):
    """X: (nq, N, H) paths -> herd to 10, store the per-query metrics under tagname."""
    N = X.shape[1]
    if N > 10:
        X = np.take_along_axis(X, herd_select(X, 10)[..., None], 1)
    s = ensemble_scores(X, yQ)
    s["log_rms_ratio"] = log_rms_ratio(X, yQ)
    for k, v in s.items():
        res[f"{tagname}|N{N}|{k}"] = v.astype(np.float32)


def full_law(cfg, model, dist, shape, c, df):
    """Full predictive law with M draws, in chunks of queries."""
    M = cli.full_m
    r = np.random.default_rng(700 + DFS.index(df) if dist == "t" else 699 if dist == "gauss" else 698)
    es, cr, cv, lr = (np.empty(nq) for _ in range(4))
    for s0 in range(0, nq, 250):
        rows = Q[s0:s0 + 250]
        sc = c * scale_of(rows, model, shape)
        if dist == "gauss":
            z = r.standard_normal((len(rows), M, H))
        elif dist == "t":
            z = unit_t(r, df, (len(rows), M, H))
        else:
            don = r.choice(np.flatnonzero(train), (len(rows), M))
            z = std_steps(don, model, shape)
        X = np.cumsum(z * sc[:, None, :], -1)
        yy = yQ[s0:s0 + 250]
        a = np.linalg.norm(X - yy[:, None], axis=-1).mean(1)
        b = np.linalg.norm(X[:, :M // 2] - X[:, M // 2:], axis=-1).mean(1)
        es[s0:s0 + 250] = a - 0.5 * b
        if dist == "gauss":
            cr[s0:s0 + 250] = crps_gauss_cum(np.sqrt(np.cumsum(sc ** 2, 1)), yy)
        else:
            cr[s0:s0 + 250] = crps_sample(X, yy)
        lo, hi = np.quantile(X[:, :, -1], [0.1, 0.9], axis=1)
        cv[s0:s0 + 250] = (yy[:, -1] >= lo) & (yy[:, -1] <= hi)
        lr[s0:s0 + 250] = log_rms_ratio(X, yy)
    for k, v in {"es_full": es, "crps_full": cr, "cov80_full": cv, "log_rms_ratio_full": lr}.items():
        res[f"{cfg}|full|{k}"] = v.astype(np.float32)


for model in cli.models:
    for shape in cli.shapes:
        scT = scale_of(TQ, model, shape)
        for dist in cli.dists:
            cfg = f"{dist} x {model} ({shape})"
            # tune c (and df) on train-dev by mean CRPS
            if dist == "gauss":
                curve = {float(c): float(crps_gauss_cum(c * np.sqrt(np.cumsum(scT ** 2, 1)), yT).mean()) for c in C_GRID}
                c_best, df_best = min(curve, key=curve.get), None
                tuning[cfg] = {"c": c_best, "crps_curve": curve}
            else:
                best, curves = None, {}
                for df in (DFS if dist == "t" else [None]):
                    z = baseT[f"t{df}"] if dist == "t" else std_steps(donT, model, shape)
                    base = np.cumsum(z * scT[:, None, :], -1)
                    _, f = crps_sample_parts(base, yT)
                    curve = {float(c): float(f(c).mean()) for c in C_GRID}
                    curves[str(df)] = curve
                    cb = min(curve, key=curve.get)
                    if best is None or curve[cb] < best[0]:
                        best = (curve[cb], cb, df)
                    del base
                c_best, df_best = best[1], best[2]
                tuning[cfg] = {"c": c_best, "df": df_best, "crps_curves": curves}
            log(f"{cfg}: c {c_best} df {df_best} (train-dev CRPS)")
            # E11 delivery: N draws herded to 10
            scQ = c_best * scale_of(Q, model, shape)
            if dist == "gauss":
                z = baseQ["gauss"]
            elif dist == "t":
                z = baseQ[f"t{df_best}"]
            else:
                z = std_steps(donQ, model, shape)
            X = np.cumsum(z * scQ[:, None, :], -1)
            for N in cli.ns:
                score_members(X[:, :N], cfg)
            del X, z
            full_law(cfg, model, dist, shape, c_best, df_best)
            log(f"  scored {cfg}")
    if cli.replica and "gauss" in cli.dists:
        cfg = f"replica gauss x {model} (c 1.1, flat)"
        X = np.cumsum(baseQ["gauss"] * (1.1 * scale_of(Q, model, "flat"))[:, None, :], -1)
        for N in (10, 50):
            score_members(X[:, :N], cfg)
        del X
    tag = "_".join(cli.models)
np.savez_compressed(out / f"param_{tag}.npz", **res)
(out / f"param_{tag}_tuning.json").write_text(json.dumps(tuning, indent=1))
log(f"wrote {out / f'param_{tag}.npz'} ({len(res) - 1} arrays)")
