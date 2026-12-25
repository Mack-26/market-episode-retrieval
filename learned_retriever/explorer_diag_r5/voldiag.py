"""Round-5 explorer diagnostic (val only): how strong are plain volatility forecasts and Gaussian path
forecasts built on them, next to the phase-1 retrievers?

Everything is fitted on train episodes. Scored on all val episodes (vol metrics) and on the E11-A half of
the val ES pool (path metrics, same Climatology reference as forecast_eval.py).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path.home() / "learned_retriever"))
from retrieval_metrics import ensemble_scores, herd_select, climatology_rows, predvol_prediction

ep_dir = Path.home() / "SI650_intraday_retrieval/data/processed/episodes/q12_h12"
pool = Path.home() / "learned_retriever/runs/round3/es_pool_val/processed/labels/q12_h12/labels.parquet"
out = Path(sys.argv[1])

ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split", "ticker"]).sort_values("row")
n = len(ep)
train = (ep.split == "train").to_numpy()
val = (ep.split == "val").to_numpy()
tgt = pd.read_parquet(ep_dir / "targets.parquet")
y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
del tgt
ret = np.asarray(np.load(ep_dir / "features_raw.npy", mmap_mode="r")[:, :, 0], dtype=np.float64)
rv_sum = np.sqrt((ret ** 2).sum(1))
q_edges = np.quantile(rv_sum[train], [0.25, 0.5, 0.75])
q4 = rv_sum >= q_edges[2]
steps = np.diff(np.concatenate([np.zeros((n, 1)), y], 1), axis=1)
fsr = np.sqrt((steps ** 2).mean(1))
t = np.log(fsr + 1e-7)
ctx = pd.read_parquet(ep_dir / "context_features.parquet").sort_values("row")
lg = lambda v: np.log(np.maximum(np.nan_to_num(v, nan=np.nanmedian(v[train])), 1e-6))
lw = lg(np.sqrt((ret ** 2).mean(1)))
lso, lpd, lp5, lspy = (lg(ctx[c].to_numpy()) for c in ["rv_since_open", "rv_prev_day", "rv_prev_5d", "spy_rv"])
tod = ctx.tod_min.to_numpy()
tick = ep.ticker.to_numpy()

# time-of-day profile of log future step rms, by ticker x tod, train only
prof = pd.DataFrame({"k": pd.Series(tick).astype(str) + "_" + pd.Series(tod).astype(str), "t": t})
ptab = prof[train].groupby("k").t.mean()
ltod = prof.k.map(ptab).fillna(t[train].mean()).to_numpy()
# profile of the observed hour too (same table shifted 60 min back), for a de-seasonalised HAR
kobs = pd.Series(tick).astype(str) + "_" + pd.Series(tod - 60).astype(str)
ltod_obs = kobs.map(ptab).fillna(t[train].mean()).to_numpy()


def ols(X, mask):
    X1 = np.column_stack([X, np.ones(len(X))])
    w = np.linalg.lstsq(X1[mask], t[mask], rcond=None)[0]
    return X1 @ w


preds = {}
preds["RV last hour"] = lw + (t - lw)[train].mean()
preds["RV since open"] = lso + (t - lso)[train].mean()
# EWMA of squared 5-min returns over the window, started at the since-open level; halflife picked on train
best = None
for hl in [1, 2, 3, 6, 12]:
    a = 1 - 0.5 ** (1 / hl)
    v = np.exp(2 * lso)
    for j in range(12):
        v = (1 - a) * v + a * ret[:, j] ** 2
    p = 0.5 * np.log(v + 1e-12)
    p = p + (t - p)[train].mean()
    m = np.mean((p - t)[train] ** 2)
    if best is None or m < best[0]:
        best = (m, hl, p)
preds[f"EWMA (hl {best[1]} bars)"] = best[2]
preds["TOD profile"] = ltod
preds["HAR"] = ols(np.column_stack([lw, lso, lpd, lp5]), train)
preds["HAR x TOD"] = ols(np.column_stack([lw - ltod_obs, lso, lpd, lp5, ltod, lspy]), train)
pr, _ = predvol_prediction(ep_dir, train, rv_sum, np.sqrt((y ** 2).mean(1)))
# predvol targets log rms of the cum path, not step rms; refit its output to the step-rms scale on train
preds["PredVol ridge (rescaled)"] = ols(pr[:, None], train)
Xg = np.column_stack([lw, lso, lpd, lp5, ltod, ltod_obs, lspy, tod, np.nan_to_num(ctx.vol_abn.to_numpy()),
                      np.abs(ctx.win_ret.to_numpy()), np.abs(ctx.gap.fillna(0).to_numpy()), ctx.min_to_close.to_numpy()])
tr_idx = np.random.default_rng(660).choice(np.flatnonzero(train), 400_000, replace=False)
gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, random_state=0)
gb.fit(Xg[tr_idx], t[tr_idx])
preds["HistGB vol"] = gb.predict(Xg)

rows = []
for name, p in preds.items():
    k = np.mean((fsr ** 2 / np.exp(2 * p))[train])  # level correction for QLIKE, train only
    h = k * np.exp(2 * p)
    s2 = np.maximum(fsr, 1e-6) ** 2
    ql = s2 / h - np.log(s2 / h) - 1
    for sub, m in [("val all", val), ("val Q4", val & q4)]:
        rows.append({"model": name, "subset": sub, "ic": spearmanr(p[m], fsr[m]).correlation,
                     "mse_log": np.mean((p - t)[m] ** 2), "qlike": np.mean(ql[m])})
vt = pd.DataFrame(rows)
print(vt.to_string(), flush=True)

# path forecasts on E11-A
lab = pd.read_parquet(pool, columns=["query_id"])
ids = np.sort(lab.query_id.unique())
perm = np.random.default_rng(655).permutation(len(ids))
A = ids[perm[:len(ids) // 2]]
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
QA = row_of[A].to_numpy()
YA = y[QA]
q4A = q4[QA]
clim = climatology_rows(train, 10)
es_clim = ensemble_scores(np.repeat(y[clim][None], len(QA), 0), YA)
print("Climatology A plain ES all / Q4", es_clim["es"].mean(), es_clim["es"][q4A].mean(), flush=True)
rng = np.random.default_rng(661)
hz = np.arange(1, 13)
trs = rng.choice(np.flatnonzero(train), 20_000, replace=False)


def gauss_crps_cum(sig, yy):
    # analytic CRPS of N(0, h sig^2) per horizon, mean over h
    from scipy.stats import norm
    s = sig[:, None] * np.sqrt(hz)[None]
    z = yy / s
    return (s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))).mean(1)


prow = []
for name in ["RV last hour", "HAR", "HAR x TOD", "HistGB vol"]:
    p = preds[name]
    # scale multiplier picked on train by analytic CRPS
    cs = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    c = cs[int(np.argmin([gauss_crps_cum(c_ * np.exp(p[trs]), y[trs]).mean() for c_ in cs]))]
    sig = c * np.exp(p[QA])
    for dist in ["gauss", "t4"]:
        for N in [10, 50]:
            z = rng.standard_normal((len(QA), N, 12))
            if dist == "t4":
                z = rng.standard_t(4, (len(QA), N, 12)) / np.sqrt(2.0)
            X = np.cumsum(z * sig[:, None, None], -1)
            if N > 10:
                X = np.take_along_axis(X, herd_select(X, 10)[..., None], 1)
            s = ensemble_scores(X, YA)
            r = {"model": f"{dist} x {name} (c={c})", "N": N}
            for sub, m in [("all", np.ones(len(QA), bool)), ("Q4", q4A)]:
                r[f"es_skill_{sub}"] = 1 - s["es"][m].mean() / es_clim["es"][m].mean()
                r[f"esf_skill_{sub}"] = 1 - s["es_fair"][m].mean() / es_clim["es_fair"][m].mean()
                r[f"crps_skill_{sub}"] = 1 - s["crps"][m].mean() / es_clim["crps"][m].mean()
                r[f"cov80_{sub}"] = s["cov80"][m].mean()
            prow.append(r)
            print(r, flush=True)
    # filtered historical simulation: 50 random train futures, each divided by its own forecast vol
    cand = rng.choice(np.flatnonzero(train), (len(QA), 50))
    X = y[cand] / np.exp(p[cand])[..., None] * np.exp(p[QA])[:, None, None]
    X = np.take_along_axis(X, herd_select(X, 10)[..., None], 1)
    s = ensemble_scores(X, YA)
    r = {"model": f"FHS x {name}", "N": 50}
    for sub, m in [("all", np.ones(len(QA), bool)), ("Q4", q4A)]:
        r[f"es_skill_{sub}"] = 1 - s["es"][m].mean() / es_clim["es"][m].mean()
        r[f"esf_skill_{sub}"] = 1 - s["es_fair"][m].mean() / es_clim["es_fair"][m].mean()
        r[f"crps_skill_{sub}"] = 1 - s["crps"][m].mean() / es_clim["crps"][m].mean()
        r[f"cov80_{sub}"] = s["cov80"][m].mean()
    prow.append(r)
    print(r, flush=True)
out.mkdir(parents=True, exist_ok=True)
vt.to_csv(out / "vol_metrics.csv", index=False)
pd.DataFrame(prow).to_csv(out / "path_metrics_A.csv", index=False)
