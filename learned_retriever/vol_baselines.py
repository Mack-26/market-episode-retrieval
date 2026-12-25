"""Round 5 (E20): volatility forecasts of the next hour's 5-minute step size, for every episode.

Target: t = log(rms of the 12 future 5-minute steps + 1e-7), the same quantity as the explorer's voldiag.py.
Every input is known at the episode's decision time (obs_end):
  lw    log rms of the 12 observed returns          lso   log rv_since_open
  lpd   log rv_prev_day                             lp5   log rv_prev_5d
  lp22  log rms of the bar returns over the previous 22 sessions of the same ticker (from bars_5min, earlier
        sessions only; bar return = log(C_b / C_b-1), log(C_b / O_b) when the previous bin is missing)
  lspy  log spy_rv                                  ltod  ticker x tod mean of t over the fit rows
  ltod_obs  the same table read 60 minutes earlier (the observed hour's normal level)
Missing values (first sessions) get the train median before the log.

Models (prediction = log sigma-hat per step):
  rv_hour   lw + offset          rv_open  lso + offset          tod  ltod
  ewma      EWMA of squared observed returns started at the since-open level, halflife from {1,2,3,6,12} bars
  har       OLS on lw, lso, lpd, lp5, lp22
  har_tod   OLS on lw - ltod_obs, lso, lpd, lp5, lp22, ltod, lspy
  predvol   the PredVol ridge design (scaled obs 60 + z ctx 18 + log-vol state 5 + 1, lambda 10) refitted to t
  histgb    sklearn HistGradientBoostingRegressor on 13 vol / ctx features; grid lr {0.03, 0.1} x leaves {31, 127},
            iterations by early stopping on train-dev
Fitting: hyperparameters (EWMA halflife, HistGB config and iterations) are chosen by fitting on train sessions
before 2024-10-01 and scoring MSE of log vol on train-dev (train sessions 2024-10-01..2024-12-31).
volfc.parquet then holds, per model, ls_<model>:
  train rows  5-fold date-block out-of-fold predictions (contiguous blocks of train sessions; each block is
              predicted by a fit on the other four), so candidate-side use of the forecast is not in-sample
  other rows  the fit on all train rows
vol_metrics.csv: IC (Spearman), QLIKE (with a train-OOF level correction) and MSE of log vol, on train-dev
(fit-before-dev model), all val, the E11 queries, overall and Q4.

Run (torch venv, it has sklearn/scipy): python vol_baselines.py <si650_root> <e11_labels.parquet> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEV_START = "2024-10-01"
t0 = time.time()
si650 = Path(sys.argv[1]).expanduser()
e11_path = Path(sys.argv[2]).expanduser()
out = Path(sys.argv[3]).expanduser()
out.mkdir(parents=True, exist_ok=True)
proc = si650 / "data/processed"
ep_dir = proc / "episodes/q12_h12"


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split", "ticker", "session_date"])
ep = ep.sort_values("row").reset_index(drop=True)
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
n = len(ep)
split = ep.split.to_numpy()
train = split == "train"
val = split == "val"
sess = ep.session_date.astype(str).to_numpy()
fit_pre = train & (sess < DEV_START)
tdev = train & (sess >= DEV_START)
tick = ep.ticker.astype(str).to_numpy()

tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
del tgt
steps = np.diff(np.concatenate([np.zeros((n, 1)), y], 1), axis=1)
fsr = np.sqrt((steps ** 2).mean(1))
t = np.log(fsr + 1e-7)
del steps
ret = np.asarray(np.load(ep_dir / "features_raw.npy", mmap_mode="r")[:, :, 0], dtype=np.float64)
rv_sum = np.sqrt((ret ** 2).sum(1))
q_edges = np.quantile(rv_sum[train], [0.25, 0.5, 0.75])
q4 = rv_sum >= q_edges[2]
ctx = pd.read_parquet(ep_dir / "context_features.parquet").sort_values("row")
assert (ctx.row.to_numpy() == np.arange(n)).all()

# previous-22-session rms of the bar returns, per ticker, earlier sessions only
p22 = {}
for tk in np.unique(tick):
    b = pd.read_parquet(proc / f"bars_5min/{tk}.parquet", columns=["session_date", "bin_index", "open", "close"])
    b = b.sort_values(["session_date", "bin_index"]).reset_index(drop=True)
    sd_ = b.session_date.astype(str).to_numpy()
    same = (sd_[1:] == sd_[:-1]) & (b.bin_index.to_numpy()[1:] == b.bin_index.to_numpy()[:-1] + 1)
    prev_close = np.concatenate([[np.nan], b.close.to_numpy()[:-1]])
    r = np.where(np.concatenate([[False], same]), np.log(b.close / prev_close), np.log(b.close / b.open))
    g = pd.DataFrame({"s": sd_, "r2": r ** 2}).groupby("s").r2.agg(["sum", "count"]).sort_index()
    ss = g["sum"].rolling(22, min_periods=5).sum().shift(1)
    cc = g["count"].rolling(22, min_periods=5).sum().shift(1)
    p22[tk] = np.sqrt(ss / cc)
key22 = pd.concat({tk: v for tk, v in p22.items()})
idx22 = pd.MultiIndex.from_arrays([tick, sess])
rv_prev22 = key22.reindex(idx22).to_numpy()
log(f"rv_prev22: {np.isnan(rv_prev22).mean():.4f} missing")


def lg(v):
    v = np.asarray(v, dtype=np.float64)
    med = np.nanmedian(v[train])
    return np.log(np.maximum(np.where(np.isfinite(v), v, med), 1e-6))


lw = lg(np.sqrt((ret ** 2).mean(1)))
lso, lpd, lp5, lspy = (lg(ctx[c].to_numpy()) for c in ["rv_since_open", "rv_prev_day", "rv_prev_5d", "spy_rv"])
lp22 = lg(rv_prev22)
tod = ctx.tod_min.to_numpy().astype(np.float64)
k_now = pd.Series(tick) + "_" + pd.Series(tod.astype(int)).astype(str)
k_obs = pd.Series(tick) + "_" + pd.Series((tod - 60).astype(int)).astype(str)
other = np.column_stack([np.nan_to_num(ctx.vol_abn.to_numpy()), np.abs(ctx.win_ret.to_numpy()),
                         np.abs(ctx.gap.fillna(0).to_numpy()), ctx.min_to_close.to_numpy()]).astype(np.float64)

# PredVol design (as retrieval_metrics.predvol_prediction), built once
Cm = np.nan_to_num(ctx.drop(columns=["row"]).to_numpy(np.float64))
Cz = np.clip((Cm - Cm[train].mean(0)) / (Cm[train].std(0) + 1e-12), -10, 10)
Xs = np.load(ep_dir / "features_scaled.npy").reshape(n, -1).astype(np.float64)
Xs = np.clip(np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0), -10, 10)
lg5 = lambda v: np.log(np.nan_to_num(v) + 1e-5)
V = np.stack([lg5(rv_sum), lg5(ctx.rv_since_open.to_numpy()), lg5(ctx.rv_prev_day.to_numpy()),
              lg5(ctx.spy_rv.to_numpy()), tod / 390.0], 1)
V = (V - V[train].mean(0)) / V[train].std(0)
V[:, 4] *= 0.5
FP = np.concatenate([Xs, Cz, V, np.ones((n, 1))], 1)
del Xs, Cm, Cz, V, ctx
log("inputs built")


def tod_table(mask):
    tab = pd.Series(t[mask]).groupby(k_now[mask].to_numpy()).mean()
    fill = float(t[mask].mean())
    return k_now.map(tab).fillna(fill).to_numpy(), k_obs.map(tab).fillna(fill).to_numpy()


def ols(X, mask):
    X1 = np.column_stack([X, np.ones(len(X))])
    w = np.linalg.lstsq(X1[mask], t[mask], rcond=None)[0]
    return X1 @ w


def ewma(hl):
    a = 1 - 0.5 ** (1 / hl)
    v = np.exp(2 * lso)
    for j in range(12):
        v = (1 - a) * v + a * ret[:, j] ** 2
    return 0.5 * np.log(v + 1e-12)


EWMA = {hl: ewma(hl) for hl in [1, 2, 3, 6, 12]}


def gb_design(ltod, ltod_obs):
    return np.column_stack([lw, lso, lpd, lp5, lp22, ltod, ltod_obs, lspy, tod, other])


def fit_gb(mask, lr, leaves, iters):
    m = HistGradientBoostingRegressor(max_iter=iters, learning_rate=lr, max_leaf_nodes=leaves, early_stopping=False,
                                      random_state=0)
    ltod, ltod_obs = tod_table(mask)
    Xg = gb_design(ltod, ltod_obs)
    m.fit(Xg[mask], t[mask])
    return m.predict(Xg)


def fit_all(mask, hp):
    """Every model fitted on the rows in mask -> dict name -> prediction for all rows."""
    ltod, ltod_obs = tod_table(mask)
    off = lambda p: p + (t - p)[mask].mean()
    p = {"rv_hour": off(lw), "rv_open": off(lso), "ewma": off(EWMA[hp["ewma_hl"]]), "tod": ltod,
         "har": ols(np.column_stack([lw, lso, lpd, lp5, lp22]), mask),
         "har_tod": ols(np.column_stack([lw - ltod_obs, lso, lpd, lp5, lp22, ltod, lspy]), mask)}
    Ft = FP[mask]
    W = np.linalg.solve(Ft.T @ Ft + 10 * np.eye(FP.shape[1]), Ft.T @ t[mask])
    p["predvol"] = FP @ W
    p["histgb"] = fit_gb(mask, hp["gb_lr"], hp["gb_leaves"], hp["gb_iters"])
    return p


# ---- tuning on train-dev (fit before 2024-10-01)
mse = lambda p, m: float(np.mean((p - t)[m] ** 2))
hp = {}
ew = {hl: mse(v + (t - v)[fit_pre].mean(), tdev) for hl, v in EWMA.items()}
hp["ewma_hl"] = int(min(ew, key=ew.get))
log("EWMA train-dev MSE by halflife", {k: round(v, 5) for k, v in ew.items()}, "->", hp["ewma_hl"])
ltod_p, ltodo_p = tod_table(fit_pre)
Xg = gb_design(ltod_p, ltodo_p)
gb_log = []
best = None
for lr in [0.03, 0.1]:
    for leaves in [31, 127]:
        m = HistGradientBoostingRegressor(max_iter=25, learning_rate=lr, max_leaf_nodes=leaves, early_stopping=False,
                                          warm_start=True, random_state=0)
        bad, cur_best = 0, (np.inf, 0)
        for it in range(25, 2001, 25):
            m.set_params(max_iter=it)
            m.fit(Xg[fit_pre], t[fit_pre])
            e = float(np.mean((m.predict(Xg[tdev]) - t[tdev]) ** 2))
            gb_log.append({"lr": lr, "leaves": leaves, "iters": it, "tdev_mse": e})
            if e < cur_best[0] - 1e-6:
                cur_best, bad = (e, it), 0
            else:
                bad += 1
                if bad >= 4:
                    break
        log(f"HistGB lr {lr} leaves {leaves}: best train-dev MSE {cur_best[0]:.5f} at {cur_best[1]} iters")
        if best is None or cur_best[0] < best[0]:
            best = (cur_best[0], lr, leaves, cur_best[1])
hp.update({"gb_lr": best[1], "gb_leaves": best[2], "gb_iters": best[3]})
del Xg
pd.DataFrame(gb_log).to_csv(out / "histgb_tuning.csv", index=False)
log("hyperparameters", hp)

pre = fit_all(fit_pre, hp)
log("fit before dev done")

# ---- 5-fold date-block out-of-fold predictions for train rows, full-train fit for the rest
tr_sess = np.unique(sess[train])
blocks = np.array_split(tr_sess, 5)
models = list(pre)
final = {m: np.full(n, np.nan) for m in models}
for b_i, bl in enumerate(blocks):
    inb = train & np.isin(sess, bl)
    p = fit_all(train & ~inb, hp)
    for m in models:
        final[m][inb] = p[m][inb]
    log(f"OOF block {b_i}: sessions {bl[0]}..{bl[-1]} ({int(inb.sum()):,} rows)")
full = fit_all(train, hp)
for m in models:
    final[m][~train] = full[m][~train]
    assert np.isfinite(final[m]).all(), m
log("OOF and full fits done")

vf = pd.DataFrame({"row": np.arange(n), **{f"ls_{m}": final[m].astype(np.float32) for m in models}})
vf.to_parquet(out / "volfc.parquet", index=False)
(out / "volfc_config.json").write_text(json.dumps({
    "target": "log(rms of the 12 future 5-min steps + 1e-7)", "dev_start": DEV_START, "hp": hp,
    "oof_blocks": [[b[0], b[-1]] for b in blocks], "models": models, "q_edges": q_edges.tolist(),
    "columns": "ls_<model>: train rows 5-fold date-block OOF, other rows the full-train fit"}, indent=2))

# ---- metrics
e11 = pd.read_parquet(e11_path, columns=["query_id"]).query_id.unique()
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
e11m = np.zeros(n, bool)
e11m[row_of[e11].to_numpy()] = True
s2 = np.maximum(fsr, 1e-6) ** 2
rows = []
for m in models:
    # level correction for QLIKE from train OOF rows only
    kq = float(np.mean((fsr ** 2 / np.exp(2 * final[m]))[train]))
    for name, p, sub in [("train-dev (fit before dev)", pre[m], tdev), ("val all", final[m], val),
                         ("E11 queries", final[m], e11m)]:
        h = kq * np.exp(2 * p)
        ql = s2 / h - np.log(s2 / h) - 1
        for qn, qm in [("all", sub), ("Q4", sub & q4)]:
            rows.append({"model": m, "subset": name, "q": qn, "n": int(qm.sum()),
                         "ic": float(spearmanr(p[qm], fsr[qm]).correlation), "qlike": float(np.mean(ql[qm])),
                         "mse_log": float(np.mean((p - t)[qm] ** 2))})
vt = pd.DataFrame(rows)
vt.to_csv(out / "vol_metrics.csv", index=False)
print(vt.to_string(), flush=True)
log("done")
