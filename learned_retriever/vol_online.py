"""Round 7 (E29): predvol with an online level correction, and paired CIs for the vol-forecast metrics.

predvol_ol = ls_predvol + 0.5 log(L_d), where L_d is an EWMA over finished sessions of the per-session mean of
exp(2 (t - ls_predvol)), t = log(rms of the 12 future 5-min steps + 1e-7). L_d only uses sessions strictly before d
(the EWMA series is shifted by one session), so at a query's decision time every session it uses is closed. History:
the sessions of --splits (train + val by default; train rows carry out-of-fold ls_predvol). The first session gets no
correction. The half-life (in sessions) is picked from --hls on train-dev (train rows from 2024-10-01) by raw QLIKE.

Vol metrics on all episodes of --metric-split (val by default; test only in the gated final run), overall and Q4
(observed rv >= 0.00618):
  qlike      as vol_baselines.py: h = k exp(2 ls) with k = mean(fsr^2 / exp(2 ls)) over train rows
  qlike_raw  the same with k = 1 (no level correction at all; the online level is meant to do that job)
  mse_log    mean (ls - t)^2;  ic  Spearman
vol_ci.csv: per-row differences (model - predvol; negative = the model is better), iid bootstrap over episodes
and clustered by session date, 2,000 resamples each.

python vol_online.py <si650_root> <volfc_dir> <out_dir>
Output: <out>/volfc_ol.parquet (row, ls_predvol_ol; NaN outside --splits), vol_online.json, vol_metrics_r7.csv,
vol_ci.csv, vol_monthly.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEV_START = "2024-10-01"
Q4_EDGE = 0.00618
MODELS = ["rv_hour", "rv_open", "ewma", "tod", "har", "har_tod", "histgb", "predvol", "predvol_ol"]

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("volfc_dir")
ap.add_argument("out")
ap.add_argument("--hls", nargs="+", type=float, default=[20, 60, 120])
ap.add_argument("--splits", nargs="+", default=["train", "val"])
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--hl", type=float, help="use this frozen half-life instead of picking one on train-dev (test run)")
ap.add_argument("--metric-split", default="val", help="split the metrics, CIs and monthly table are computed on")
cli = ap.parse_args()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)

ep_dir = Path(cli.si650_root).expanduser() / "data/processed/episodes/q12_h12"
ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split", "session_date"])
ep = ep.sort_values("row").reset_index(drop=True)
n = len(ep)
assert (ep.row.to_numpy() == np.arange(n)).all()
split = ep.split.to_numpy()
sess = ep.session_date.astype(str).to_numpy()
train, val = split == "train", split == "val"
# rows the metrics are computed on; the default (val) gives the round-7 E29 files unchanged
msp = split == cli.metric_split
MS = cli.metric_split
tdev = train & (sess >= DEV_START)
hist = np.isin(split, cli.splits)

tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
del tgt
steps = np.diff(np.concatenate([np.zeros((n, 1)), y], 1), axis=1)
fsr = np.sqrt((steps ** 2).mean(1))
t = np.log(fsr + 1e-7)
ret = np.asarray(np.load(ep_dir / "features_raw.npy", mmap_mode="r")[:, :, 0], dtype=np.float64)
q4 = np.sqrt((ret ** 2).sum(1)) >= Q4_EDGE
del ret, y, steps

vf = pd.read_parquet(Path(cli.volfc_dir).expanduser() / "volfc.parquet")
assert (vf.row.to_numpy() == np.arange(n)).all()
ls = {c[3:]: vf[c].to_numpy(np.float64) for c in vf.columns if c.startswith("ls_")}
del vf

# per-session mean ratio over the history sessions, in date order
r = np.exp(2 * (t - ls["predvol"]))
daily = pd.Series(r[hist]).groupby(sess[hist]).mean().sort_index()


def online(hl):
    lev = daily.ewm(halflife=hl).mean().shift(1)  # only finished sessions
    sh = (0.5 * np.log(lev)).fillna(0.0)
    out_ = np.full(n, np.nan)
    out_[hist] = ls["predvol"][hist] + sh.reindex(sess[hist]).to_numpy()
    return out_, sh


def qlike_raw(p, m):
    s2 = np.maximum(fsr[m], 1e-6) ** 2
    h = np.exp(2 * p[m])
    return s2 / h - np.log(s2 / h) - 1


tune = {}
for hl in cli.hls:
    p, _ = online(hl)
    tune[hl] = float(qlike_raw(p, tdev).mean())
hl_best = min(tune, key=tune.get) if cli.hl is None else cli.hl
ls["predvol_ol"], shift = online(hl_best)
print("train-dev raw QLIKE by half-life:", tune, "-> picked", hl_best, flush=True)
print("train-dev raw QLIKE of predvol (no correction):", float(qlike_raw(ls["predvol"], tdev).mean()), flush=True)

pd.DataFrame({"row": np.arange(n), "ls_predvol_ol": ls["predvol_ol"].astype(np.float32)}).to_parquet(
    out / "volfc_ol.parquet", index=False)

# ---- metrics and CIs on all episodes of the metric split
per = {}
rows = []
s2all = np.maximum(fsr, 1e-6) ** 2
for m in MODELS:
    kq = float(np.mean((fsr ** 2 / np.exp(2 * ls[m]))[train & np.isfinite(ls[m])]))
    h = kq * np.exp(2 * ls[m])
    ql = s2all / h - np.log(s2all / h) - 1
    hr = np.exp(2 * ls[m])
    qr = s2all / hr - np.log(s2all / hr) - 1
    per[m] = {"qlike": ql, "qlike_raw": qr, "mse_log": (ls[m] - t) ** 2}
    for qn, qm in (("all", msp), ("Q4", msp & q4)):
        assert np.isfinite(ls[m][qm]).all(), m
        rows.append({"model": m, "subset": f"{MS} {qn}", "n": int(qm.sum()), "k_train": kq,
                     "ic": float(spearmanr(ls[m][qm], fsr[qm]).correlation),
                     **{k: float(v[qm].mean()) for k, v in per[m].items()}})
met = pd.DataFrame(rows)
met.to_csv(out / "vol_metrics_r7.csv", index=False)
print(met.to_string(), flush=True)


def boot_iid(D, nb, seed=650):
    """95% CI of the column means of D (n, k), resampling rows; counts via bincount so memory stays small."""
    rr = np.random.default_rng(seed)
    nn = len(D)
    b = np.empty((nb, D.shape[1]))
    for i in range(nb):
        c = np.bincount(rr.integers(0, nn, nn), minlength=nn)
        b[i] = c @ D / nn
    return np.quantile(b, 0.025, 0), np.quantile(b, 0.975, 0)


def boot_cl(D, g, nb, seed=650):
    codes, uniq = pd.factorize(g)
    G = len(uniq)
    S = np.stack([np.bincount(codes, weights=D[:, j], minlength=G) for j in range(D.shape[1])], 1)
    cnt = np.bincount(codes, minlength=G).astype(np.float64)
    rr = np.random.default_rng(seed)
    b = np.empty((nb, D.shape[1]))
    for i in range(nb):
        idx = rr.integers(0, G, G)
        b[i] = S[idx].sum(0) / cnt[idx].sum()
    return np.quantile(b, 0.025, 0), np.quantile(b, 0.975, 0)


cis = []
keys = [(m, k) for m in MODELS if m != "predvol" for k in ("qlike", "qlike_raw", "mse_log")]
for qn, qm in (("all", msp), ("Q4", msp & q4)):
    D = np.stack([per[m][k][qm] - per["predvol"][k][qm] for m, k in keys], 1)
    lo, hi = boot_iid(D, cli.n_boot)
    clo, chi = boot_cl(D, sess[qm], cli.n_boot)
    for j, (m, k) in enumerate(keys):
        cis.append({"model": m, "metric": k, "subset": f"{MS} {qn}", "diff_vs_predvol": float(D[:, j].mean()),
                    "lo": lo[j], "hi": hi[j], "cl_lo": clo[j], "cl_hi": chi[j]})
    print(f"CIs done for {MS} {qn}", flush=True)
ci = pd.DataFrame(cis)
ci.to_csv(out / "vol_ci.csv", index=False)
print(ci.to_string(), flush=True)

mon = pd.Series(sess).str[:7].to_numpy()
mrows = []
for mo in sorted(set(mon[msp])):
    mm = msp & (mon == mo)
    mrows.append({"month": mo, "n": int(mm.sum()), "shift_used_mean": float((ls["predvol_ol"] - ls["predvol"])[mm].mean()),
                  "qlike_raw predvol": float(per["predvol"]["qlike_raw"][mm].mean()),
                  "qlike_raw predvol_ol": float(per["predvol_ol"]["qlike_raw"][mm].mean()),
                  "qlike predvol": float(per["predvol"]["qlike"][mm].mean())})
pd.DataFrame(mrows).to_csv(out / "vol_monthly.csv", index=False)
print(pd.DataFrame(mrows).to_string(), flush=True)
info = {
    "rule": "ls_predvol + 0.5 log(EWMA over finished sessions of the per-session mean exp(2 (t - ls_predvol))), "
            "shifted one session; history = sessions of " + "+".join(cli.splits),
    "halflife_grid": cli.hls, "train_dev_qlike_raw": {str(k): v for k, v in tune.items()}, "halflife": hl_best,
    "train_dev_qlike_raw_predvol": float(qlike_raw(ls["predvol"], tdev).mean())}
if MS != "val":
    info["metric_split"] = MS   # only recorded when it differs, so the default run writes the same json as before
(out / "vol_online.json").write_text(json.dumps(info, indent=1))
print("done", flush=True)
