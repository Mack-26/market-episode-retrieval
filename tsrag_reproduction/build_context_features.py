"""Per-episode context features for the SI650 episodes (q12_h12), beyond the window-local bars.

Every feature uses only data available at the decision time t = obs_end (end of the episode's
last observed bar); nothing from the future window. One row per episode (aligned with
episodes.parquet `row`), written to episodes/q12_h12/context_features.parquet.

Bar returns below are r_b = log(C_b / C_{b-1}) within a session (r_b = log(C_b / O_b) when the
previous bin is missing or b is the session's first bar). s / e = first / last observed bin.

  time of day
    tod_min          minutes from the session open to t
    min_to_close     minutes from t to the session close (XNYS calendar; early closes)
  earlier in the session
    ret_since_open   log(C_e / O_first bar of the session)
    rv_since_open    RMS of r over the session's bars up to e
    gap              log(O_first / last close of the previous session)
  longer volatility history (previous sessions only)
    rv_prev_day      RMS of r over the previous session
    rv_prev_5d       RMS of r over the previous 5 sessions
  market / sector in the same window (bins s..e of the same session)
    win_ret          this episode's summed 12 returns     (window-local, for reference)
    win_rv           RMS of this episode's 12 returns     (window-local; = Vol-match's input)
    spy_ret, spy_rv  log(C_e / O_s) and RMS of the 12 bar returns for SPY
    rel_ret          win_ret - spy_ret
    sector_ret       mean log(C_e / O_s) of the same-sector tickers (other tickers) in the same
                     window; ETFs use the other ETFs; XOM has no peer and gets spy_ret
  shape (window-local)
    trend            win_ret / (win_rv * sqrt(Q))          (move relative to its own noise)
    mom_last3        sum of the last 3 bar returns
    ac1              lag-1 autocorrelation of the 12 returns (0 if undefined)
    pos_in_range     (C_e - window low) / (window high - window low); 0.5 if flat
  volume
    vol_abn          mean log1p(volume) over the window minus its TRAIN mean for the same
                     ticker and start bin (volume relative to that time of day's normal)

Works for any bar size and query length (Q bars, read from the episode files).

Run (CPU): python build_context_features.py <si650_root> [--processed-dir P --tag T --bar MINUTES]
"""
import argparse
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

SECTOR = {"AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech", "AMD": "Tech", "AVGO": "Tech", "INTC": "Tech",
          "ORCL": "Tech", "GOOGL": "Comm", "NFLX": "Comm", "AMZN": "ConsDisc", "TSLA": "ConsDisc",
          "WMT": "Staples", "COST": "Staples", "JPM": "Fin", "BAC": "Fin", "XOM": "Energy",
          "SPY": "ETF", "QQQ": "ETF", "IWM": "ETF"}

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("--processed-dir", help="default: <si650_root>/data/processed")
ap.add_argument("--tag", default="q12_h12", help="episode directory name")
ap.add_argument("--bar", type=int, default=5, help="minutes per bar")
cli = ap.parse_args()
si650 = Path(cli.si650_root).expanduser()
proc = Path(cli.processed_dir).expanduser() if cli.processed_dir else si650 / "data/processed"
ep_dir = proc / "episodes" / cli.tag
BAR = cli.bar
NB = 390 // BAR  # bins in a regular session
ep = pd.read_parquet(ep_dir / "episodes.parquet",
                     columns=["episode_id", "ticker", "session_date", "start_bin_index", "query_bars", "split", "row"])
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
Q = int(ep.query_bars.iat[0])
assert (ep.query_bars == Q).all()
feats_raw = np.load(ep_dir / "features_raw.npy", mmap_mode="r")

# Dense [ticker, session, bin] price arrays (NaN = no bar).
tickers = sorted(SECTOR)
sessions = np.array(sorted(ep.session_date.astype(str).unique()))
cal = xc.get_calendar("XNYS")
n_bins = np.array([int((cal.session_close(str(d)) - cal.session_open(str(d))).total_seconds() // (60 * BAR))
                   for d in sessions])
T, D = len(tickers), len(sessions)
O, H, L, C = (np.full((T, D, NB), np.nan) for _ in range(4))
s_idx = {d: i for i, d in enumerate(sessions)}
for t_i, t in enumerate(tickers):
    b = pd.read_parquet(proc / f"bars_{BAR}min/{t}.parquet", columns=["session_date", "bin_index", "open", "high", "low", "close"])
    d_i = b.session_date.astype(str).map(s_idx)
    keep = d_i.notna().to_numpy()
    d_i, b_i = d_i[keep].astype(int).to_numpy(), b.bin_index.to_numpy()[keep]
    for arr, col in ((O, "open"), (H, "high"), (L, "low"), (C, "close")):
        arr[t_i, d_i, b_i] = b[col].to_numpy()[keep]

prev_c = np.concatenate([np.full((T, D, 1), np.nan), C[:, :, :-1]], axis=2)
r = np.where(np.isnan(prev_c), np.log(C / O), np.log(C / prev_c))  # NaN where no bar

# Session-level quantities.
has = ~np.isnan(C)
first_bin = np.argmax(has, axis=2)
last_bin = NB - 1 - np.argmax(has[:, :, ::-1], axis=2)
O_first = np.take_along_axis(O, first_bin[..., None], 2)[..., 0]
C_last = np.take_along_axis(C, last_bin[..., None], 2)[..., 0]
sq_sess = np.nansum(r ** 2, axis=2)
n_sess = has.sum(2)
gap_sess = np.concatenate([np.full((T, 1), np.nan), np.log(O_first[:, 1:] / C_last[:, :-1])], axis=1)
rv_prev1 = np.concatenate([np.full((T, 1), np.nan), np.sqrt(sq_sess / n_sess)[:, :-1]], axis=1)
csq = np.concatenate([np.zeros((T, 1)), np.cumsum(sq_sess, 1)], 1)
cn = np.concatenate([np.zeros((T, 1)), np.cumsum(n_sess, 1)], 1)
days, lo5 = np.arange(D), np.maximum(np.arange(D) - 5, 0)
with np.errstate(invalid="ignore", divide="ignore"):
    rv_prev5 = np.sqrt((csq[:, days] - csq[:, lo5]) / (cn[:, days] - cn[:, lo5]))
rv_prev5[:, 0] = np.nan
cum_sq_bin = np.nancumsum(r ** 2, axis=2)
cum_n_bin = np.cumsum(has, axis=2)

# Per-episode indices.
ti = ep.ticker.map({t: i for i, t in enumerate(tickers)}).to_numpy()
di = ep.session_date.astype(str).map(s_idx).to_numpy()
s = ep.start_bin_index.to_numpy()
e = s + Q - 1
win = s[:, None] + np.arange(Q)[None, :]
ret = np.asarray(feats_raw[:, :, 0], dtype=np.float64)
logv = np.asarray(feats_raw[:, :, 2], dtype=np.float64)

out = pd.DataFrame({"row": ep.row.to_numpy().astype(np.int32)})
out["tod_min"] = (e + 1) * BAR
out["min_to_close"] = (n_bins[di] - (e + 1)) * BAR
out["ret_since_open"] = np.log(C[ti, di, e] / O_first[ti, di])
out["rv_since_open"] = np.sqrt(cum_sq_bin[ti, di, e] / cum_n_bin[ti, di, e])
out["gap"] = gap_sess[ti, di]
out["rv_prev_day"] = rv_prev1[ti, di]
out["rv_prev_5d"] = rv_prev5[ti, di]
out["win_ret"] = ret.sum(1)
out["win_rv"] = np.sqrt((ret ** 2).mean(1))

spy = tickers.index("SPY")
with np.errstate(invalid="ignore"):
    spy_r = np.where(np.arange(Q)[None, :] == 0, np.log(C[spy, di[:, None], win] / O[spy, di[:, None], win]),
                     r[spy, di[:, None], win])
    out["spy_ret"] = np.log(C[spy, di, e] / O[spy, di, s])
    out["spy_rv"] = np.sqrt(np.nanmean(spy_r ** 2, axis=1))
out["rel_ret"] = out.win_ret - out.spy_ret
peer_rets = np.full((len(ep), T), np.nan)
ep_sector = ep.ticker.map(SECTOR).to_numpy()
for pj, p in enumerate(tickers):
    m = (ep_sector == SECTOR[p]) & (ep.ticker.to_numpy() != p)
    peer_rets[m, pj] = np.log(C[pj, di[m], e[m]] / O[pj, di[m], s[m]])
with np.errstate(invalid="ignore", divide="ignore"):
    sector_ret = np.nanmean(peer_rets, axis=1)
    out["sector_ret"] = np.where(np.isnan(sector_ret), out.spy_ret, sector_ret)
    out["trend"] = np.where(out.win_rv > 0, out.win_ret / (out.win_rv * np.sqrt(Q)), 0.0)
    out["mom_last3"] = ret[:, -3:].sum(1)
    a = ret[:, :-1] - ret[:, :-1].mean(1, keepdims=True)
    b2 = ret[:, 1:] - ret[:, 1:].mean(1, keepdims=True)
    den = np.sqrt((a ** 2).sum(1) * (b2 ** 2).sum(1))
    out["ac1"] = np.where(den > 0, (a * b2).sum(1) / den, 0.0)
    hi = np.nanmax(H[ti[:, None], di[:, None], win], 1)
    lo = np.nanmin(L[ti[:, None], di[:, None], win], 1)
    out["pos_in_range"] = np.where(hi > lo, (C[ti, di, e] - lo) / (hi - lo), 0.5)
mean_logv = logv.mean(1)
key = pd.MultiIndex.from_arrays([ep.ticker, s])
is_train = ep.split.to_numpy() == "train"
train_mean = pd.Series(mean_logv[is_train], index=key[is_train]).groupby(level=[0, 1]).mean()
out["vol_abn"] = mean_logv - train_mean.reindex(key).to_numpy()

feat_cols = [c for c in out.columns if c != "row"]
out[feat_cols] = out[feat_cols].astype(np.float32)
out.to_parquet(ep_dir / "context_features.parquet", index=False, compression="zstd")
desc = out[feat_cols].describe().T[["mean", "std", "min", "max"]]
desc["n_nan"] = out[feat_cols].isna().sum()
print(desc.to_string(float_format=lambda x: f"{x:.4g}"))
