"""Stage 4: build query/historical episodes, observed-window features, and future targets.

Episode definition (query length L bars, horizon H bars; primary L = H = 12 five-minute bars):
  * L + H consecutive quality_ok 5-minute bins, all in one trading session, with no missing
    bin in between. Windows never cross missing bins, overnight gaps, or session boundaries.
  * Observed window = bins s .. s+L-1. Decision time t = obs_end = end of bin s+L-1.
  * Future window  = bins s+L .. s+L+H-1 (stored separately; never a feature).

Observed features (window-local; use only bars s .. s+L-1):
  ret        k=0: log(C_s / O_s) (open-to-close of the first bar, so no pre-window price is used)
             k>0: log(C_k / C_{k-1})
  log_range  log(H_k / L_k)                         (scale-free intrabar range; H >= L > 0)
  log_volume log1p(V_k)                              (observed IEX volume)
  rvol       sqrt(mean(ret_j^2, j = max(0, k-w+1) .. k)), w = features.rolling_vol_window
  clv        (C_k - L_k) / (H_k - L_k); 0.5 when H_k == L_k
Scaling: z-score per channel fitted on TRAIN episodes only (log_volume per ticker when
features.volume_scaling = per_ticker); the same parameters are applied to val/test.

Future target (separate table): y_h = log(C_{e+h} / C_e), h = 1..H, e = s+L-1, i.e. the
cumulative log return relative to the close at the end of the observed window.

Splits: chronological by session date (configs: splits.*). Because every episode lies inside
one session and splits are whole sessions, observed and future windows of different splits
cannot overlap. In addition, episodes in the first `embargo_sessions` sessions of val and
test are purged (split = "embargo").
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import available_tickers, cfg_path, load_config, session_table, setup_logging, write_json

log = setup_logging("episodes")

FEATURE_CHANNELS = ["ret", "log_range", "log_volume", "rvol", "clv"]
TARGET_PREFIX = "fut_cum_ret_h"
SPLITS = ["train", "val", "test"]


def target_columns(horizon: int) -> list[str]:
    return [f"{TARGET_PREFIX}{h:02d}" for h in range(1, horizon + 1)]


def episode_dir(cfg: dict, query_bars: int, horizon_bars: int):
    return cfg_path(cfg, "processed_dir") / "episodes" / f"q{query_bars:02d}_h{horizon_bars:02d}"


def load_bars(cfg: dict, tickers: list[str]) -> pd.DataFrame:
    d = cfg_path(cfg, "processed_dir") / f"bars_{cfg['bars']['interval_minutes']}min"
    frames = []
    for t in tickers:
        p = d / f"{t}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run `python -m src.preprocess_data` first")
        frames.append(pd.read_parquet(p))
    bars = pd.concat(frames, ignore_index=True)
    return bars.sort_values(["ticker", "session_date", "bin_index"], kind="stable").reset_index(drop=True)


def eligible_starts(ticker: np.ndarray, session: np.ndarray, bin_index: np.ndarray, good: np.ndarray,
                    window: int, stride: int = 1) -> np.ndarray:
    """Row indices s such that rows s..s+window-1 are good, contiguous bins of one ticker-session."""
    n = len(bin_index)
    if n < window:
        return np.zeros(0, dtype=np.int64)
    link = np.zeros(n, dtype=bool)
    link[1:] = ((ticker[1:] == ticker[:-1]) & (session[1:] == session[:-1])
                & (bin_index[1:] == bin_index[:-1] + 1) & good[1:] & good[:-1])
    breaks = np.cumsum(~link)
    s = np.arange(n - window + 1)
    ok = good[s] & (breaks[s + window - 1] - breaks[s] == 0)
    if stride > 1:
        ok &= (bin_index[s] % stride) == 0
    return s[ok].astype(np.int64)


def window_features(bars: pd.DataFrame, starts: np.ndarray, query_bars: int, rv_window: int) -> np.ndarray:
    """(N, L, 5) observed-window features; reads only rows starts .. starts+L-1."""
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    lo = bars["low"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    v = bars["volume"].to_numpy(float)
    idx = starts[:, None] + np.arange(query_bars)[None, :]
    ret = np.empty(idx.shape)
    ret[:, 0] = np.log(c[starts] / o[starts])
    if query_bars > 1:
        ret[:, 1:] = np.log(c[idx[:, 1:]] / c[idx[:, :-1]])
    hh, ll, cc = h[idx], lo[idx], c[idx]
    log_range = np.log(hh / ll)
    rng = hh - ll
    clv = np.where(rng > 0, (cc - ll) / np.where(rng > 0, rng, 1.0), 0.5)
    log_vol = np.log1p(np.maximum(v[idx], 0))
    sq = np.concatenate([np.zeros((len(starts), 1)), np.cumsum(ret ** 2, axis=1)], axis=1)
    k = np.arange(query_bars)
    lo_k = np.maximum(0, k - rv_window + 1)
    rvol = np.sqrt((sq[:, k + 1] - sq[:, lo_k]) / (k - lo_k + 1))
    feats = np.stack([ret, log_range, log_vol, rvol, clv], axis=2)
    if not np.isfinite(feats).all():
        raise ValueError("non-finite observed features; check validation (prices must be > 0)")
    return feats


def future_targets(bars: pd.DataFrame, starts: np.ndarray, query_bars: int, horizon_bars: int) -> np.ndarray:
    c = bars["close"].to_numpy(float)
    e = starts + query_bars - 1
    idx = e[:, None] + np.arange(1, horizon_bars + 1)[None, :]
    return np.log(c[idx] / c[e][:, None])


def assign_splits(session_dates: pd.Series, cfg: dict, sessions: pd.DataFrame) -> np.ndarray:
    sp = cfg["splits"]
    d = pd.to_datetime(session_dates).dt.date.to_numpy()
    out = np.full(len(d), "unassigned", dtype=object)
    for name in SPLITS:
        a, b = pd.Timestamp(sp[name]["start"]).date(), pd.Timestamp(sp[name]["end"]).date()
        out[(d >= a) & (d <= b)] = name
    n_emb = int(sp.get("embargo_sessions", 0))
    if n_emb:
        cal = sessions["session_date"].to_numpy()
        for name in ["val", "test"]:
            a = pd.Timestamp(sp[name]["start"]).date()
            first = [s for s in cal if s >= a][:n_emb]
            out[np.isin(d, first)] = "embargo"
    return out


def check_split_separation(ep: pd.DataFrame) -> dict:
    """Verify no observed/future window of an earlier split reaches into a later split."""
    res = {}
    for a, b in [("train", "val"), ("val", "test"), ("train", "test")]:
        ea, eb = ep[ep["split"] == a], ep[ep["split"] == b]
        if len(ea) and len(eb):
            gap_ok = bool(ea["future_end"].max() < eb["obs_start"].min())
            res[f"{a}_before_{b}"] = {"max_future_end": str(ea["future_end"].max()),
                                      "min_obs_start": str(eb["obs_start"].min()), "ok": gap_ok}
            if not gap_ok:
                raise AssertionError(f"split leakage: {a} future windows overlap {b} observed windows")
    return res


def fit_scaler(feats: np.ndarray, tickers: np.ndarray, train_mask: np.ndarray, cfg: dict) -> dict:
    if not train_mask.any():
        raise ValueError("no training episodes; cannot fit scaler")
    tr = feats[train_mask]
    scaler = {"fit_split": "train", "n_train_episodes": int(train_mask.sum()), "channels": FEATURE_CHANNELS,
              "global": {}, "volume_scaling": cfg["features"]["volume_scaling"], "per_ticker_log_volume": {}}
    for j, ch in enumerate(FEATURE_CHANNELS):
        x = tr[:, :, j]
        scaler["global"][ch] = {"mean": float(x.mean()), "std": float(max(x.std(), 1e-12))}
    if cfg["features"]["volume_scaling"] == "per_ticker":
        j = FEATURE_CHANNELS.index("log_volume")
        for t in np.unique(tickers):
            m = train_mask & (tickers == t)
            if m.any():
                x = feats[m, :, j]
                scaler["per_ticker_log_volume"][str(t)] = {"mean": float(x.mean()), "std": float(max(x.std(), 1e-12))}
    return scaler


def apply_scaler(feats: np.ndarray, tickers: np.ndarray, scaler: dict) -> np.ndarray:
    out = np.empty_like(feats, dtype=np.float32)
    for j, ch in enumerate(scaler["channels"]):
        p = scaler["global"][ch]
        out[:, :, j] = (feats[:, :, j] - p["mean"]) / p["std"]
    if scaler.get("volume_scaling") == "per_ticker":
        j = scaler["channels"].index("log_volume")
        for t, p in scaler["per_ticker_log_volume"].items():
            m = tickers == t
            out[m, :, j] = (feats[m, :, j] - p["mean"]) / p["std"]
        unseen = set(np.unique(tickers)) - set(scaler["per_ticker_log_volume"])
        if unseen:
            log.warning("no train data for %s; log_volume uses the global train scaler", sorted(unseen))
    return out


def load_features(ep_dir, feature_set: list[str] | str, cfg: dict | None = None, scaled: bool = True,
                  mmap: bool = True) -> np.ndarray:
    """Load the observed feature tensor restricted to a feature set (names or a config key)."""
    if isinstance(feature_set, str):
        if cfg is None:
            raise ValueError("pass cfg to resolve a named feature set")
        feature_set = cfg["features"]["feature_sets"][feature_set]
    bad = [c for c in feature_set if c not in FEATURE_CHANNELS]
    if bad:
        raise ValueError(f"{bad} are not observed-window feature channels {FEATURE_CHANNELS}")
    arr = np.load(ep_dir / ("features_scaled.npy" if scaled else "features_raw.npy"),
                  mmap_mode="r" if mmap else None)
    return arr[:, :, [FEATURE_CHANNELS.index(c) for c in feature_set]]


def theoretical_windows(cfg: dict, sessions: pd.DataFrame, tickers: list[str], window: int, stride: int) -> int:
    interval = int(cfg["bars"]["interval_minutes"])
    n_bins = np.ceil(sessions["n_minutes"] / interval).astype(int).to_numpy()
    per = np.array([len([s for s in range(max(0, n - window + 1)) if s % stride == 0]) for n in n_bins])
    return int(per.sum() * len(tickers))


def build(cfg: dict, bars: pd.DataFrame, sessions: pd.DataFrame, query_bars: int, horizon_bars: int,
          tickers: list[str], write: bool = True) -> dict:
    stride = int(cfg["episodes"]["stride_bars"])
    window = query_bars + horizon_bars
    tz = cfg["session"]["timezone"]
    tk = bars["ticker"].to_numpy()
    sess = pd.to_datetime(bars["session_date"]).to_numpy()
    bi = bars["bin_index"].to_numpy()
    observed = np.ones(len(bars), dtype=bool)
    starts_obs = eligible_starts(tk, sess, bi, observed, window, stride)
    starts = eligible_starts(tk, sess, bi, bars["quality_ok"].to_numpy(bool), window, stride)

    feats = window_features(bars, starts, query_bars, int(cfg["features"]["rolling_vol_window"]))
    targets = future_targets(bars, starts, query_bars, horizon_bars)
    last_obs = starts + query_bars - 1
    bin_start = bars["bin_start"].dt.tz_convert(tz)
    bin_end = bars["bin_end"].dt.tz_convert(tz)
    ep = pd.DataFrame({
        "ticker": tk[starts],
        "session_date": bars["session_date"].to_numpy()[starts],
        "start_bin_index": bi[starts],
        "obs_start": bin_start.iloc[starts].to_numpy(),
        "obs_end": bin_end.iloc[last_obs].to_numpy(),
        "future_start": bin_start.iloc[last_obs + 1].to_numpy(),
        "future_end": bin_end.iloc[starts + window - 1].to_numpy(),
        "query_bars": query_bars, "horizon_bars": horizon_bars,
    })
    for col in ["obs_start", "obs_end", "future_start", "future_end"]:
        ep[col] = pd.to_datetime(ep[col], utc=True).dt.tz_convert(tz)
    ep.insert(0, "episode_id", ep["ticker"] + "_" + pd.to_datetime(ep["session_date"]).dt.strftime("%Y%m%d")
              + "_" + ep["obs_start"].dt.strftime("%H%M") + f"_q{query_bars}h{horizon_bars}")
    ep["split"] = assign_splits(ep["session_date"], cfg, sessions)
    ep["row"] = np.arange(len(ep))
    if ep["episode_id"].duplicated().any():
        raise AssertionError("episode ids are not unique")
    separation = check_split_separation(ep)

    tcols = target_columns(horizon_bars)
    assert not set(tcols) & set(FEATURE_CHANNELS), "target names collide with feature channels"
    tgt = pd.DataFrame(targets, columns=tcols)
    tgt.insert(0, "episode_id", ep["episode_id"].to_numpy())
    tgt.insert(1, "split", ep["split"].to_numpy())

    train_mask = (ep["split"] == "train").to_numpy()
    scaler = fit_scaler(feats, ep["ticker"].to_numpy(), train_mask, cfg)
    scaled = apply_scaler(feats, ep["ticker"].to_numpy(), scaler)

    counts = ep.groupby(["ticker", "split"]).size().unstack(fill_value=0)
    info = {
        "query_bars": query_bars, "horizon_bars": horizon_bars, "stride_bars": stride,
        "interval_minutes": cfg["bars"]["interval_minutes"],
        "n_windows_theoretical_full_calendar": theoretical_windows(cfg, sessions, tickers, window, stride),
        "n_windows_all_bins_observed": int(len(starts_obs)),
        "n_episodes_after_quality_policy": int(len(starts)),
        "n_episodes_by_split": ep["split"].value_counts().to_dict(),
        "episodes_by_ticker_split": {t: {k: int(v) for k, v in row.items()} for t, row in counts.iterrows()},
        "split_separation_check": separation,
        "feature_channels": FEATURE_CHANNELS, "target_columns": tcols,
        "target_definition": "log(C_{e+h}/C_e), e = last observed bar, h = 1..H",
        "splits": cfg["splits"], "min_minutes_per_bin": cfg["bars"]["min_minutes_per_bin"],
    }
    if write:
        out = episode_dir(cfg, query_bars, horizon_bars)
        out.mkdir(parents=True, exist_ok=True)
        ep.to_parquet(out / "episodes.parquet", index=False)
        tgt.to_parquet(out / "targets.parquet", index=False)
        np.save(out / "features_raw.npy", feats.astype(np.float32))
        np.save(out / "features_scaled.npy", scaled)
        write_json(out / "scaler.json", scaler)
        write_json(out / "build_info.json", info)
        log.info("q=%d h=%d: %d episodes %s -> %s", query_bars, horizon_bars, len(ep),
                 info["n_episodes_by_split"], out)
    return {"episodes": ep, "features": feats, "scaled": scaled, "targets": tgt, "info": info, "scaler": scaler}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--query-bars", type=int, nargs="*",
                    help="query lengths in bars (default: episodes.ablation_query_bars)")
    ap.add_argument("--horizon-bars", type=int, help="default: episodes.horizon_bars")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    tickers = available_tickers(cfg)
    bars = load_bars(cfg, tickers)
    sessions = session_table(cfg)
    horizon = args.horizon_bars or int(cfg["episodes"]["horizon_bars"])
    qs = args.query_bars or cfg["episodes"]["ablation_query_bars"]
    primary = int(cfg["episodes"]["primary_query_bars"])
    for q in sorted(set(qs) | {primary}):
        build(cfg, bars, sessions, int(q), horizon, tickers)


if __name__ == "__main__":
    main()
