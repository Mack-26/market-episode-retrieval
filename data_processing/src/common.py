# Helpers shared by every stage: config, file io, the trading calendar,
# checking the raw 1-minute bars, and rolling them up into bigger bars.
#
# A few conventions we stick to everywhere:
#   - the source timestamps are New York wall-clock times marking the START of each minute
#   - we localise them to America/New_York (regular hours never hit the DST hour, so this is safe)
#   - bar k of a session covers minutes [open + k*interval, open + (k+1)*interval)
#   - sessions and early closes come from the XNYS calendar in exchange_calendars

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]

RAW_COLUMNS = ["datetime", "Open", "High", "Low", "Close", "Volume", "source"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]

# why a raw row got dropped; if more than one applies, the first one in this list wins
EXCLUSION_REASONS = [
    "unparseable_timestamp",
    "outside_configured_date_range",
    "non_session_day",
    "outside_regular_hours",
    "nonfinite_value",
    "nonpositive_price",
    "negative_volume",
    "ohlc_inconsistent",
    "off_minute_grid",
    "zero_volume_dropped",
    "duplicate_identical",
    "duplicate_conflicting",
]


def setup_logging(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(name)


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}. Pass --config configs/config.yaml")

    with open(path) as f:
        cfg = yaml.safe_load(f)

    cfg["_config_path"] = str(path)
    return cfg


def repo_path(p: str | Path) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else REPO_ROOT / p


def cfg_path(cfg: dict, key: str) -> Path:
    return repo_path(cfg["paths"][key])


def write_json(path: Path, obj) -> None:
    # write to a temp file first so a crash never leaves half a json behind
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)

    tmp.replace(path)


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------
# raw files
# ------------------------------------------------------------------

def raw_path_for(cfg: dict, ticker: str) -> Path:
    existing = (cfg.get("existing_files") or {}).get(ticker)
    if existing:
        return repo_path(existing["path"])

    return cfg_path(cfg, "raw_dir") / f"{ticker}_{cfg['source']['version']}_1min.parquet"


def load_raw(path: Path) -> pd.DataFrame:
    # AAPL came as a csv from the website, everything else is parquet from the api
    if not path.exists():
        raise FileNotFoundError(f"Raw file missing: {path}. Run `python -m src.download_data` first.")

    if path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)

    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks expected columns {missing}; found {list(df.columns)}")

    return df[RAW_COLUMNS].copy()


def available_tickers(cfg: dict) -> list[str]:
    # tickers that failed to download just get skipped
    return [t for t in cfg["tickers"] if raw_path_for(cfg, t).exists()]


# ------------------------------------------------------------------
# calendar
# ------------------------------------------------------------------

def session_table(cfg: dict, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    # one row per trading day: date, open and close (New York time), minutes in the session
    import exchange_calendars as xc

    tz = cfg["session"]["timezone"]
    start = start or cfg["date_range"]["start"]
    end = end or cfg["date_range"]["end"]

    cal = xc.get_calendar(cfg["session"]["calendar"], start=pd.Timestamp(start) - pd.Timedelta(days=10),
                          end=pd.Timestamp(end) + pd.Timedelta(days=10))
    sessions = cal.sessions_in_range(start, end)
    sched = cal.schedule.loc[sessions]

    out = pd.DataFrame({
        "session_date": pd.to_datetime(sessions).date,
        "open": sched["open"].dt.tz_convert(tz).to_numpy(),
        "close": sched["close"].dt.tz_convert(tz).to_numpy(),
    })
    out["open"] = pd.to_datetime(out["open"]).dt.tz_convert(tz)
    out["close"] = pd.to_datetime(out["close"]).dt.tz_convert(tz)

    out["n_minutes"] = ((out["close"] - out["open"]) / pd.Timedelta(minutes=1)).astype(int)
    out["early_close"] = out["n_minutes"] < 390

    return out.reset_index(drop=True)


# ------------------------------------------------------------------
# checking the 1-minute bars
# ------------------------------------------------------------------

def _robust_z(x: np.ndarray) -> np.ndarray:
    if not np.isfinite(x).any():
        return np.zeros_like(x)

    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    if not np.isfinite(mad) or mad <= 0:
        return np.zeros_like(x)

    return (x - med) / mad


def validate_minutes(raw: pd.DataFrame, sessions: pd.DataFrame, cfg: dict, ticker: str):
    # Returns (clean, exclusions, summary, outliers, missing_by_session).
    # clean    = rows we keep, sorted, with a tz-aware `ts` and a `session_date`
    # outliers = big moves we flag but keep
    tz = cfg["session"]["timezone"]
    vcfg = cfg["validation"]

    df = raw.copy()
    df["raw_row"] = np.arange(len(df))
    n_raw = len(df)

    ts_naive = pd.to_datetime(df["datetime"], errors="coerce")
    reason = pd.Series(pd.NA, index=df.index, dtype="object")

    def mark(mask, why):
        # only the first reason sticks
        m = mask & reason.isna()
        reason[m] = why

    # timestamps
    mark(ts_naive.isna(), "unparseable_timestamp")
    ts = ts_naive.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    mark(ts.isna(), "unparseable_timestamp")

    df["ts"] = ts
    df["session_date"] = ts.dt.date

    # date range, trading days and regular hours
    start = pd.Timestamp(cfg["date_range"]["start"]).date()
    end = pd.Timestamp(cfg["date_range"]["end"]).date()
    in_range = df["session_date"].map(lambda d: d is not None and d == d and start <= d <= end)
    mark(~in_range.astype(bool), "outside_configured_date_range")

    sess = sessions.set_index("session_date")
    is_session = df["session_date"].isin(sess.index)
    mark(~is_session, "non_session_day")

    s_open = df["session_date"].map(sess["open"])
    s_close = df["session_date"].map(sess["close"])
    in_rth = (df["ts"] >= s_open) & (df["ts"] < s_close)
    mark(~in_rth.fillna(False).astype(bool), "outside_regular_hours")

    # the values themselves
    vals = df[PRICE_COLUMNS + ["Volume"]].apply(pd.to_numeric, errors="coerce")
    mark(~np.isfinite(vals.to_numpy(dtype=float)).all(axis=1), "nonfinite_value")
    mark((vals[PRICE_COLUMNS] <= 0).any(axis=1), "nonpositive_price")
    mark(vals["Volume"] < 0, "negative_volume")

    eps = 1e-9
    hi_bad = vals["High"] + eps < vals[["Open", "Close", "Low"]].max(axis=1)
    lo_bad = vals["Low"] - eps > vals[["Open", "Close", "High"]].min(axis=1)
    mark(hi_bad | lo_bad, "ohlc_inconsistent")

    mark((df["ts"].dt.second != 0) | (df["ts"].dt.microsecond != 0), "off_minute_grid")

    zero_vol = vals["Volume"] == 0
    if vcfg.get("zero_volume_policy", "keep") == "drop":
        mark(zero_vol, "zero_volume_dropped")

    # duplicate timestamps: count them on everything, but only resolve them among rows that are otherwise fine
    dup_all = df["ts"].notna() & df["ts"].duplicated(keep=False)
    n_dup_rows = int(dup_all.sum())
    n_dup_ts = int(df.loc[dup_all, "ts"].nunique())

    ok = reason.isna()
    sub = df[ok]
    dup_ok = sub["ts"].duplicated(keep=False)

    if dup_ok.any():
        key = sub.loc[dup_ok, PRICE_COLUMNS + ["Volume", "ts"]]
        n_variants = key.groupby("ts")[PRICE_COLUMNS + ["Volume"]].nunique().max(axis=1)
        conflicting_ts = set(n_variants[n_variants > 1].index)

        # if the copies disagree we drop all of them, if they agree we keep the first
        conflict = sub["ts"].isin(conflicting_ts)
        reason[sub.index[conflict]] = "duplicate_conflicting"
        later_identical = sub["ts"].duplicated(keep="first") & ~conflict
        reason[sub.index[later_identical]] = "duplicate_identical"

    excl = df.loc[reason.notna(), ["raw_row", "datetime"]].copy()
    excl["ticker"] = ticker
    excl["reason"] = reason[reason.notna()]

    clean = df.loc[reason.isna()].copy()
    clean[PRICE_COLUMNS + ["Volume"]] = vals.loc[clean.index]
    clean = clean.sort_values("ts", kind="stable").reset_index(drop=True)

    # missing minutes, counted only between the ticker's first and last day with data
    # (so days before a listing don't show up as missing)
    obs_per_session = clean.groupby("session_date").size()
    if len(clean):
        cov_start, cov_end = clean["session_date"].min(), clean["session_date"].max()
    else:
        cov_start = cov_end = None

    ms = sessions.copy()
    ms["in_coverage"] = (ms["session_date"] >= cov_start) & (ms["session_date"] <= cov_end) if cov_start else False
    ms["observed_minutes"] = ms["session_date"].map(obs_per_session).fillna(0).astype(int)
    ms["missing_minutes"] = ms["n_minutes"] - ms["observed_minutes"]
    ms["ticker"] = ticker
    cov = ms[ms["in_coverage"]]

    # outliers: big minute-to-minute returns and volume spikes, flagged only
    lr = np.log(clean["Close"]).diff()
    same = (clean["session_date"] == clean["session_date"].shift()) & (
        clean["ts"] - clean["ts"].shift() == pd.Timedelta(minutes=1))
    lr = lr.where(same)

    rz = _robust_z(lr.to_numpy(dtype=float))
    vz = _robust_z(np.log1p(clean["Volume"].to_numpy(dtype=float)))

    flag_ret = (lr.abs() > vcfg["outlier_abs_log_return"]) | (np.abs(rz) > vcfg["outlier_robust_z"])
    flag_vol = np.abs(vz) > vcfg["outlier_volume_robust_z"]
    out_mask = flag_ret.fillna(False).to_numpy() | flag_vol

    outliers = clean.loc[out_mask, ["ts", "Open", "High", "Low", "Close", "Volume"]].copy()
    outliers["ticker"] = ticker
    outliers["log_return_1m"] = lr[out_mask].to_numpy()
    outliers["return_robust_z"] = rz[out_mask]
    outliers["volume_robust_z"] = vz[out_mask]

    reason_counts = excl["reason"].value_counts().to_dict()
    summary = {
        "ticker": ticker,
        "n_raw_rows": n_raw,
        "first_raw_ts": str(ts_naive.min()),
        "last_raw_ts": str(ts_naive.max()),
        "timestamp_monotonic_in_file": bool(ts_naive.is_monotonic_increasing),
        "n_duplicate_timestamps": n_dup_ts,
        "n_rows_with_duplicate_timestamp": n_dup_rows,
        "n_nan_any_ohlcv": int(raw[PRICE_COLUMNS + ["Volume"]].isna().any(axis=1).sum()),
        "n_zero_volume_minutes": int(zero_vol.sum()),
        **{f"excluded_{r}": int(reason_counts.get(r, 0)) for r in EXCLUSION_REASONS},
        "n_excluded_total": int(len(excl)),
        "n_valid_minutes": int(len(clean)),
        "first_valid_ts": str(clean["ts"].min()) if len(clean) else None,
        "last_valid_ts": str(clean["ts"].max()) if len(clean) else None,
        "coverage_start_session": str(cov_start),
        "coverage_end_session": str(cov_end),
        "n_expected_sessions_in_coverage": int(len(cov)),
        "n_sessions_with_data": int((cov["observed_minutes"] > 0).sum()),
        "n_sessions_absent": int((cov["observed_minutes"] == 0).sum()),
        "n_expected_minutes": int(cov["n_minutes"].sum()),
        "n_missing_minutes": int(cov["missing_minutes"].sum()),
        "missing_minutes_pct": float(100 * cov["missing_minutes"].sum() / max(cov["n_minutes"].sum(), 1)),
        "n_outlier_flags": int(out_mask.sum()),
        "n_outlier_return_flags": int(flag_ret.fillna(False).sum()),
        "n_outlier_volume_flags": int(flag_vol.sum()),
    }

    return clean, excl, summary, outliers, ms


# ------------------------------------------------------------------
# rolling minutes up into bars
# ------------------------------------------------------------------

def aggregate_bins(clean: pd.DataFrame, sessions: pd.DataFrame, cfg: dict, ticker: str,
                   interval: int | None = None) -> pd.DataFrame:
    # Builds N-minute bars that line up with the session open.
    # A bar only exists if at least one of its minutes was observed, we never make bars up.
    # `quality_ok` says whether the bar has at least bars.min_minutes_per_bin minutes.
    interval = int(interval or cfg["bars"]["interval_minutes"])
    min_minutes = int(cfg["bars"]["min_minutes_per_bin"])

    cols = ["ticker", "session_date", "bin_index", "bin_start", "bin_end", "open", "high", "low",
            "close", "volume", "n_minutes", "source", "quality_ok"]
    if clean.empty:
        return pd.DataFrame(columns=cols)

    sess = sessions.set_index("session_date")
    df = clean.sort_values("ts", kind="stable")

    s_open = df["session_date"].map(sess["open"])
    s_close = df["session_date"].map(sess["close"])
    minute_of_session = ((df["ts"] - s_open) / pd.Timedelta(minutes=1)).astype(int)
    df = df.assign(bin_index=minute_of_session // interval, _close=s_close, _open=s_open)

    g = df.groupby(["session_date", "bin_index"], sort=True)
    bars = g.agg(
        open=("Open", "first"),
        high=("High", "max"),
        low=("Low", "min"),
        close=("Close", "last"),
        volume=("Volume", "sum"),
        n_minutes=("Open", "size"),
        source=("source", lambda s: "|".join(sorted(set(map(str, s))))),
        _open=("_open", "first"),
        _close=("_close", "first"),
    ).reset_index()

    # the last bar of an early-close day ends at the close, not after it
    bars["bin_start"] = bars["_open"] + pd.to_timedelta(bars["bin_index"] * interval, unit="min")
    bars["bin_end"] = (bars["bin_start"] + pd.Timedelta(minutes=interval)).where(
        bars["bin_start"] + pd.Timedelta(minutes=interval) <= bars["_close"], bars["_close"])

    bars["ticker"] = ticker
    bars["volume"] = bars["volume"].astype("int64")
    bars["quality_ok"] = bars["n_minutes"] >= min_minutes

    return bars[cols].reset_index(drop=True)


def expected_bins_per_session(sessions: pd.DataFrame, interval: int) -> pd.Series:
    return np.ceil(sessions["n_minutes"] / interval).astype(int)
