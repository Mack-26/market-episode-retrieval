"""Stage 3: aggregate validated 1-minute bars to session-aligned 5-minute bars.

Rows failing validation are excluded (see validate_data); every exclusion is reported there.
Bins with no observed minute are absent (never synthesised, never forward-filled).
Bins with fewer than bars.min_minutes_per_bin observed minutes are kept in the file with
quality_ok = False and are not used to build episodes.

Outputs:
  data/processed/bars_5min/<TICKER>.parquet
  data/metadata/preprocess/bars_summary.csv           per-ticker bin accounting
  data/metadata/preprocess/missing_bins_by_session.csv
  data/metadata/preprocess/min_minutes_sensitivity.csv  bins meeting k = 1..interval minutes
  data/metadata/preprocess/preprocess_manifest.json
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import (aggregate_bins, available_tickers, cfg_path, expected_bins_per_session, load_config,
                     load_raw, raw_path_for, session_table, setup_logging, validate_minutes, write_json)

log = setup_logging("preprocess")


def bin_accounting(bars: pd.DataFrame, sessions: pd.DataFrame, cov_start, cov_end, interval: int, ticker: str):
    ms = sessions[(sessions["session_date"] >= cov_start) & (sessions["session_date"] <= cov_end)].copy()
    ms["expected_bins"] = expected_bins_per_session(ms, interval)
    good = bars[bars["quality_ok"]].groupby("session_date").size()
    obs = bars.groupby("session_date").size()
    ms["observed_bins"] = ms["session_date"].map(obs).fillna(0).astype(int)
    ms["quality_bins"] = ms["session_date"].map(good).fillna(0).astype(int)
    ms["missing_bins"] = ms["expected_bins"] - ms["quality_bins"]
    ms["ticker"] = ticker
    n_exp = int(ms["expected_bins"].sum())
    summary = {
        "ticker": ticker,
        "n_sessions_in_coverage": int(len(ms)),
        "n_expected_bins": n_exp,
        "n_observed_bins": int(len(bars)),
        "n_valid_bins": int(bars["quality_ok"].sum()),
        "n_low_quality_bins": int((~bars["quality_ok"]).sum()),
        "n_partial_bins": int((bars["n_minutes"] < interval).sum()),
        "n_missing_bins": int(ms["missing_bins"].sum()),
        "missing_bins_pct": float(100 * ms["missing_bins"].sum() / max(n_exp, 1)),
        "n_complete_sessions": int((ms["missing_bins"] == 0).sum()),
        "n_sessions_with_valid_bins": int((ms["quality_bins"] > 0).sum()),
        "mean_minutes_per_observed_bin": float(bars["n_minutes"].mean()) if len(bars) else np.nan,
    }
    sens = {"ticker": ticker, **{f"bins_with_ge_{k}_minutes": int((bars["n_minutes"] >= k).sum())
                                 for k in range(1, interval + 1)}}
    return summary, ms, sens


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tickers", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    tickers = args.tickers or available_tickers(cfg)
    interval = int(cfg["bars"]["interval_minutes"])
    bars_dir = cfg_path(cfg, "processed_dir") / f"bars_{interval}min"
    bars_dir.mkdir(parents=True, exist_ok=True)
    meta = cfg_path(cfg, "metadata_dir") / "preprocess"
    meta.mkdir(parents=True, exist_ok=True)
    sessions = session_table(cfg)
    summaries, missing, sens = [], [], []
    for t in tickers:
        raw = load_raw(raw_path_for(cfg, t))
        clean, excl, vsum, _, _ = validate_minutes(raw, sessions, cfg, t)
        bars = aggregate_bins(clean, sessions, cfg, t)
        bars.to_parquet(bars_dir / f"{t}.parquet", index=False)
        cov_start = pd.Timestamp(vsum["coverage_start_session"]).date()
        cov_end = pd.Timestamp(vsum["coverage_end_session"]).date()
        s, ms, k = bin_accounting(bars, sessions, cov_start, cov_end, interval, t)
        s.update({"n_raw_rows": vsum["n_raw_rows"], "n_valid_minutes": vsum["n_valid_minutes"],
                  "n_excluded_rows": vsum["n_excluded_total"],
                  "n_excluded_outside_date_range": vsum["excluded_outside_configured_date_range"],
                  "n_excluded_invalid": vsum["n_excluded_total"] - vsum["excluded_outside_configured_date_range"],
                  "first_valid_ts": vsum["first_valid_ts"], "last_valid_ts": vsum["last_valid_ts"],
                  "n_duplicate_timestamps": vsum["n_duplicate_timestamps"]})
        summaries.append(s)
        missing.append(ms[ms["missing_bins"] > 0][["ticker", "session_date", "expected_bins", "observed_bins",
                                                    "quality_bins", "missing_bins", "early_close"]])
        sens.append(k)
        log.info("%s: %d valid %d-min bins, %d missing (%.2f%%), %d complete sessions", t, s["n_valid_bins"],
                 interval, s["n_missing_bins"], s["missing_bins_pct"], s["n_complete_sessions"])
    pd.DataFrame(summaries).to_csv(meta / "bars_summary.csv", index=False)
    pd.concat(missing, ignore_index=True).to_csv(meta / "missing_bins_by_session.csv", index=False)
    pd.DataFrame(sens).to_csv(meta / "min_minutes_sensitivity.csv", index=False)
    write_json(meta / "preprocess_manifest.json", {
        "tickers": tickers, "interval_minutes": interval,
        "min_minutes_per_bin": cfg["bars"]["min_minutes_per_bin"],
        "bin_convention": "bin k covers [open+5k, open+5k+5) ET; labelled by start; OHLC = first open, "
                          "max high, min low, last close of observed minutes; volume = sum of observed IEX volume",
        "incomplete_bin_policy": "bins with 0 observed minutes are absent (missing); bins with < "
                                 "min_minutes_per_bin observed minutes are kept with quality_ok=False",
        "timezone": cfg["session"]["timezone"], "calendar": cfg["session"]["calendar"],
        "date_range": cfg["date_range"]})
    log.info("wrote %d-minute bars for %d tickers to %s", interval, len(tickers), bars_dir)


if __name__ == "__main__":
    main()
