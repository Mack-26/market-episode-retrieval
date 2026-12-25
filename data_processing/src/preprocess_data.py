# Turns the checked 1-minute bars into bigger bars (bars.interval_minutes, 5 by default)
# that line up with the session open.
#
# Rows that fail validation are dropped (validate_data.py reports every one of them).
# A bar with no observed minute simply doesn't exist, we never fill it in. Bars with fewer than
# bars.min_minutes_per_bin minutes are kept but get quality_ok = False.
#
# writes:
#   data/processed/bars_<N>min/<TICKER>.parquet
#   data/metadata/preprocess/bars_summary.csv            how many bars each ticker has / is missing
#   data/metadata/preprocess/missing_bins_by_session.csv
#   data/metadata/preprocess/min_minutes_sensitivity.csv how many bars have at least k minutes
#   data/metadata/preprocess/preprocess_manifest.json
#
#   python -m src.preprocess_data --config configs/config.yaml

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import (aggregate_bins, available_tickers, cfg_path, expected_bins_per_session, load_config,
                     load_raw, raw_path_for, session_table, setup_logging, validate_minutes, write_json)


log = setup_logging("preprocess")


def bin_accounting(bars: pd.DataFrame, sessions: pd.DataFrame, cov_start, cov_end, interval: int, ticker: str):
    # compare the bars we have against the bars the calendar says we should have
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

    # how many bars would survive if we asked for at least k observed minutes
    sens = {"ticker": ticker, **{f"bins_with_ge_{k}_minutes": int((bars["n_minutes"] >= k).sum())
                                 for k in range(1, interval + 1)}}

    return summary, ms, sens


def main(argv=None):
    ap = argparse.ArgumentParser(description="build N-minute bars from the 1-minute data")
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
        "bin_convention": f"bin k covers [open + {interval}k, open + {interval}(k+1)) ET, labelled by its start; "
                          "OHLC = first open, max high, min low, last close of the observed minutes; "
                          "volume = sum of observed IEX volume",
        "incomplete_bin_policy": "bins with 0 observed minutes don't exist (missing); bins with fewer than "
                                 "min_minutes_per_bin observed minutes are kept with quality_ok=False",
        "timezone": cfg["session"]["timezone"], "calendar": cfg["session"]["calendar"],
        "date_range": cfg["date_range"]})

    log.info("wrote %d-minute bars for %d tickers to %s", interval, len(tickers), bars_dir)


if __name__ == "__main__":
    main()
