# Checks the raw 1-minute files and writes reports about what we found.
# Raw files are only read, never changed.
#
# writes to data/metadata/validation/:
#   validation_summary.csv / .json     one row per ticker with the count for every check
#   exclusions/<TICKER>.csv            every dropped row and why
#   outliers.csv                       big moves we flagged (they stay in the data)
#   missing_minutes_by_session.csv     days with missing minutes
#
#   python -m src.validate_data --config configs/config.yaml

from __future__ import annotations

import argparse

import pandas as pd

from .common import (available_tickers, cfg_path, load_config, load_raw, raw_path_for,
                     session_table, setup_logging, validate_minutes, write_json)


log = setup_logging("validate")


def main(argv=None):
    ap = argparse.ArgumentParser(description="check the raw 1-minute files")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tickers", nargs="*")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tickers = args.tickers or available_tickers(cfg)
    if not tickers:
        raise SystemExit("No raw files found. Run `python -m src.download_data` first.")

    out = cfg_path(cfg, "metadata_dir") / "validation"
    (out / "exclusions").mkdir(parents=True, exist_ok=True)
    sessions = session_table(cfg)

    summaries, outliers, missing = [], [], []

    for t in tickers:
        raw = load_raw(raw_path_for(cfg, t))
        clean, excl, summary, outl, ms = validate_minutes(raw, sessions, cfg, t)

        excl.to_csv(out / "exclusions" / f"{t}.csv", index=False)
        summaries.append(summary)
        outliers.append(outl)

        m = ms[ms["in_coverage"] & (ms["missing_minutes"] > 0)]
        missing.append(m[["ticker", "session_date", "n_minutes", "observed_minutes", "missing_minutes",
                          "early_close"]])

        log.info("%s: raw=%d valid=%d excluded=%d dup_ts=%d missing_min=%d (%.2f%%) outlier_flags=%d", t,
                 summary["n_raw_rows"], summary["n_valid_minutes"], summary["n_excluded_total"],
                 summary["n_duplicate_timestamps"], summary["n_missing_minutes"],
                 summary["missing_minutes_pct"], summary["n_outlier_flags"])

    summ = pd.DataFrame(summaries)
    summ.to_csv(out / "validation_summary.csv", index=False)
    write_json(out / "validation_summary.json", {
        "config": cfg["_config_path"], "timezone": cfg["session"]["timezone"],
        "timestamp_convention": "bar-start, naive ET in source, localised to America/New_York",
        "calendar": cfg["session"]["calendar"], "date_range": cfg["date_range"],
        "notes": [
            "Missing minutes are counted on the exchange calendar (weekends and holidays don't count, "
            "early closes expect 210 minutes), between each ticker's first and last day with data.",
            "Outliers are flagged only, never removed.",
            "Zero-volume minutes are counted separately from missing minutes.",
        ],
        "tickers": summaries})

    pd.concat(outliers, ignore_index=True).to_csv(out / "outliers.csv", index=False)
    pd.concat(missing, ignore_index=True).to_csv(out / "missing_minutes_by_session.csv", index=False)

    # a copy for the report tables
    tables = cfg_path(cfg, "reports_dir") / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summ.to_csv(tables / "validation_summary.csv", index=False)

    log.info("wrote validation reports for %d tickers to %s", len(tickers), out)


if __name__ == "__main__":
    main()
