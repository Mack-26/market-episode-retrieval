# How much usable data do we get for different ways of cutting it up?
#
# Two things:
#   1. the time horizon of each ticker: first and last trading day we have, how many days have data
#   2. for every bar size (1, 5, 15 min ...) and window length (5 to 120 min ...), how many windows
#      we can actually use vs how many the calendar would allow
#
# A window here is a query of W minutes followed by a future of W minutes, so 2 * W / bar bars in a row.
# It has to sit inside one session and every one of its bars has to be observed, same rule as the episodes.
# With 1-minute bars a single minute without an IEX trade breaks the window, so long 1-minute windows
# get rare quickly. That's what this table shows.
#
# writes to data/metadata/segmentation/:
#   time_horizons.csv            one row per ticker
#   bars_by_interval.csv         bars present vs expected, per ticker and bar size
#   windows_by_ticker.csv        usable vs possible windows, per ticker, bar size and window length
#   windows_summary.csv          the same summed over tickers
#
#   python -m src.segment_data --config configs/config.yaml

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import (aggregate_bins, available_tickers, cfg_path, expected_bins_per_session, load_config,
                     load_raw, raw_path_for, session_table, setup_logging, validate_minutes)


log = setup_logging("segment")


def run_lengths(bars: pd.DataFrame) -> np.ndarray:
    # lengths of the stretches of back-to-back good bars inside a session
    b = bars[bars["quality_ok"]].sort_values(["session_date", "bin_index"])
    if b.empty:
        return np.array([], dtype=int)

    same_session = b["session_date"].to_numpy()[1:] == b["session_date"].to_numpy()[:-1]
    next_bin = b["bin_index"].to_numpy()[1:] == b["bin_index"].to_numpy()[:-1] + 1
    breaks = np.concatenate([[True], ~(same_session & next_bin)])

    run_id = np.cumsum(breaks)
    return np.bincount(run_id)[1:]


def count_windows(lengths: np.ndarray, n_bars: int) -> int:
    # a stretch of r good bars holds r - n + 1 windows of n bars
    return int(np.maximum(lengths - n_bars + 1, 0).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description="time horizons and usable windows per segmentation")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tickers", nargs="*")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tickers = args.tickers or available_tickers(cfg)
    bar_sizes = [int(b) for b in cfg["segmentations"]["bar_minutes"]]
    windows = [int(w) for w in cfg["segmentations"]["window_minutes"]]

    out = cfg_path(cfg, "metadata_dir") / "segmentation"
    out.mkdir(parents=True, exist_ok=True)
    sessions = session_table(cfg)

    horizons, bar_rows, window_rows = [], [], []

    for t in tickers:
        raw = load_raw(raw_path_for(cfg, t))
        clean, _, summary, _, ms = validate_minutes(raw, sessions, cfg, t)

        # 1. time horizon of this ticker
        first = pd.Timestamp(summary["coverage_start_session"])
        last = pd.Timestamp(summary["coverage_end_session"])
        horizons.append({
            "ticker": t,
            "first_session": first.date(),
            "last_session": last.date(),
            "calendar_days": int((last - first).days) + 1,
            "years": round(((last - first).days + 1) / 365.25, 2),
            "sessions_in_range": summary["n_expected_sessions_in_coverage"],
            "sessions_with_data": summary["n_sessions_with_data"],
            "valid_minutes": summary["n_valid_minutes"],
            "missing_minutes_pct": round(summary["missing_minutes_pct"], 3),
        })

        cov = ms[ms["in_coverage"]]

        # 2. every bar size, then every window length that fits it
        for bar in bar_sizes:
            bars = aggregate_bins(clean, sessions, cfg, t, interval=bar)
            expected = expected_bins_per_session(cov, bar)

            n_good = int(bars["quality_ok"].sum())
            bar_rows.append({"ticker": t, "bar_minutes": bar, "bars_expected": int(expected.sum()),
                             "bars_present": n_good,
                             "bars_present_pct": round(100 * n_good / max(int(expected.sum()), 1), 3)})

            lengths = run_lengths(bars)

            for w in windows:
                # skip windows that aren't a whole number of bars
                if w % bar:
                    continue

                n_bars = 2 * (w // bar)
                kept = count_windows(lengths, n_bars)
                possible = int(np.maximum(expected - n_bars + 1, 0).sum())

                window_rows.append({"ticker": t, "bar_minutes": bar, "window_minutes": w,
                                    "bars_per_query": w // bar, "windows_kept": kept,
                                    "windows_possible": possible})

        log.info("%s: %s to %s, %d sessions with data", t, first.date(), last.date(),
                 summary["n_sessions_with_data"])

    horizons = pd.DataFrame(horizons)
    bar_rows = pd.DataFrame(bar_rows)
    window_rows = pd.DataFrame(window_rows)

    horizons.to_csv(out / "time_horizons.csv", index=False)
    bar_rows.to_csv(out / "bars_by_interval.csv", index=False)
    window_rows.to_csv(out / "windows_by_ticker.csv", index=False)

    # all tickers together
    summary = (window_rows.groupby(["bar_minutes", "window_minutes", "bars_per_query"], as_index=False)
               [["windows_kept", "windows_possible"]].sum())
    summary["coverage_pct"] = (100 * summary["windows_kept"] / summary["windows_possible"]).round(2)
    summary.to_csv(out / "windows_summary.csv", index=False)

    tables = cfg_path(cfg, "reports_dir") / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    horizons.to_csv(tables / "time_horizons.csv", index=False)
    summary.to_csv(tables / "windows_summary.csv", index=False)

    log.info("\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
