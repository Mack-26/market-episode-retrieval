# Draws the data figures for the report (PNG, in reports/figures/).
#
#   fig1_coverage_timeline.png      share of expected bars present, ticker x month
#   fig2_missing_rates.png          missing bar rate per ticker
#   fig3_aapl_example_sessions.png  AAPL closes over a few days in a row
#   fig4_one_bar_returns.png        distribution of one-bar log returns
#   fig5_time_horizons.png          first to last trading day we have, per ticker
#   fig6_segmentations.png          usable windows for each bar size and window length
#
# fig5 and fig6 need segment_data.py to have run first.
#
#   python -m src.plot_data --config configs/config.yaml

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import (available_tickers, cfg_path, expected_bins_per_session, load_config,
                     session_table, setup_logging)


log = setup_logging("plots")

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = "#2a78d6"


def style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", path.name)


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


def one_bar_returns(bars: pd.DataFrame) -> np.ndarray:
    # log return from one good bar to the next, only when they're neighbours in the same session
    b = bars[bars["quality_ok"]].sort_values(["ticker", "session_date", "bin_index"]).reset_index(drop=True)

    neighbours = ((b["ticker"] == b["ticker"].shift()) & (b["session_date"] == b["session_date"].shift())
                  & (b["bin_index"] == b["bin_index"].shift() + 1))

    r = np.log(b["close"] / b["close"].shift()).where(neighbours)
    return r.to_numpy()


def fig_coverage(bars, sessions, tickers, interval, out):
    s = sessions.copy()
    s["expected"] = expected_bins_per_session(s, interval)
    s["month"] = pd.to_datetime(s["session_date"]).dt.to_period("M")
    exp_m = s.groupby("month")["expected"].sum()

    b = bars[bars["quality_ok"]].copy()
    b["month"] = pd.to_datetime(b["session_date"]).dt.to_period("M")
    got = b.groupby(["ticker", "month"]).size().unstack(fill_value=0).reindex(index=tickers, columns=exp_m.index,
                                                                            fill_value=0)
    share = 100 * got / exp_m.values[None, :]

    fig, ax = plt.subplots(figsize=(11, 5.6))
    im = ax.imshow(share.values, aspect="auto", cmap="Blues", vmin=95, vmax=100, interpolation="nearest")

    ax.set_yticks(range(len(tickers)), tickers)
    months = share.columns.astype(str)
    ax.set_xticks(range(0, len(months), 6), list(months[::6]))
    ax.grid(False)

    ax.set_xlabel("Month")
    ax.set_title(f"Coverage: % of expected regular-hours {interval}-min bars present (colour floor at 95%)")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% bars present")

    save(fig, out / "fig1_coverage_timeline.png")


def fig_missing(bsum, interval, out):
    d = bsum.sort_values("missing_bins_pct")

    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.barh(d["ticker"], d["missing_bins_pct"], color=SERIES, height=0.7)
    for y, v in enumerate(d["missing_bins_pct"]):
        ax.text(v, y, f" {v:.2f}%", va="center", fontsize=8, color=INK2)

    ax.set_xlabel(f"Missing {interval}-min bars (% of expected, regular hours)")
    ax.set_title("Missing-bar rate by ticker")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(d["missing_bins_pct"].max() * 1.2, 0.1))

    save(fig, out / "fig2_missing_rates.png")


def fig_aapl(bars, interval, out, n_sessions=5):
    a = bars[(bars["ticker"] == "AAPL") & bars["quality_ok"]]
    if a.empty:
        log.warning("AAPL not available; skipping fig3")
        return

    # most recent run of n trading days in a row where every bar is there
    full_day = 390 // interval
    per = a.groupby("session_date").size()
    complete = set(per[per == full_day].index)

    cal = sorted(a["session_date"].unique())
    chosen = []
    for i in range(len(cal) - n_sessions, -1, -1):
        run = cal[i:i + n_sessions]
        if all(d in complete for d in run):
            chosen = list(run)
            break

    if not chosen:
        log.warning("no run of %d consecutive complete AAPL sessions; skipping fig3", n_sessions)
        return

    d = a[a["session_date"].isin(chosen)].sort_values("bin_start")

    fig, ax = plt.subplots(figsize=(11, 4))
    x0 = 0
    ticks, labels = [], []

    # each day gets its own segment so the overnight gap isn't drawn as a line
    for sd in chosen:
        s = d[d["session_date"] == sd]
        x = np.arange(len(s)) + x0
        ax.plot(x, s["close"], color=SERIES, linewidth=1.6)

        ticks.append(x0 + len(s) / 2)
        labels.append(pd.Timestamp(sd).strftime("%a %Y-%m-%d"))

        x0 += len(s) + 6
        ax.axvline(x0 - 3, color=GRID, linewidth=1)

    ax.set_xticks(ticks, labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Close (USD, split-adjusted)")
    ax.set_title(f"AAPL {interval}-minute closes, latest {n_sessions} consecutive complete sessions")

    save(fig, out / "fig3_aapl_example_sessions.png")


def fig_hist(values, title, xlabel, path, clip_q=0.001):
    v = values[np.isfinite(values)]

    # cut the far tails so the histogram is readable, and say how many we left out
    lo, hi = np.quantile(v, [clip_q, 1 - clip_q])
    n_out = int(((v < lo) | (v > hi)).sum())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(v, bins=200, range=(lo, hi), color=SERIES, edgecolor="white", linewidth=0.2)
    ax.set_yscale("log")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count (log scale)")
    ax.set_title(title)
    ax.text(0.99, 0.95, f"n = {len(v):,}\nmean = {v.mean():.2e}\nstd = {v.std():.2e}\n"
                        f"axis spans the {clip_q:.1%}-{1 - clip_q:.1%} quantiles;\n{n_out:,} values outside not drawn",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)

    save(fig, path)


def fig_time_horizons(horizons, out):
    h = horizons.sort_values("first_session", ascending=False).reset_index(drop=True)
    first = pd.to_datetime(h["first_session"])
    last = pd.to_datetime(h["last_session"])

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.hlines(range(len(h)), first, last, color=SERIES, linewidth=6)

    for y, r in h.iterrows():
        ax.text(last[y] + pd.Timedelta(days=15), y, f"{r['sessions_with_data']} days, {r['years']:.1f} yr",
                va="center", fontsize=8, color=INK2)

    ax.set_yticks(range(len(h)), h["ticker"])
    ax.set_xlim(first.min() - pd.Timedelta(days=30), last.max() + pd.Timedelta(days=260))
    ax.grid(axis="y", visible=False)
    ax.set_title("Time horizon of the data: first to last trading day per ticker")

    save(fig, out / "fig5_time_horizons.png")


def fig_segmentations(summary, out):
    bars = sorted(summary["bar_minutes"].unique())
    windows = sorted(summary["window_minutes"].unique())

    cov = summary.pivot(index="bar_minutes", columns="window_minutes", values="coverage_pct").reindex(
        index=bars, columns=windows)
    kept = summary.pivot(index="bar_minutes", columns="window_minutes", values="windows_kept").reindex(
        index=bars, columns=windows)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.imshow(cov.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)

    # write the share and the number of windows in every cell, gray out the ones that don't exist
    for i in range(len(bars)):
        for j in range(len(windows)):
            v = cov.values[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=9, color=INK2)
                continue

            n = kept.values[i, j]
            count = f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.0f} K" if n >= 1e3 else f"{n:.0f}"

            colour = "white" if v > 60 else INK
            ax.text(j, i, f"{v:.0f}%\n{count} windows", ha="center", va="center", fontsize=9, color=colour)

    ax.set_xticks(range(len(windows)), [f"{w} min" for w in windows])
    ax.set_yticks(range(len(bars)), [f"{b}-min bars" for b in bars])
    ax.set_xlabel("Window length (query; the future is the same length)")
    ax.grid(False)
    ax.set_title("Usable windows by segmentation: share of possible windows with every bar observed")

    save(fig, out / "fig6_segmentations.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description="draw the data figures")
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    style()

    out = cfg_path(cfg, "reports_dir") / "figures"
    out.mkdir(parents=True, exist_ok=True)

    tickers = available_tickers(cfg)
    interval = int(cfg["bars"]["interval_minutes"])
    bars = load_bars(cfg, tickers)
    sessions = session_table(cfg)
    bsum = pd.read_csv(cfg_path(cfg, "metadata_dir") / "preprocess" / "bars_summary.csv")

    fig_coverage(bars, sessions, tickers, interval, out)
    fig_missing(bsum, interval, out)
    fig_aapl(bars, interval, out)
    fig_hist(one_bar_returns(bars), f"One-bar {interval}-minute log returns, {len(tickers)} tickers pooled",
             "log(C_t / C_{t-1})", out / "fig4_one_bar_returns.png")

    seg = cfg_path(cfg, "metadata_dir") / "segmentation"
    if (seg / "windows_summary.csv").exists():
        fig_time_horizons(pd.read_csv(seg / "time_horizons.csv"), out)
        fig_segmentations(pd.read_csv(seg / "windows_summary.csv"), out)
    else:
        log.warning("no segmentation tables yet; run `python -m src.segment_data` for fig5 and fig6")


if __name__ == "__main__":
    main()
