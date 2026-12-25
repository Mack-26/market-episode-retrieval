"""Stage 7: regenerate the report figures (PNG) from processed data.

  fig1_coverage_timeline.png      share of expected 5-min bars present, ticker x month
  fig2_missing_rates.png          missing 5-min bar rate per ticker
  fig3_aapl_example_sessions.png  AAPL 5-min closes over several consecutive sessions
  fig4_one_bar_returns.png        distribution of one-bar 5-min log returns
  fig5_future_returns.png         distribution of future 60-min cumulative log returns
  fig6_episode_counts.png         primary episodes by ticker and split
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analyze_data import bar_level_series  # noqa: E402
from .build_episodes import episode_dir, load_bars, target_columns  # noqa: E402
from .common import (available_tickers, cfg_path, expected_bins_per_session, load_config,  # noqa: E402
                     session_table, setup_logging)

log = setup_logging("plots")
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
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
    step = 6
    ax.set_xticks(range(0, len(months), step), list(months[::step]))
    ax.grid(False)
    ax.set_xlabel("Month")
    ax.set_title("Coverage: % of expected regular-hours 5-min bars present (colour floor at 95%)")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% bars present")
    save(fig, out / "fig1_coverage_timeline.png")


def fig_missing(bsum, out):
    d = bsum.sort_values("missing_bins_pct")
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.barh(d["ticker"], d["missing_bins_pct"], color=SERIES, height=0.7)
    for y, v in enumerate(d["missing_bins_pct"]):
        ax.text(v, y, f" {v:.2f}%", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("Missing 5-min bars (% of expected, regular hours)")
    ax.set_title("Missing-bar rate by ticker")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d["missing_bins_pct"].max() * 1.2)
    save(fig, out / "fig2_missing_rates.png")


def fig_aapl(bars, out, n_sessions=5):
    a = bars[(bars["ticker"] == "AAPL") & bars["quality_ok"]]
    if a.empty:
        log.warning("AAPL not available; skipping fig3")
        return
    per = a.groupby("session_date").size()
    complete = set(per[per == 78].index)
    # latest run of n consecutive calendar sessions that are all complete (no skipped days)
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
    ax.set_title(f"AAPL 5-minute closes, latest {n_sessions} consecutive complete sessions (overnight gaps not bridged)")
    save(fig, out / "fig3_aapl_example_sessions.png")


def fig_hist(values, title, xlabel, path, clip_q=0.001):
    v = values[np.isfinite(values)]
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


def fig_episodes(ep, tickers, out):
    c = ep[ep["split"].isin(SPLIT_COLORS)].groupby(["ticker", "split"]).size().unstack(fill_value=0)
    c = c.reindex(index=tickers, columns=list(SPLIT_COLORS), fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(tickers))
    bottom = np.zeros(len(tickers))
    for s, col in SPLIT_COLORS.items():
        ax.bar(x, c[s] / 1000, bottom=bottom, color=col, width=0.75, label=s, edgecolor="white", linewidth=1)
        bottom += c[s].to_numpy() / 1000
    ax.set_xticks(x, tickers, rotation=45, ha="right")
    ax.set_ylabel("Episodes (thousands)")
    ax.set_title("Primary episodes (60-min query, 60-min future) by ticker and chronological split")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="x", visible=False)
    save(fig, out / "fig6_episode_counts.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    fig_missing(bsum, out)
    fig_aapl(bars, out)
    bl = bar_level_series(bars, int(cfg["features"]["rolling_vol_window"]))
    fig_hist(bl["ret_5m"].to_numpy(), f"One-bar 5-minute log returns, {len(tickers)} tickers pooled",
             "log(C_t / C_{t-1})", out / "fig4_one_bar_returns.png")
    h = int(cfg["episodes"]["horizon_bars"])
    edir = episode_dir(cfg, int(cfg["episodes"]["primary_query_bars"]), h)
    ep = pd.read_parquet(edir / "episodes.parquet")
    tgt = pd.read_parquet(edir / "targets.parquet")
    keep = tgt["split"] != "embargo"
    fig_hist(tgt.loc[keep, target_columns(h)[-1]].to_numpy(),
             "Future 60-minute cumulative log returns (overlapping episodes, pooled)",
             "log(C_{t+12} / C_t)", out / "fig5_future_returns.png")
    fig_episodes(ep, tickers, out)


if __name__ == "__main__":
    main()
