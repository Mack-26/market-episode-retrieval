"""Stage 6: compute dataset statistics and write the data-analysis report.

Every number is computed from the files produced by stages 1-5; anything that cannot be
computed is written as "pending". Outputs:
  reports/dataset_statistics.json
  reports/tables/dataset_summary.csv|.md      (A) per-ticker summary + overall row
  reports/tables/episode_counts.csv|.md       episodes by ticker x split (primary 60-min)
  reports/tables/ablation_counts.csv          30/60/120-min query windows, 60-min horizon
  reports/tables/descriptive_stats.csv|.md    (C) per-ticker and pooled descriptive statistics
  reports/tables/proposal_table.csv|.md       (E) compact proposal-ready table
  reports/data_analysis.md                    narrative report with the numbers above
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from .build_episodes import episode_dir, load_bars, target_columns
from .common import available_tickers, cfg_path, load_config, read_json, setup_logging, write_json

log = setup_logging("analyze")
PENDING = "pending"
QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]


def describe(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"count": 0}
    q = np.quantile(x, QUANTILES)
    return {"count": int(len(x)), "mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(x.min()), **{f"q{int(p * 100):02d}": float(v) for p, v in zip(QUANTILES, q)},
            "max": float(x.max())}


def bar_level_series(bars: pd.DataFrame, rv_window: int) -> pd.DataFrame:
    """One-bar returns etc. on quality_ok bars; returns only between contiguous bins of one session."""
    b = bars[bars["quality_ok"]].sort_values(["ticker", "session_date", "bin_index"]).reset_index(drop=True)
    contiguous = ((b["ticker"] == b["ticker"].shift()) & (b["session_date"] == b["session_date"].shift())
                  & (b["bin_index"] == b["bin_index"].shift() + 1))
    r = np.log(b["close"] / b["close"].shift()).where(contiguous)
    seg = (~contiguous).cumsum()
    rvol = np.sqrt((r ** 2).groupby(seg).rolling(rv_window, min_periods=rv_window).mean()
                   .reset_index(level=0, drop=True))
    return pd.DataFrame({
        "ticker": b["ticker"], "ret_5m": r, "abs_ret_5m": r.abs(),
        "log_range": np.log(b["high"] / b["low"]),
        "range_over_prev_close": ((b["high"] - b["low"]) / b["close"].shift()).where(contiguous),
        "volume": b["volume"].astype(float), "log_volume": np.log1p(b["volume"].astype(float)),
        "rolling_vol": rvol,
    })


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.4g}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v) if np.isfinite(v) else ""
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    meta = cfg_path(cfg, "metadata_dir")
    reports = cfg_path(cfg, "reports_dir")
    tables = reports / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    tickers = available_tickers(cfg)
    q_main, h = int(cfg["episodes"]["primary_query_bars"]), int(cfg["episodes"]["horizon_bars"])
    interval = int(cfg["bars"]["interval_minutes"])

    manifest = read_json(meta / "download_manifest.json")
    failed = pd.read_csv(meta / "failed_tickers.csv")
    vsum = pd.read_csv(meta / "validation" / "validation_summary.csv").set_index("ticker")
    bsum = pd.read_csv(meta / "preprocess" / "bars_summary.csv").set_index("ticker")
    sens = pd.read_csv(meta / "preprocess" / "min_minutes_sensitivity.csv").set_index("ticker")
    miss_bins = pd.read_csv(meta / "preprocess" / "missing_bins_by_session.csv")

    edir = episode_dir(cfg, q_main, h)
    ep = pd.read_parquet(edir / "episodes.parquet")
    tgt = pd.read_parquet(edir / "targets.parquet")
    info_main = read_json(edir / "build_info.json")

    # ---------------- A. dataset summary ----------------
    ep_counts = ep[ep["split"] != "embargo"].groupby("ticker").size()
    rows = []
    for t in tickers:
        v, b = vsum.loc[t], bsum.loc[t]
        rows.append({
            "ticker": t, "source": "HF Data Library (IEX HIST, clean 1-min)",
            "raw_file_status": manifest["entries"][t]["status"],
            "first_valid_ts": v["first_valid_ts"], "last_valid_ts": v["last_valid_ts"],
            "n_raw_rows": int(v["n_raw_rows"]), "n_valid_5min_bars": int(b["n_valid_bins"]),
            "n_expected_5min_bars": int(b["n_expected_bins"]),
            "n_missing_5min_bars": int(b["n_missing_bins"]), "missing_5min_pct": float(b["missing_bins_pct"]),
            "n_missing_1min": int(v["n_missing_minutes"]), "missing_1min_pct": float(v["missing_minutes_pct"]),
            "n_duplicate_timestamps": int(v["n_duplicate_timestamps"]),
            "n_excluded_invalid_rows": int(b["n_excluded_invalid"]),
            "n_excluded_after_end_date": int(b["n_excluded_outside_date_range"]),
            "n_sessions": int(b["n_sessions_in_coverage"]), "n_complete_sessions": int(b["n_complete_sessions"]),
            "n_episodes_60min": int(ep_counts.get(t, 0)),
        })
    summary = pd.DataFrame(rows)
    total = {"ticker": "ALL", "source": "", "raw_file_status": "",
             "first_valid_ts": summary["first_valid_ts"].min(), "last_valid_ts": summary["last_valid_ts"].max()}
    for c in summary.columns:
        if c.startswith("n_"):
            total[c] = int(summary[c].sum())
    total["missing_5min_pct"] = 100 * total["n_missing_5min_bars"] / total["n_expected_5min_bars"]
    total["missing_1min_pct"] = float(100 * vsum["n_missing_minutes"].sum() / vsum["n_expected_minutes"].sum())
    summary = pd.concat([summary, pd.DataFrame([total])], ignore_index=True)
    summary.to_csv(tables / "dataset_summary.csv", index=False)
    show = summary[["ticker", "first_valid_ts", "last_valid_ts", "n_raw_rows", "n_valid_5min_bars",
                    "n_missing_5min_bars", "missing_5min_pct", "n_duplicate_timestamps", "n_excluded_invalid_rows",
                    "n_complete_sessions", "n_sessions", "n_episodes_60min"]].copy()
    show["first_valid_ts"] = show["first_valid_ts"].str[:16]
    show["last_valid_ts"] = show["last_valid_ts"].str[:16]
    (tables / "dataset_summary.md").write_text(md_table(show, "{:,.2f}") + "\n")

    # ---------------- B. characteristics ----------------
    ablations = []
    for q in cfg["episodes"]["ablation_query_bars"]:
        d = episode_dir(cfg, int(q), h)
        if (d / "build_info.json").exists():
            bi = read_json(d / "build_info.json")
            sp = bi["n_episodes_by_split"]
            ablations.append({"query_minutes": int(q) * interval, "query_bars": int(q), "horizon_minutes": h * interval,
                              "n_windows_theoretical_full_calendar": bi["n_windows_theoretical_full_calendar"],
                              "n_windows_all_bins_observed": bi["n_windows_all_bins_observed"],
                              "n_episodes_after_quality_policy": bi["n_episodes_after_quality_policy"],
                              "train": sp.get("train", 0), "val": sp.get("val", 0), "test": sp.get("test", 0),
                              "embargo_purged": sp.get("embargo", 0)})
        else:
            ablations.append({"query_minutes": int(q) * interval, "query_bars": int(q), "status": PENDING})
    abl = pd.DataFrame(ablations)
    abl.to_csv(tables / "ablation_counts.csv", index=False)

    counts = ep.groupby(["ticker", "split"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[c for c in ["train", "val", "test", "embargo"] if c in counts.columns])
    counts.loc["ALL"] = counts.sum()
    counts.to_csv(tables / "episode_counts.csv")
    (tables / "episode_counts.md").write_text(md_table(counts.reset_index()) + "\n")

    split_sessions = ep.groupby("split")["session_date"].agg(["min", "max", "nunique"])

    labels_dir = cfg_path(cfg, "processed_dir") / "labels" / f"q{int(cfg['labels']['query_bars']):02d}_h{h:02d}"
    if (labels_dir / "label_config.json").exists():
        lab_cfg = read_json(labels_dir / "label_config.json")
        lab = pd.read_parquet(labels_dir / "labels.parquet")
        label_stats = {
            "status": "computed", "n_pairs": lab_cfg["n_pairs"], "n_queries": lab_cfg["n_queries"],
            "grade_thresholds": lab_cfg["grade_thresholds"], "temperature": lab_cfg["temperature"],
            "grade_counts_by_query_split": lab_cfg["grade_counts_by_query_split"],
            "grade_share_by_query_split": {s: {int(g): round(float(v), 4) for g, v in
                                               lab[lab.query_split == s]["grade"].value_counts(normalize=True)
                                               .sort_index().items()} for s in ["train", "val", "test"]},
            "distance_by_query_split": {s: describe(lab[lab.query_split == s]["distance"]) for s in
                                        ["train", "val", "test"]},
            "score_by_query_split": {s: describe(lab[lab.query_split == s]["score"]) for s in ["train", "val", "test"]},
        }
    else:
        label_stats = {"status": PENDING}

    # ---------------- C. descriptive statistics ----------------
    bars = load_bars(cfg, tickers)
    bl = bar_level_series(bars, int(cfg["features"]["rolling_vol_window"]))
    fut = tgt.loc[tgt["split"] != "embargo", ["episode_id", target_columns(h)[-1]]]
    fut_ticker = ep.loc[ep["split"] != "embargo", "ticker"].to_numpy()
    variables = {
        "ret_5m": "one-bar 5-min close-to-close log return (within session, contiguous bins)",
        "abs_ret_5m": "absolute one-bar log return",
        "log_range": "intrabar log(High/Low)",
        "range_over_prev_close": "(High-Low)/previous close",
        "volume": "5-min observed IEX volume (shares, split-adjusted)",
        "log_volume": "log1p(volume)",
        "rolling_vol": f"trailing RMS of {cfg['features']['rolling_vol_window']} one-bar returns (within session)",
        "fut_cum_ret_60m": "future 60-min cumulative log return log(C_{t+12}/C_t) (overlapping episodes)",
    }
    desc_rows = []
    for var in variables:
        if var == "fut_cum_ret_60m":
            vals, tk = fut[target_columns(h)[-1]].to_numpy(), fut_ticker
        else:
            vals, tk = bl[var].to_numpy(), bl["ticker"].to_numpy()
        for t in tickers:
            desc_rows.append({"variable": var, "ticker": t, **describe(vals[tk == t])})
        desc_rows.append({"variable": var, "ticker": "POOLED", **describe(vals)})
    desc = pd.DataFrame(desc_rows)
    desc.to_csv(tables / "descriptive_stats.csv", index=False)
    pooled = desc[desc["ticker"] == "POOLED"].drop(columns="ticker")
    (tables / "descriptive_stats_pooled.md").write_text(md_table(pooled, "{:.4g}") + "\n")
    med_vol = desc[(desc.variable == "volume") & (desc.ticker != "POOLED")].set_index("ticker")["q50"]
    med_price = bars.groupby("ticker")["close"].median()

    # ---------------- E. proposal table ----------------
    sp = info_main["n_episodes_by_split"]
    if label_stats["status"] == PENDING:
        label_dist = PENDING
    else:
        label_dist = "; ".join(
            f"{s} queries: " + ", ".join(f"grade {g} = {v:.1%}" for g, v in
                                         sorted(label_stats["grade_share_by_query_split"][s].items(), reverse=True))
            for s in ["train", "val", "test"])
    prop = [
        ("Data source", "HF Data Library (hfdatalibrary.com), 'clean' 1-minute OHLCV built from IEX Exchange HIST; "
                        "CC BY 4.0, DOI 10.5281/zenodo.19501604"),
        ("Ticker universe", f"{len(tickers)} of {len(cfg['tickers'])} requested: {', '.join(tickers)}"
                            + (f" (unavailable: {', '.join(failed['ticker'])})" if len(failed) else "")),
        ("Date range", f"{str(total['first_valid_ts'])[:10]} to {str(total['last_valid_ts'])[:10]} "
                       f"({int(bsum['n_sessions_in_coverage'].max())} NYSE sessions)"),
        ("Bar interval", f"{interval}-minute bars aggregated from 1-minute bars, 09:30-16:00 ET regular hours"),
        ("Valid 5-minute bars", f"{int(bsum['n_valid_bins'].sum()):,} "
                                f"({100 - total['missing_5min_pct']:.2f}% of expected bars)"),
        ("Complete episodes (60-min query + 60-min future)", f"{int(info_main['n_episodes_after_quality_policy']):,}"),
        ("Split counts (train / val / test)", f"{sp.get('train', 0):,} / {sp.get('val', 0):,} / {sp.get('test', 0):,} "
                                              f"(+{sp.get('embargo', 0):,} embargo-purged)"),
        ("Split dates", "; ".join(f"{s}: {cfg['splits'][s]['start']} to {cfg['splits'][s]['end']}"
                                  for s in ["train", "val", "test"])),
        ("Relevance label (planned)", "RMSE between query and candidate 12-step future cumulative log-return "
                                      "trajectories; grades 3/2/1/0 at train-only distance quantiles "
                                      f"{cfg['labels']['grade_quantiles']}; candidates restricted to episodes whose "
                                      "outcome is known at query time"),
        ("Relevance-label distribution (sampled pairs)", label_dist),
    ]
    prop_df = pd.DataFrame(prop, columns=["Item", "Value"])
    prop_df.to_csv(tables / "proposal_table.csv", index=False)
    (tables / "proposal_table.md").write_text(md_table(prop_df) + "\n")

    # ---------------- JSON ----------------
    stats = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config": cfg["_config_path"],
        "tickers_requested": cfg["tickers"], "tickers_available": tickers,
        "n_requested": len(cfg["tickers"]), "n_available": len(tickers),
        "failed_tickers": failed.to_dict(orient="records"),
        "existing_file_verification": manifest.get("existing_file_verification"),
        "coverage_identical_across_tickers": bool(vsum["coverage_start_session"].nunique() == 1
                                                  and vsum["coverage_end_session"].nunique() == 1),
        "coverage": {t: [vsum.loc[t, "first_valid_ts"], vsum.loc[t, "last_valid_ts"]] for t in tickers},
        "total_raw_rows": int(vsum["n_raw_rows"].sum()),
        "total_valid_1min_rows": int(vsum["n_valid_minutes"].sum()),
        "total_valid_5min_bars": int(bsum["n_valid_bins"].sum()),
        "total_expected_5min_bars": int(bsum["n_expected_bins"].sum()),
        "sessions_per_ticker": bsum["n_sessions_in_coverage"].to_dict(),
        "complete_sessions_per_ticker": bsum["n_complete_sessions"].to_dict(),
        "exclusions": {c.replace("excluded_", ""): int(vsum[c].sum()) for c in vsum.columns
                       if c.startswith("excluded_") and vsum[c].sum() > 0},
        "missing_5min_pct_by_ticker": bsum["missing_bins_pct"].round(4).to_dict(),
        "missing_1min_pct_by_ticker": vsum["missing_minutes_pct"].round(4).to_dict(),
        "sessions_with_missing_bins_distribution": {int(k): int(v) for k, v in
                                                    miss_bins["missing_bins"].value_counts().sort_index().items()},
        "sessions_with_most_tickers_missing_bins": {str(k): int(v) for k, v in miss_bins.groupby("session_date")
                                                    .size().sort_values(ascending=False).head(10).items()},
        "min_minutes_sensitivity_pooled": {k: int(v) for k, v in sens.sum().items()},
        "outlier_flags_total": int(vsum["n_outlier_flags"].sum()),
        "zero_volume_minutes_total": int(vsum["n_zero_volume_minutes"].sum()),
        "episodes_primary": {k: info_main[k] for k in ["n_windows_theoretical_full_calendar",
                                                       "n_windows_all_bins_observed",
                                                       "n_episodes_after_quality_policy", "n_episodes_by_split",
                                                       "split_separation_check"]},
        "split_session_ranges": {s: {"first": str(r["min"]), "last": str(r["max"]), "n_sessions": int(r["nunique"])}
                                 for s, r in split_sessions.iterrows()},
        "ablation_counts": ablations,
        "relevance_labels": label_stats,
        "descriptive_stats": {var: {r["ticker"]: {k: r[k] for k in desc.columns if k not in ("variable", "ticker")}
                                    for _, r in desc[desc.variable == var].iterrows()} for var in variables},
        "descriptive_variable_definitions": variables,
        "scale_notes": {"median_5min_volume_by_ticker": med_vol.to_dict(),
                        "median_close_by_ticker": med_price.round(2).to_dict(),
                        "volume_median_max_over_min": float(med_vol.max() / med_vol.min())},
    }
    write_json(reports / "dataset_statistics.json", stats)
    write_report(reports, cfg, stats, summary, abl, desc, label_stats, failed, tickers)
    log.info("wrote reports to %s", reports)


def write_report(reports, cfg, stats, summary, abl, desc, label_stats, failed, tickers):
    tot = summary[summary.ticker == "ALL"].iloc[0]
    sens = stats["min_minutes_sensitivity_pooled"]
    ep = stats["episodes_primary"]
    sv = stats["scale_notes"]
    lines = [
        "# Data analysis: intraday episode retrieval (SI 650)",
        "",
        f"_Generated {stats['generated_utc']} by `python -m src.analyze_data` from the files on disk. "
        "Every number below is computed from the downloaded/processed data._",
        "",
        "## Source and acquisition",
        "",
        "* Source: HF Data Library (https://hfdatalibrary.com), 'clean' version of 1-minute OHLCV bars built "
        "from IEX Exchange HIST; CC BY 4.0, DOI 10.5281/zenodo.19501604. Downloaded with the documented REST API "
        "(`/v1/bars/{ticker}?version=clean`, API key) on 2026-10-09; AAPL is the pre-existing browser export.",
        f"* Tickers available: **{stats['n_available']} of {stats['n_requested']}** requested "
        f"({', '.join(tickers)}).",
    ]
    for _, r in failed.iterrows():
        lines.append(f"* Not available: **{r['ticker']}** - {r['reason']}.")
    for v in stats.get("existing_file_verification") or []:
        lines.append(f"* Existing {v['ticker']} CSV vs a fresh API download (through {v['compared_through']}): "
                     f"{v['rows_csv']:,} vs {v['rows_api']:,} rows, {v['only_in_csv']} rows only in CSV, "
                     f"{v['only_in_api']} only in API, value mismatches {v['value_mismatches']}.")
    lines += [
        "* **Volume is observed IEX volume only** (the provider states IEX is roughly 2-3% of consolidated US "
        "volume); it is not consolidated-tape volume. Prices/volumes are split-adjusted only.",
        "* Timestamps: naive America/New_York wall-clock labels of the bar *start*; localised to "
        "America/New_York (DST handled by the tz database; regular hours never touch the 02:00 transition). "
        "Expected sessions/early closes come from the exchange_calendars XNYS calendar.",
        f"* Common analysis window: {cfg['date_range']['start']} to {cfg['date_range']['end']} "
        "(end = last session in the AAPL export; API files run one session longer and are cut).",
        f"* Coverage identical across tickers: {stats['coverage_identical_across_tickers']}.",
        "",
        "## A. Dataset summary",
        "",
        "Missing 5-minute bars are counted against the full exchange-calendar grid (78 bins per full session, "
        "42 per 13:00 early close); weekends and holidays are not expected. 'Excluded invalid' counts rows that "
        "failed validation (here only minutes after 13:00 on early-close days, i.e. outside regular hours). "
        "Episode counts exclude embargo-purged sessions.",
        "",
        (reports / "tables" / "dataset_summary.md").read_text(),
        "## B. Dataset characteristics",
        "",
        f"* Raw 1-minute rows: {stats['total_raw_rows']:,}; valid after validation: {stats['total_valid_1min_rows']:,}.",
        f"* Valid 5-minute bars: {stats['total_valid_5min_bars']:,} of {stats['total_expected_5min_bars']:,} "
        f"expected ({tot['missing_5min_pct']:.2f}% missing). 1-minute grid: {tot['missing_1min_pct']:.2f}% missing "
        "(in the clean data a missing minute mostly means no IEX trade in that minute).",
        f"* Exclusions by reason: {stats['exclusions']}. Zero-volume minutes: {stats['zero_volume_minutes_total']}. "
        f"Flag-only outliers (kept): {stats['outlier_flags_total']:,}.",
        f"* Ticker-sessions with missing bars, by number of bars missing: "
        f"{stats['sessions_with_missing_bins_distribution']}.",
        f"* Sessions where the most tickers have gaps: {stats['sessions_with_most_tickers_missing_bins']} "
        "(2024-12-23 is the provider-documented truncated session).",
        f"* Incomplete-bin sensitivity (pooled count of observed 5-min bins with >= k observed minutes): {sens}. "
        f"Main policy: min_minutes_per_bin = {cfg['bars']['min_minutes_per_bin']}.",
        f"* Primary episodes (60-min query, 60-min future, stride {cfg['episodes']['stride_bars']} bar): "
        f"{ep['n_windows_theoretical_full_calendar']:,} windows on the full calendar grid -> "
        f"{ep['n_windows_all_bins_observed']:,} with all 24 bins observed -> "
        f"{ep['n_episodes_after_quality_policy']:,} after the quality policy; by split {ep['n_episodes_by_split']}.",
        f"* Split separation check (latest future_end of earlier split < earliest obs_start of later split): "
        f"{ {k: v['ok'] for k, v in ep['split_separation_check'].items()} }.",
        f"* Split session ranges: {stats['split_session_ranges']}.",
        "",
        "Query-window ablation (future horizon fixed at 60 minutes):",
        "",
        md_table(abl),
        "",
        "Episodes by ticker and split (primary 60-minute query):",
        "",
        (reports / "tables" / "episode_counts.md").read_text(),
    ]
    if label_stats["status"] != PENDING:
        lines += [
            "Relevance labels (sampled pairs; experimental operational definition, not ground truth):",
            "",
            f"* {label_stats['n_pairs']:,} pairs; queries per split {label_stats['n_queries']}; "
            f"train-only grade thresholds (RMSE of cumulative log returns) {label_stats['grade_thresholds']}; "
            f"temperature T = {label_stats['temperature']:.6f}.",
            f"* Grade shares by query split: {label_stats['grade_share_by_query_split']}.",
            "",
        ]
    else:
        lines += ["Relevance labels: pending (run `python -m src.build_relevance_labels`).", ""]
    lines += [
        "## C. Descriptive statistics (pooled across tickers)",
        "",
        "Per-ticker rows are in `reports/tables/descriptive_stats.csv`. Future 60-minute returns come from "
        "overlapping episodes (stride 1 bar), so observations are strongly dependent.",
        "",
        (reports / "tables" / "descriptive_stats_pooled.md").read_text(),
        f"Pooled volume statistics are dominated by scale differences between tickers: the median 5-minute IEX "
        f"volume differs by a factor of {sv['volume_median_max_over_min']:.1f} between the most and least traded "
        f"names in the universe (per-ticker medians in `dataset_statistics.json`). Returns, log ranges and "
        "volatility are scale-free; raw prices are never used as features. For this reason log-volume is "
        "z-scored per ticker using training-period parameters.",
        "",
        "## D. Figures",
        "",
        "Regenerate with `python -m src.plot_data`. Files in `reports/figures/`:",
        "",
        "1. `fig1_coverage_timeline.png` - share of expected 5-min bars present, per ticker and month.",
        "2. `fig2_missing_rates.png` - missing 5-min bar rate per ticker.",
        "3. `fig3_aapl_example_sessions.png` - AAPL 5-min closes over the latest five consecutive complete sessions.",
        "4. `fig4_one_bar_returns.png` - distribution of one-bar 5-min log returns.",
        "5. `fig5_future_returns.png` - distribution of future 60-min cumulative log returns.",
        "6. `fig6_episode_counts.png` - primary episodes by ticker and split.",
        "",
        "## E. Proposal-ready table",
        "",
        (reports / "tables" / "proposal_table.md").read_text(),
        "## F. Backup-source assessment",
        "",
        f"The primary source served {stats['n_available']} of {stats['n_requested']} tickers, above the 10-ticker "
        "floor, so no backup provider was used or implemented. The only failure is META, which the source does "
        "not list (only the legacy FB symbol exists); it was not substituted. If a backup were ever needed, it "
        "would have to provide: 1-minute (or finer) regular-hours OHLCV for the same tickers and dates; a "
        "documented timestamp convention and timezone; consistent split adjustment; a stated volume definition "
        "(ideally consolidated); legitimate programmatic access and licence. It would be kept in a separate raw "
        "directory and configuration, never mixed with IEX-only bars, because IEX volume and OHLC are not "
        "comparable with consolidated-tape values.",
        "",
        "## Known limitations",
        "",
        "* Single-venue IEX data: volume and possibly OHLC differ from the consolidated tape; busted trades are "
        "not removed by the provider.",
        "* The provider's clean filter (|log return| > 25%, 3xMAD Brownlees-Gallo) may remove genuine extreme "
        "minutes before this pipeline sees them.",
        "* Survivorship: the ticker universe is today's liquid names, chosen ex post.",
        "* Missing opening bins (09:30-09:35) are the most common gap, so episodes starting at the open are "
        "under-represented.",
        "* Overlapping stride-1 episodes are highly dependent; statistics over episodes are not i.i.d.",
        "",
    ]
    (reports / "data_analysis.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
