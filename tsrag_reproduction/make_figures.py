"""Report figures for RESULTS.md, drawn from the result files in results/ (PNG + PDF in figures/).

Colour follows the method everywhere (validated categorical slots, adjacent CVD dE >= 9.1):
TS-RAG (price) blue, BM25 orange, Vol-match aqua, TS-RAG (ret) yellow; Random and references are
neutral gray. Label sets are never colours: original vs scale-free are separate panels.
Every difference is paired per query with a normal 95% CI (as in summarize_results.py).

Run locally: python make_figures.py [results_dir] [figures_dir]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
OUT.mkdir(exist_ok=True)

# ---- palette and chrome (reference palette, light mode) --------------------------------------
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
METHOD = {"TS-RAG (price)": "#2a78d6", "BM25": "#eb6834", "Vol-match": "#1baf7a", "TS-RAG (ret)": "#eda100",
          "Recency": "#e87ba4", "Random": MUTED}
LABEL_SET = {"original": "Original labels (size + shape)", "scalefree": "Scale-free labels (shape only)"}
Q_ORDER = ["Q1 (calmest)", "Q2", "Q3", "Q4 (most volatile)"]
Q_TICKS = ["Q1\ncalmest", "Q2", "Q3", "Q4\nmost volatile"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def suptitle(fig, title, subtitle):
    h = fig.get_size_inches()[1]
    fig.subplots_adjust(top=1 - 0.42 / h)  # panel titles sit just under the subtitle
    fig.text(0.0, 1.0 + 0.36 / h, title, fontsize=13, fontweight="bold", ha="left", va="bottom", color=INK,
             transform=fig.transFigure)
    fig.text(0.0, 1.0 + 0.08 / h, subtitle, fontsize=10, ha="left", va="bottom", color=INK2, transform=fig.transFigure)


def paired(w, a, b):
    d = (w[a] - w[b]).dropna()
    return d.mean(), 1.96 * d.sem()


def zero_line(ax, axis="x", label=None):
    (ax.axvline if axis == "x" else ax.axhline)(0, color=INK2, linewidth=1, zorder=1)
    if label and axis == "x":
        pass


pq = {ls: pd.read_csv(R / f"ranking/per_query_{ls}.csv") for ls in LABEL_SET}

# ===========================================================================================
# Fig 1 - reproduction: ours vs paper
# ===========================================================================================
rep = pd.DataFrame({
    "dataset": ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange"],
    "mse_ours": [0.3556, 0.2451, 0.2904, 0.1465, 0.1453, 0.0624], "mse_paper": [0.3557, 0.2451, 0.2906, 0.1466, 0.1454, 0.0627],
    "mae_ours": [0.3623, 0.2981, 0.3113, 0.2230, 0.1770, 0.1716], "mae_paper": [0.3624, 0.2982, 0.3114, 0.2231, 0.1771, 0.1718]})
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, m in zip(axes, ("mse", "mae")):
    lo, hi = 0, rep[[f"{m}_ours", f"{m}_paper"]].values.max() * 1.12
    ax.plot([lo, hi], [lo, hi], color=AXIS, linewidth=1, zorder=1)
    ax.scatter(rep[f"{m}_paper"], rep[f"{m}_ours"], s=46, color=METHOD["TS-RAG (price)"], edgecolor=SURFACE,
               linewidth=2, zorder=3)
    nudge = {("mse", "ETTm2"): (-44, 4), ("mae", "Weather"): (-52, 4), ("mae", "ETTh2"): (-40, 4)}
    for r in rep.itertuples():
        ax.annotate(r.dataset, (getattr(r, f"{m}_paper"), getattr(r, f"{m}_ours")),
                    xytext=nudge.get((m, r.dataset), (6, -10)), textcoords="offset points", fontsize=8.5, color=INK2)
    diff = (rep[f"{m}_ours"] - rep[f"{m}_paper"]).abs().max()
    ax.text(0.04, 0.93, f"largest gap {diff:.4f}", transform=ax.transAxes, fontsize=9, color=INK2)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"Paper {m.upper()}", ylabel=f"Our {m.upper()}", aspect="equal")
    ax.set_title(m.upper())
suptitle(fig, "TS-RAG reproduces on its own benchmarks",
         "Zero-shot, Chronos-Bolt backbone, horizon 64; diagonal = exact match. Electricity not run.")
save(fig, "fig1_reproduction")

# ===========================================================================================
# Fig 2 - gain over Random, both label sets (test bars, val dots)
# ===========================================================================================
methods = ["TS-RAG (ret)", "TS-RAG (price)", "Vol-match", "BM25"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, ls in zip(axes, LABEL_SET):
    for i, m in enumerate(methods):
        for split in ("test", "val"):
            w = pq[ls][pq[ls].query_split == split].pivot(index="query_id", columns="method", values="ndcg@10")
            mu, e = paired(w, m, "Random")
            if split == "test":
                ax.barh(i, mu, height=0.42, color=METHOD[m], zorder=2)
                ax.errorbar(mu, i, xerr=e, color=INK, elinewidth=1.2, capsize=3, zorder=3)
                ax.text(max(mu, 0) + e + 0.002, i, f"{mu:+.3f}", va="center", ha="left", fontsize=8.5, color=INK2)
            else:
                ax.scatter(mu, i - 0.34, marker="D", s=22, facecolor=SURFACE, edgecolor=INK2, linewidth=1.2, zorder=4)
    zero_line(ax, "x", "= Random")
    ax.set_yticks(range(len(methods)), methods)
    ax.set_xlabel("nDCG@10 minus Random (0 = Random; paired 95% CI)")
    ax.set_title(LABEL_SET[ls])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.015, 0.065)
axes[1].legend(handles=[Line2D([], [], color=INK2, marker="s", linestyle="", markersize=8, label="test (2026), bar + CI"),
                        Line2D([], [], color=INK2, marker="D", markerfacecolor=SURFACE, linestyle="", label="val (2025)")],
               loc="lower right")
suptitle(fig, "The advantage over Random is volatility matching, and it vanishes for shape",
         "Same queries and candidates; only the relevance definition changes. 1,000 queries per split.")
save(fig, "fig2_gain_over_random")

# ===========================================================================================
# Fig 3 - volatility: relevant candidates and gain by quartile
# ===========================================================================================
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1, 1.15, 1.15]})
fig.subplots_adjust(wspace=0.38)
ax = axes[0]
for ls, col, mk in (("original", INK2, "o"), ("scalefree", "#6250d6", "s")):
    t = pq[ls][(pq[ls].query_split == "test") & (pq[ls].method == "Random")]
    y = t.groupby("vol_quartile").n_grade3.mean().reindex(Q_ORDER)
    ax.plot(range(4), y.values, color=col, marker=mk, markersize=7, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.text(3.22, y.values[-1], "original" if ls == "original" else "scale-free", va="center", fontsize=9, color=INK2)
ax.set_xticks(range(4), Q_TICKS)
ax.set_xlim(-0.3, 4.3)
ax.set_ylim(0, 80)
ax.set_ylabel("Grade-3 candidates per query (of 500)")
ax.set_title("Relevant candidates per query")
for ax, ls in zip(axes[1:], LABEL_SET):
    sp = pq[ls][pq[ls].query_split == "test"]
    qmap = sp[sp.method == "Random"].set_index("query_id").vol_quartile
    w = sp.pivot(index="query_id", columns="method", values="ndcg@10")
    for k, m in enumerate(["TS-RAG (price)", "BM25", "Vol-match"]):
        mus, es = [], []
        for q in Q_ORDER:
            mu, e = paired(w[qmap.reindex(w.index) == q], m, "Random")
            mus.append(mu)
            es.append(e)
        ax.errorbar(np.arange(4) + (k - 1) * 0.09, mus, yerr=es, color=METHOD[m], marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, elinewidth=1, capsize=0, label=m)
    zero_line(ax, "y")
    ax.text(3.92, 0.004, "Random", va="bottom", ha="right", fontsize=8.5, color=INK2)
    ax.set_xticks(range(4), Q_TICKS)
    ax.set_xlim(-0.3, 3.95)
    ax.set_ylim(-0.065, 0.225)
    ax.set_ylabel("nDCG@10 minus Random")
    ax.set_title(LABEL_SET[ls])
axes[2].legend(loc="upper right")
suptitle(fig, "Gains live in calm hours; volatile hours get worse than chance",
         "Test queries by observed realised volatility (train quartile edges). Left: why the original average is "
         "dominated by calm queries.")
save(fig, "fig3_volatility")

# ===========================================================================================
# Fig 4 - single-feature screen (val)
# ===========================================================================================
GROUP = {"rv_since_open": "volatility", "win_rv": "volatility", "rv_prev_day": "volatility", "rv_prev_5d": "volatility",
         "spy_rv": "market", "spy_ret": "market", "rel_ret": "market", "sector_ret": "market",
         "win_ret": "shape", "mom_15m": "shape", "mom_last3": "shape", "trend": "shape", "ac1": "shape", "pos_in_range": "shape",
         "ret_since_open": "session", "gap": "session", "tod_min": "time of day", "min_to_close": "time of day",
         "vol_abn": "volume", "BM25": "reference", "TS-RAG (price)": "reference"}
scr = {ls: pd.read_csv(R / f"ranking/feature_screen_{ls}.csv").set_index("ranker") for ls in LABEL_SET}
order = scr["original"].sort_values("vs_random").index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(10.5, 7), sharey=True, sharex=True)
for ax, ls in zip(axes, LABEL_SET):
    t = scr[ls].reindex(order)
    for i, (name, r) in enumerate(t.iterrows()):
        col = METHOD.get(name, INK2)
        sig = r.ci_low > 0 or r.ci_high < 0
        ax.plot([r.ci_low, r.ci_high], [i, i], color=col, linewidth=1.4, zorder=2)
        ax.scatter(r.vs_random, i, s=40, color=col if sig else SURFACE, edgecolor=col, linewidth=1.6, zorder=3)
    zero_line(ax, "x", "= Random")
    ax.set_yticks(range(len(order)), [f"{n}  · {GROUP[n]}" for n in order])
    ax.set_xlabel("nDCG@10 minus Random (0 = Random; val, 95% CI)")
    ax.set_title(LABEL_SET[ls])
    ax.grid(axis="y", visible=False)
axes[1].legend(handles=[Line2D([], [], marker="o", color=INK2, linestyle="", label="CI excludes 0"),
                        Line2D([], [], marker="o", color=INK2, markerfacecolor=SURFACE, linestyle="", label="CI includes 0")],
               loc="lower right")
suptitle(fig, "Only volatility features carry relevance, and none of them carries shape",
         "Each feature ranks candidates by closeness to the query's value. Validation queries only; "
         "BM25 and TS-RAG shown for reference.")
save(fig, "fig4_feature_screen")

# ===========================================================================================
# Fig 5 - candidate age
# ===========================================================================================
rel = pd.read_csv(R / "extras/candidate_age_relevance.csv")
rank = pd.read_csv(R / "extras/candidate_age_ranking.csv")
buckets = ["< 3 months", "3-12 months", "1-2 years", "> 2 years"]
b_ticks = ["< 3 mo", "3–12 mo", "1–2 yr", "> 2 yr"]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
fig.subplots_adjust(wspace=0.38)
ax = axes[0]
for ls, col, mk in (("original", INK2, "o"), ("scalefree", "#6250d6", "s")):
    r = rel[(rel.query_split == "val") & (rel.label_set == ls)].set_index("bucket").reindex(buckets)
    ax.plot(range(4), r.p_grade_ge2.values, color=col, marker=mk, markersize=7, markeredgecolor=SURFACE,
            markeredgewidth=2)
    ax.text(3.22, r.p_grade_ge2.values[-1] + (0.008 if ls == "original" else -0.008), "original" if ls == "original" else "scale-free", va="center",
            fontsize=9, color=INK2)
ax.set_xticks(range(4), b_ticks)
ax.set_xlim(-0.3, 4.3)
ax.set_ylim(0, 0.26)
ax.set_ylabel("Share of candidates relevant (grade ≥ 2)")
ax.set_title("Relevance by candidate age (val)")
for ax, ls in zip(axes[1:], LABEL_SET):
    k = rank[(rank.query_split == "val") & (rank.label_set == ls)].set_index("bucket").reindex(buckets)
    for m in ["Random", "Recency", "TS-RAG (price)", "BM25", "Vol-match"]:
        ax.plot(range(4), k[m].values, color=METHOD[m], marker="o", markersize=6, markeredgecolor=SURFACE,
                markeredgewidth=1.5, linewidth=2 if m != "Random" else 1.6, label=m)
    ax.set_xticks(range(4), b_ticks)
    ax.set_ylabel("nDCG@10 within the age bucket")
    ax.set_title(LABEL_SET[ls])
    ax.set_ylim(0.27, 0.40)
axes[2].legend(loc="upper left", ncol=2)
suptitle(fig, "Old history is not worse for shape; for size, the volatile 2022 market is",
         "Age = query time minus the candidate's future end. Right: 30 candidates sampled per query and age bucket, "
         "so buckets compare fairly.")
save(fig, "fig5_candidate_age")

# ===========================================================================================
# Fig 6 - retrieval as a forecast
# ===========================================================================================
fc = pd.read_csv(R / "extras/retrieval_forecast.csv")
fc = fc[fc.split == "test"]
names = ["Random", "TS-RAG (price)", "BM25", "Vol-match", "Oracle (original)", "Oracle (scale-free)"]
cols = [METHOD["Random"], METHOD["TS-RAG (price)"], METHOD["BM25"], METHOD["Vol-match"], INK2, INK2]
ticks = [n.replace(" (", "\n(") for n in names]
mean = fc[fc.variant == "mean"].set_index("method").reindex(names)
vs = fc[fc.variant == "vol-scaled"].set_index("method").reindex(names)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
ax = axes[0]
for i, (n, c) in enumerate(zip(names, cols)):
    oracle = "Oracle" in n
    ax.bar(i, mean.loc[n, "hit_rate"], width=0.55, color=SURFACE if oracle else c, hatch="//" if oracle else None,
           edgecolor=c, linewidth=1.2 if oracle else 0, zorder=2)
    ax.text(i, max(mean.loc[n, "hit_rate"], 0.5) + 0.02, f"{mean.loc[n, 'hit_rate']:.0%}", ha="center", fontsize=9, color=INK2)
ax.axhline(0.5, color=INK2, linewidth=1)
ax.set_xticks(range(len(names)), ticks, fontsize=8.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Direction hit rate, final step")
ax.set_title("Direction: real rankers sit on the 50% coin-flip line")
ax.grid(axis="x", visible=False)
ax = axes[1]
for i, (n, c) in enumerate(zip(names, cols)):
    oracle = "Oracle" in n
    ax.bar(i - 0.15, mean.loc[n, "vol_ic"], width=0.28, color=SURFACE if oracle else c, hatch="//" if oracle else None,
           edgecolor=c, linewidth=1.2 if oracle else 0, zorder=2)
    ax.bar(i + 0.15, vs.loc[n, "vol_ic"], width=0.28, color=SURFACE, edgecolor=c, linewidth=1.6, zorder=2)
ax.set_xticks(range(len(names)), ticks, fontsize=8.5)
ax.set_ylim(-0.05, 1.0)
ax.set_ylabel("Spearman, forecast vs actual future volatility")
ax.set_title("Size: the skill is the query's own volatility")
ax.grid(axis="x", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=INK2, label="plain average of top 10"),
                   plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=INK2, linewidth=1.6,
                                 label="scaled to the query's volatility")], loc="upper left")
suptitle(fig, "Retrieved analogues predict how much, not which way",
         "Forecast = average future of each query's top-10 candidates; test queries. Hatched = oracle ranking by the "
         "true distance (upper bound).")
save(fig, "fig6_retrieval_forecast")

# ===========================================================================================
# Fig 7 - classic IR models vs BM25 (forest plot)
# ===========================================================================================
models = ["Random", "TS-RAG (price)", "RRF (BM25 + TS-RAG)", "RRF (BM25 + TS-RAG + Vol)", "BM25 -> TS-RAG (top 100)",
          "BM25 + Rocchio PRF", "BM25 + MMR (lambda 0.7)"]
labels = ["Random", "TS-RAG (price)", "RRF: BM25 + TS-RAG", "RRF: BM25 + TS-RAG + Vol", "BM25, re-ranked by TS-RAG",
          "BM25 + Rocchio PRF", "BM25 + MMR (λ 0.7)"]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, sharex=True)
for ax, ls in zip(axes, LABEL_SET):
    p = pd.read_csv(R / f"extras/retrieval_models_per_query_{ls}.csv")
    for i, m in enumerate(models[::-1]):
        for split, mk, fill, off in (("test", "o", True, 0.12), ("val", "D", False, -0.12)):
            w = p[p.query_split == split].pivot(index="query_id", columns="method", values="ndcg@10")
            mu, e = paired(w, m, "BM25")
            col = METHOD.get(m, INK2)
            ax.plot([mu - e, mu + e], [i + off] * 2, color=col, linewidth=1.4, zorder=2)
            ax.scatter(mu, i + off, marker=mk, s=36 if mk == "o" else 26, color=col if fill else SURFACE,
                       edgecolor=col, linewidth=1.5, zorder=3)
    zero_line(ax, "x", "= BM25")
    ax.set_yticks(range(len(models)), labels[::-1])
    ax.set_xlabel("nDCG@10 minus BM25 (0 = BM25; paired 95% CI)")
    ax.set_title(LABEL_SET[ls])
    ax.grid(axis="y", visible=False)
axes[1].legend(handles=[Line2D([], [], marker="o", color=INK2, linestyle="", label="test (2026)"),
                        Line2D([], [], marker="D", color=INK2, markerfacecolor=SURFACE, linestyle="", label="val (2025)")],
               loc="lower left")
suptitle(fig, "No classic IR extension beats plain BM25",
         "Fusion, two-stage re-ranking, pseudo-relevance feedback and diversification, all with textbook parameters.")
save(fig, "fig7_ir_models")

# ===========================================================================================
# Fig 8 - industry peers
# ===========================================================================================
ind = pd.read_csv(R / "extras/industry_peers.csv")
short = ["Other sector", "Same sector,\nother ticker", "Same ticker,\nearlier session", "Same-time peer\n(not eligible)"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, ls in zip(axes, LABEL_SET):
    for i, val in enumerate(ind[f"p_ge2_{ls}"].values):
        elig = ind.eligible.iat[i] == "yes"
        ax.bar(i, val, width=0.5, color=METHOD["TS-RAG (price)"] if elig else SURFACE,
               edgecolor=METHOD["TS-RAG (price)"], hatch=None if elig else "//", linewidth=0 if elig else 1.2, zorder=2)
        ax.text(i, val + 0.01, f"{val:.0%}", ha="center", fontsize=9, color=INK2)
    ax.set_xticks(range(4), short, fontsize=8.5)
    ax.set_ylim(0, 0.45)
    ax.set_title(LABEL_SET[ls])
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Share of candidates relevant (grade ≥ 2)")
suptitle(fig, "Industry history doesn't help; same-time peers would, but their outcome is unknown",
         "Val + test queries. A same-time peer's next hour is the query's own unknown future, so it fails the "
         "availability rule.")
save(fig, "fig8_industry_peers")

# ===========================================================================================
# Fig 9 - how much the two label sets agree
# ===========================================================================================
ct = pd.read_csv(R / "ranking/grade_crosstab.csv", index_col=0)
share = ct.div(ct.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(5.2, 4.4))
seq = plt.matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#9ec5f4", "#2a78d6", "#104281"])
ax.imshow(share.values, cmap=seq, vmin=0, vmax=0.75)
for i in range(4):
    for j in range(4):
        v = share.values[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10, color="#ffffff" if v > 0.45 else INK)
ax.set_xticks(range(4), ["0", "1", "2", "3"])
ax.set_yticks(range(4), ["0", "1", "2", "3"])
ax.set_xlabel("Scale-free grade")
ax.set_ylabel("Original grade")
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
suptitle(fig, "The two relevance definitions mostly disagree",
         "Row share of all 1.5 M pairs; rank correlation of the distances 0.44.")
save(fig, "fig9_label_agreement")


# ===========================================================================================
# Window-configuration grid (results/agg/grid_summary.csv from summarize_grid.py)
# ===========================================================================================
import json  # noqa: E402

grid = pd.read_csv(R / "agg/grid_summary.csv")
CFG_ORDER = ["b1m_q5", "b1m_q15", "b1m_q30", "b1m_q60", "b5m_q3", "b5m_q6", "b5m_q12", "b5m_q24", "b15m_q4", "b15m_q8"]


def cfg_label(c):
    bar, q = c[1:].split("m_q")
    return f"{bar}-min bars · {int(bar) * int(q)} min"


# y positions with a gap between bar sizes, so the three families read as groups
Y = {}
y = 0
for c in CFG_ORDER[::-1]:
    Y[c] = y
    y += 1 if c not in ("b5m_q3", "b15m_q4") else 1.6
YT = [Y[c] for c in CFG_ORDER]
YL = [cfg_label(c) for c in CFG_ORDER]
CURRENT = "b5m_q12"


def mark_current(ax):
    ax.axhspan(Y[CURRENT] - 0.45, Y[CURRENT] + 0.45, color=GRID, alpha=0.6, zorder=0, linewidth=0)


val = grid[grid.split == "val"].set_index("config")

# ---- Fig 10: coverage and relevant candidates ---------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
fig.subplots_adjust(wspace=0.12)
ax = axes[0]
for c in CFG_ORDER:
    ax.barh(Y[c], val.loc[c, "coverage"], height=0.5, color=METHOD["TS-RAG (price)"], zorder=2)
    ax.text(val.loc[c, "coverage"] + 0.02, Y[c], f"{val.loc[c, 'coverage']:.0%} · {val.loc[c, 'episodes'] / 1e6:.2f} M",
            va="center", fontsize=8.5, color=INK2)
mark_current(ax)
ax.set_xlim(0, 1.45)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
ax.set_yticks(YT, YL)
ax.set_xlabel("Windows kept (every bar observed) · episodes")
ax.set_title("Coverage")
ax.grid(axis="y", visible=False)
for ax, ls, ttl in ((axes[1], "original", "Original labels"), (axes[2], "scalefree", "Scale-free labels")):
    for c in CFG_ORDER:
        a, b = val.loc[c, f"{ls}:g3_Q1"], val.loc[c, f"{ls}:g3_Q4"]
        ax.plot([a, b], [Y[c]] * 2, color=AXIS, linewidth=2, zorder=1)
        ax.scatter(a, Y[c], s=46, color=INK2, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.scatter(b, Y[c], s=46, color=SURFACE, edgecolor=INK2, linewidth=1.6, zorder=3)
    mark_current(ax)
    ax.set_xlim(0, 85)
    ax.set_xlabel("Grade-3 candidates per query (of 500)")
    ax.set_title(ttl)
    ax.grid(axis="y", visible=False)
axes[2].legend(handles=[Line2D([], [], marker="o", color=INK2, linestyle="", label="calmest quartile (Q1)"),
                        Line2D([], [], marker="o", color=INK2, markerfacecolor=SURFACE, linestyle="", label="most volatile (Q4)")],
               loc="lower right")
suptitle(fig, "1-min bars lose most long windows; the calm-vs-volatile imbalance holds at every window",
         "Val queries. Shaded row = the project's current configuration (5-min bars, 60-min windows).")
save(fig, "fig10_grid_coverage")

# ---- Fig 11: gain over Random per configuration --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True, sharex=True)
for ax, ls in zip(axes, LABEL_SET):
    for k, m in enumerate(["TS-RAG (price)", "BM25", "Vol-match"]):
        for c in CFG_ORDER:
            yy = Y[c] + (1 - k) * 0.22
            mu, lo, hi = val.loc[c, f"{ls}:{m}"], val.loc[c, f"{ls}:{m}:lo"], val.loc[c, f"{ls}:{m}:hi"]
            sig = lo > 0 or hi < 0
            ax.plot([lo, hi], [yy, yy], color=METHOD[m], linewidth=1.3, zorder=2)
            ax.scatter(mu, yy, s=30, color=METHOD[m] if sig else SURFACE, edgecolor=METHOD[m], linewidth=1.4, zorder=3,
                       label=m if c == CFG_ORDER[0] else None)
    zero_line(ax, "x")
    mark_current(ax)
    ax.set_yticks(YT, YL)
    ax.set_xlabel("nDCG@10 minus Random (0 = Random; val, 95% CI)")
    ax.set_title(LABEL_SET[ls])
    ax.grid(axis="y", visible=False)
axes[0].legend(loc="lower right")
suptitle(fig, "The window changes how much volatility matching wins, never whether shape is found",
         "Every configuration, val queries; filled = CI excludes 0. Shaded row = current configuration.")
save(fig, "fig11_grid_gains")

# ---- Fig 12: volatile hours and fusion per configuration -----------------------------------
fusion = {}
for c in CFG_ORDER:
    p = pd.read_csv(R / f"agg/{c}/retrieval_models_per_query_original.csv")
    w = p[p.query_split == "val"].pivot(index="query_id", columns="method", values="ndcg@10")
    d = (w["RRF (BM25 + TS-RAG + Vol)"] - w["BM25"]).dropna()
    fusion[c] = (d.mean(), 1.96 * d.sem())
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
ax = axes[0]
for k, m in enumerate(["TS-RAG (price)", "BM25", "Vol-match"]):
    for c in CFG_ORDER:
        yy = Y[c] + (1 - k) * 0.22
        mu, lo, hi = val.loc[c, f"original:{m}:Q4"], val.loc[c, f"original:{m}:Q4lo"], val.loc[c, f"original:{m}:Q4hi"]
        ax.plot([lo, hi], [yy, yy], color=METHOD[m], linewidth=1.3, zorder=2)
        ax.scatter(mu, yy, s=30, color=METHOD[m] if (lo > 0 or hi < 0) else SURFACE, edgecolor=METHOD[m],
                   linewidth=1.4, zorder=3, label=m if c == CFG_ORDER[0] else None)
zero_line(ax, "x")
mark_current(ax)
ax.set_yticks(YT, YL)
ax.set_xlabel("nDCG@10 minus Random on the most volatile quartile")
ax.set_title("Volatile hours (original labels)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
ax = axes[1]
for c in CFG_ORDER:
    mu, e = fusion[c]
    sig = abs(mu) > e
    ax.plot([mu - e, mu + e], [Y[c]] * 2, color=INK2, linewidth=1.4, zorder=2)
    ax.scatter(mu, Y[c], s=36, color=INK2 if sig else SURFACE, edgecolor=INK2, linewidth=1.5, zorder=3)
zero_line(ax, "x")
mark_current(ax)
ax.set_xlabel("RRF (BM25 + TS-RAG + Vol) minus BM25 (0 = BM25)")
ax.set_title("Rank fusion vs BM25 (original labels)")
ax.grid(axis="y", visible=False)
suptitle(fig, "Volatile hours lose at every window; fusion only pays off with 1-min bars",
         "Val queries, 95% CIs; filled = CI excludes 0. With 1-min bars Vol-match beats BM25, so adding it to the fusion helps.")
save(fig, "fig12_grid_volatile_fusion")

# ---- Fig 13: retrieval as a forecast per configuration -------------------------------------
fcs = {c: pd.read_csv(R / f"agg/{c}/retrieval_forecast.csv") for c in CFG_ORDER}
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
for ax, key, ttl, xl in ((axes[0], "hit_rate", "Direction", "Direction hit rate, final step"),
                         (axes[1], "vol_ic", "Size", "Spearman, forecast vs actual future volatility")):
    for c in CFG_ORDER:
        f = fcs[c][fcs[c].split == "val"].set_index(["variant", "method"])[key]
        pts = {"BM25": f[("mean", "BM25")], "Vol-match": f[("mean", "Vol-match")], "TS-RAG (price)": f[("mean", "TS-RAG (price)")]}
        ref = f[("mean", "Random")] if key == "hit_rate" else f[("vol-scaled", "Random")]
        top = f[("mean", "Oracle (scale-free)")] if key == "hit_rate" else f[("mean", "Oracle (original)")]
        ax.plot([min(list(pts.values()) + [ref]), top], [Y[c]] * 2, color=GRID, linewidth=2, zorder=1)
        ax.scatter(ref, Y[c], marker="D", s=30, color=SURFACE, edgecolor=MUTED, linewidth=1.5, zorder=3,
                   label=("Random" if key == "hit_rate" else "Random, scaled to query vol") if c == CFG_ORDER[0] else None)
        for m, v in pts.items():
            ax.scatter(v, Y[c], s=30, color=METHOD[m], edgecolor=SURFACE, linewidth=1, zorder=4,
                       label=m if c == CFG_ORDER[0] else None)
        ax.scatter(top, Y[c], marker="s", s=34, color=SURFACE, edgecolor=INK2, linewidth=1.5, hatch="////", zorder=3,
                   label=("oracle (scale-free)" if key == "hit_rate" else "oracle (original)") if c == CFG_ORDER[0] else None)
    if key == "hit_rate":
        ax.axvline(0.5, color=INK2, linewidth=1, zorder=1)
    mark_current(ax)
    ax.set_yticks(YT, YL)
    ax.set_xlabel(xl)
    ax.set_title(ttl)
    ax.grid(axis="y", visible=False)
axes[0].set_xlim(0.45, 1.0)
axes[1].set_xlim(0.0, 1.0)
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
suptitle(fig, "At every window, analogues give size but not direction, far below the oracle ceiling",
         "Top-10 average forecast, val queries. Vertical line = coin flip.")
save(fig, "fig13_grid_forecast")

# ---- Fig 14: mixed-duration pool --------------------------------------------------------------
mx = json.loads((R / "mixed/mixed_summary.json").read_text())
durs = ["3", "6", "12", "24"]
dur_lbl = ["15 min", "30 min", "60 min", "120 min"]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
fig.subplots_adjust(wspace=0.75)
ax = axes[0]
rr = mx["test"]["relevance_rate_qdur_x_cdur"]
M = np.array([[rr[q][c] for c in durs] for q in durs])
ax.imshow(M, cmap=seq, vmin=0.0, vmax=0.25)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=10, color="#ffffff" if M[i, j] > 0.17 else INK)
ax.set_xticks(range(4), dur_lbl)
ax.set_yticks(range(4), dur_lbl)
ax.set_xlabel("Candidate duration")
ax.set_ylabel("Query duration")
ax.set_title("Share of candidates relevant (test)")
ax.grid(False)
for s_ in ax.spines.values():
    s_.set_visible(False)
ax = axes[1]
names = ["Same-duration", "TS-RAG (price)", "TS-RAG (price, 12pt)", "Vol-match", "BM25"]
cols = [INK2, METHOD["TS-RAG (price)"], METHOD["TS-RAG (price)"], METHOD["Vol-match"], METHOD["BM25"]]
for i, (n, col) in enumerate(zip(names[::-1], cols[::-1])):
    for split, mk, off in (("test", "o", 0.12), ("val", "D", -0.12)):
        v = mx[split]["vs_random"][n]
        sig = v["ci_low"] > 0 or v["ci_high"] < 0
        ax.plot([v["ci_low"], v["ci_high"]], [i + off] * 2, color=col, linewidth=1.4, zorder=2)
        hollow = (n == "TS-RAG (price, 12pt)") or not sig or split == "val"
        ax.scatter(v["diff"], i + off, marker=mk, s=34 if mk == "o" else 26, color=SURFACE if hollow else col,
                   edgecolor=col, linewidth=1.5, zorder=3)
    same = mx["test"]["overall"][n]["top10_same_dur"]
    ax.text(0.0105, i, f"{same:.0%} same duration in top 10", va="center", fontsize=8.5, color=INK2)
zero_line(ax, "x")
ax.set_xlim(-0.022, 0.03)
ax.set_yticks(range(len(names)), [n.replace("TS-RAG (price, 12pt)", "TS-RAG (12-pt)") for n in names[::-1]])
ax.set_xlabel("nDCG@10 minus Random (0 = Random; 95% CI)")
ax.set_title("Rankers on the mixed pool")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="o", color=INK2, linestyle="", label="test"),
                   Line2D([], [], marker="D", color=INK2, markerfacecolor=SURFACE, linestyle="", label="val")],
          loc="upper left", fontsize=8)
suptitle(fig, "Relevance doesn't favour the query's own duration, and no ranker gains from mixing",
         "5-min bars, 15–120 min episodes, 125 candidates per duration; shape relevance (time- and scale-free). "
         "Short futures are smoother after resampling, so they match more often.")
save(fig, "fig14_mixed_pool")
