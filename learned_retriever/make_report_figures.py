# Report figures for the learned retriever, drawn from the final result tables in results/.
# python make_report_figures.py   (writes figures/*.png at 300 dpi, sized for a 6.5 in text width)
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES, OUT = HERE / "results", HERE / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
QUART = ["Q1\n(calmest)", "Q2", "Q3", "Q4\n(most volatile)"]


def hbars(ax, labels, series, names, colors, xlabel):
    """Grouped horizontal bars, first item at the top."""
    y = np.arange(len(labels))[::-1]
    h = 0.8 / len(series)
    for i, (vals, name, c) in enumerate(zip(series, names, colors)):
        ax.barh(y + (len(series) - 1) * h / 2 - i * h, vals, height=h * 0.9, color=c, label=name, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.tick_params(axis="y", length=0)


# 1. what the labels reward: share of relevant candidates by query x candidate volatility (test pools)
qc = pd.read_csv(RES / "label_qc.csv").query("query_split == 'test'")
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), constrained_layout=True)
for ax, (name, title) in zip(axes, [("original", "Original labels (RMSE of future paths)"),
                                    ("scalefree", "Scale-free labels (shape only)")]):
    m = qc[qc.labels == name].pivot(index="qq", columns="cq", values="rel").to_numpy()
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=0.55)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if m[i, j] > 0.3 else INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(QUART, fontsize=7.5)
    ax.set_yticks(range(4))
    ax.set_yticklabels(QUART, fontsize=7.5)
    ax.set_xlabel("Candidate volatility quartile")
    ax.set_ylabel("Query volatility quartile")
    ax.set_title(title, fontsize=9, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.colorbar(im, ax=axes, shrink=0.8, label="Share of candidates with grade >= 2", format=lambda v, _: f"{v:.0%}")
fig.savefig(OUT / "fig_label_volatility.png", dpi=300)
plt.close(fig)

# 2. test nDCG@10: a ranker that ignores the query beats every retriever
nd = json.loads((RES / "final_ndcg.json").read_text())
rows = [("Random", "Random|10"), ("Cross-RAG retriever", "Cross-RAG|10"), ("TS-RAG retriever", "TS-RAG (price)|10"),
        ("BM25", "BM25|10"), ("Vol-match", "Vol-match|10"), ("Learned retriever", "r4_symctx_orglv [original]|50")]
prior = {"original": ("Flat-future prior\n(ignores the query)", "Flat-future prior|10"),
         "scalefree": ("Typical-shape prior\n(ignores the query)", "Hub-shape prior|10")}
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), constrained_layout=True, sharey=False)
for ax, (ls, title) in zip(axes, [("original", "Original labels"), ("scalefree", "Scale-free labels")]):
    d = nd[f"{ls}|test"]
    labels = [r[0] for r in rows] + [prior[ls][0]]
    vals = [d[r[1]]["all"] for r in rows] + [d[prior[ls][1]]["all"]]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.7, color=[BLUE] * len(rows) + [ORANGE], zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Test nDCG@10")
    ax.set_title(title, fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.tick_params(axis="y", length=0)
fig.savefig(OUT / "fig_ndcg_priors.png", dpi=300)
plt.close(fig)

# 3. forecast skill of the next hour (energy score vs climatology), test
p2 = pd.read_csv(RES / "phase2_summary.csv").drop_duplicates("finalist").set_index("finalist")
rf = pd.read_csv(RES / "refs_summary.csv").set_index("law")
items = [("Volatility model + bell curve", p2.loc["P0"]),
         ("Retrieval + volatility hybrid", p2.loc["P4"]),
         ("Random past futures, vol-rescaled", p2.loc["P3_N200"]),
         ("Learned retriever, vol-rescaled", p2.loc["P5"]),
         ("TS-RAG retriever, vol-rescaled", rf.loc["TS-RAG (price) b1 N200 (P5 config)"]),
         ("Cross-RAG retriever, vol-rescaled", rf.loc["Cross-RAG b1 N200 (P5 config)"]),
         ("Learned retriever, raw futures", p2.loc["P7"]),
         ("TS-RAG retriever, raw futures", rf.loc["TS-RAG (price) raw N50 (P7 config)"]),
         ("Cross-RAG retriever, raw futures", rf.loc["Cross-RAG raw N50 (P7 config)"])]
fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
hbars(ax, [i[0] for i in items], [[float(i[1]["es all"]) for i in items], [float(i[1]["es Q4"]) for i in items]],
      ["All test queries", "Most volatile quarter (Q4)"], [BLUE, ORANGE], "Forecast skill vs climatology (energy score)")
ax.axvline(0, color=MUTED, lw=0.8)
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.savefig(OUT / "fig_forecast_skill.png", dpi=300)
plt.close(fig)

# 4. how well each method ranks the size of the next hour's move (rank IC), test
vi = pd.read_csv(RES / "law_volic.csv").pivot(index="forecast", columns="subset", values="ic")
items = [("Best vol model (predvol)", "vol model predvol"), ("Gradient boosting", "vol model histgb"),
         ("HAR + time of day", "vol model har_tod"), ("HAR", "vol model har"), ("EWMA", "vol model ewma"),
         ("Realised vol, last hour", "vol model rv_hour"), ("Time-of-day profile", "vol model tod"),
         ("Learned retriever", "law P7"), ("BM25", "law BM25 raw N50 (P7 config)"),
         ("Vol-match", "law Vol-match raw N50 (P7 config)"), ("TS-RAG retriever", "law TS-RAG (price) raw N50 (P7 config)"),
         ("Cross-RAG retriever", "law Cross-RAG raw N50 (P7 config)")]
fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
hbars(ax, [i[0] for i in items], [[vi.loc[i[1], "all"] for i in items], [vi.loc[i[1], "Q4"] for i in items]],
      ["All test queries", "Most volatile quarter (Q4)"], [BLUE, ORANGE],
      "Rank correlation with the next hour's realised volatility")
ax.axhline(4.5, color=MUTED, lw=0.6, ls="--")
ax.text(0.98, 4.7, "volatility models above, retrievers (top-50 futures) below", transform=ax.get_yaxis_transform(),
        ha="right", fontsize=7.5, color=MUTED)
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.savefig(OUT / "fig_vol_ranking.png", dpi=300)
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
