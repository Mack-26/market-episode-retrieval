# figs 2 and 3 for the report. usage: python figs.py <scratch dir>, reads example_query.json from it
# and writes into <scratch dir>/report/
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = sys.argv[1]
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# fig 2: one example query with its BM25 top 3 and the best match in the pool
d = json.load(open(f"{S}/example_query.json"))
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
xo = [-55 + 5 * i for i in range(12)]; xf = [5 + 5 * i for i in range(12)]
def path(e):
    o = [1e4 * (v - e["observed_cum"][-1]) for v in e["observed_cum"]]
    return xo + [0] + xf, o + [0] + [1e4 * v for v in e["future_cum"]]
def lab(e, pre):
    t = e["obs_end"][11:16]
    return f'{pre}{e["ticker"]} {e["session_date"]} (decision {t}), grade {e["grade"]}'
ax.axvspan(0, 60, color="#f2f2f2", zorder=0)
ax.axvline(0, color="#888", lw=0.8, ls="--")
ax.axhline(0, color="#ccc", lw=0.6)
for e, c in zip(d["bm25_top3"], ["#9ecae1", "#4292c6", "#08519c"][::-1]):
    x, y = path(e); ax.plot(x, y, color=c, lw=1.3, label=lab(e, f'BM25 rank {e["rank"]}: '))
b = d["oracle_best"][0]; x, y = path(b)
ax.plot(x, y, color="#2ca02c", lw=1.6, ls="-", label=lab(b, "Most relevant in pool: "))
q = d["query"]; x, y = path(q)
ax.plot(x, y, color="black", lw=2.2, label=f'Query: {q["ticker"]} {q["session_date"]}, 12:50–13:50 observed')
ax.text(-58, ax.get_ylim()[1] * 0.92, "Observed hour (seen by the retriever)", fontsize=9, color="#444")
ax.text(3, ax.get_ylim()[1] * 0.92, "Next hour (hidden; used only for relevance)", fontsize=9, color="#444")
ax.set_xlabel("Minutes relative to decision time")
ax.set_ylabel("Cumulative log return (basis points)")
ax.set_xlim(-60, 62)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(f"{S}/report/fig2_example.png")

# fig 3: nDCG@10 gain over Random, numbers copied from the results tables
orig = [("Recency", .0052, -.0014, .0119), ("Cosine (returns)", -.0003, -.0065, .0059), ("TS-RAG (returns)", .0017, -.0044, .0079),
        ("TS-RAG (price)", .0269, .0191, .0347), ("BM25", .0453, .0361, .0545), ("Vol-match", .0450, .0356, .0544),
        ("Cosine (all features)", .0474, .0382, .0565), ("Euclidean (all features)", .0478, .0399, .0556), ("Euclidean (returns)", .0926, .0829, .1024)]
sf = {"Recency": (.0007, -.0052, .0067), "Cosine (returns)": (.0054, -.0005, .0112), "TS-RAG (returns)": (-.0007, -.0065, .0052),
      "TS-RAG (price)": (-.0020, -.0076, .0037), "BM25": (.0082, .0022, .0142), "Vol-match": (.0001, -.0059, .0062),
      "Cosine (all features)": (-.0000, -.0061, .0060), "Euclidean (all features)": (.0003, -.0056, .0063), "Euclidean (returns)": (-.0027, -.0083, .0028)}
names = [o[0] for o in orig]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=200, sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
for ax, vals, title in [(axes[0], [o[1:] for o in orig], "Original labels (size + direction)"),
                        (axes[1], [sf[n] for n in names], "Scale-free labels (shape only)")]:
    for i, (m, lo, hi) in enumerate(vals):
        sig = lo > 0 or hi < 0
        c = "#08519c" if sig and m > 0 else ("#c0392b" if sig else "#999999")
        ax.plot([lo, hi], [i, i], color=c, lw=1.6); ax.plot(m, i, "o", color=c, ms=5)
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_title(title, fontsize=10); ax.set_xlabel("nDCG@10 minus Random (95% CI)")
    ax.grid(axis="x", color="#eee", lw=0.6)
axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names)
fig.tight_layout(); fig.savefig(f"{S}/report/fig3_gain.png")
print("ok")
