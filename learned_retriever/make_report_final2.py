# Report tables and figures for the final round (facets, coverage, rerankers, TS-RAG plug-in, 1-second studies).
# Reads the aggregate result files copied into results/final2/ (no episode data) and writes
#   results/final2/report_tables_final2.md      (markdown tables, numbers only, no prose)
#   figures/fig_primary_test.png, fig_ndcg_vs_coverage.png, fig_plugin_test.png, fig_tick_size_direction.png,
#   fig_leadlag.png                             (300 dpi, 6.5 in text width)
# python make_report_final2.py
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES, OUT = HERE / "results/final2", HERE / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID, GRAY = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
COV_TARGET = 0.663
OURS, THEIRS = {"Bi-encoder (ours)"}, {"TS-RAG (price)", "Cross-RAG"}
NUM = r"[+-]?\d+\.\d+"
TRIP = re.compile(r"(" + NUM + r") \[(" + NUM + r"), (" + NUM + r")\]")
FCOLS = ["nDCG orig", "nDCG sf", "size IC", "dir IC", "dir hit", "ES skill", "ES skill shape", "cov80", "width80"]
ORDER = ["Bi-encoder (ours)", "Context-match", "BM25", "Euclidean (ret)", "Vol-match", "Multi-facet (round-robin)",
         "TS-RAG (price)", "Cross-RAG", "LambdaMART aware", "LambdaMART blind", "Cross-encoder", "Flat-future prior"]


def color(m):
    return BLUE if m in OURS else ORANGE if m in THEIRS else GRAY


def short(m):
    return {"TS-RAG (price)": "TS-RAG", "Multi-facet (round-robin)": "Multi-facet", "Euclidean (ret)": "Euclidean",
            "Cosine (ret)": "Cosine", "Bi-encoder (ours)": "Bi-encoder (ours)"}.get(m, m)


def triples(line):
    return [tuple(map(float, t)) for t in TRIP.findall(line)]


# ---------- parsers ----------
def facets_table(path, header):
    """The summary block that starts at `header` ('=== test all' / '=== val B'): method x FCOLS."""
    lines = path.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(header))
    rows = {}
    for l in lines[i + 2:]:
        if not l.strip():
            break
        m = re.match(r"^(.*?)\s{2,}(\S+)\s+(" + NUM + ".*)$", l)
        rows[m.group(1).strip()] = dict(zip(FCOLS, map(float, re.findall(NUM, m.group(3)))))
    return pd.DataFrame(rows).T


def primary_ci(path):
    rows = {}
    for l in path.read_text().splitlines()[1:]:
        t = triples(l)
        r = {}
        for k, key in enumerate(["cov80", "skill_vw", "size_ic", "vs_bienc"]):
            if k < len(t):
                r[key], r[key + "_lo"], r[key + "_hi"] = t[k]
        rows[l[:26].strip()] = r
    return pd.DataFrame(rows).T


def plugin(path):
    txt = path.read_text().splitlines()
    head = next(k for k, l in enumerate(txt) if l.startswith("method"))
    cols = ["mse@12", "mse@64", "wql@12", "wql@64", "cov80@12", "width80@12", "size rho"]
    summ = {}
    for l in txt[head + 1:]:
        if not l.strip():
            break
        name, *vals = re.split(r"\s{2,}", l.strip())
        vals = " ".join(vals).split()
        summ[name] = dict(zip(cols, [float(v) for v in vals]))
    diffs = {}
    for l in txt:
        m = re.match(r"\s+(.+?)\s+mse@12 ", l)
        if m:
            keys = re.findall(r"(\w+@\d+) " + NUM, l)
            diffs[m.group(1).strip()] = dict(zip(keys, triples(l)))
    return pd.DataFrame(summ).T, diffs


def tick_block(path, title_start):
    """Pooled block of tick_pilot / leadlag: {horizon: {method: [triples]}}."""
    lines = path.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("##### " + title_start))
    out, h = {}, None
    for l in lines[i + 1:]:
        if l.startswith("#####"):
            break
        m = re.match(r"=== next (\d+) s", l)
        if m:
            h = int(m.group(1))
            out[h] = {}
            continue
        t = triples(l)
        if h is not None and t:
            out[h][re.split(r"\s{2,}", l.strip())[0]] = t
    return out


def tk_size(t):  # tick_pilot rows: 3 triples (dir, hit, size), 2 (dir, hit) or 1 (size only)
    return t[2] if len(t) == 3 else t[0] if len(t) == 1 else None


def tk_hit(t):
    return t[1] if len(t) >= 2 else None


# ---------- load ----------
T = facets_table(RES / "facets_test.txt", "=== test all")
V = facets_table(RES / "facets_val.txt", "=== val B")
PC = primary_ci(RES / "primary_ci_test.txt")
PLs, PLd = plugin(RES / "plugin_test.txt")
TK = tick_block(RES / "tick_pilot.txt", "POOLED")
LL = tick_block(RES / "leadlag.txt", "POOLED single")


def mdtable(df, fmt="{:+.3f}"):
    cols = list(df.columns)
    L = ["| " + " | ".join(["Method"] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        L.append("| " + " | ".join([str(i)] + [v if isinstance(v, str) else fmt.format(v) for v in r]) + " |")
    return "\n".join(L)


def ci(r, k, f="{:+.3f}"):
    return f"{f.format(r[k])} [{f.format(r[k + '_lo'])}, {f.format(r[k + '_hi'])}]" if pd.notna(r.get(k)) else "—"


def tstr(t, f="{:+.3f}"):
    return "—" if t is None else f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]"


md = ["# Final-round report tables (generated by make_report_final2.py; numbers only)", ""]
t1 = pd.DataFrame({m: {"Coverage (target 0.663)": ci(PC.loc[m], "cov80", "{:.3f}"),
                       "Skill, volatile queries weighted fully": ci(PC.loc[m], "skill_vw"),
                       "Size IC": ci(PC.loc[m], "size_ic"),
                       "Skill minus bi-encoder": ci(PC.loc[m], "vs_bienc")} for m in ORDER}).T
md += ["## Table 1. Primary metrics (pre-declared), test: 1,000 queries, 190 dates; 95% CI, bootstrap over dates",
       "", mdtable(t1), ""]

sec = T.loc[["Random"] + ORDER, ["nDCG orig", "nDCG sf", "dir hit", "ES skill shape", "width80"]]
sec = sec.rename(columns={"ES skill shape": "Shape ES skill", "width80": "Range width (bp)"})
md += ["## Table 2. Secondary metrics, test", "", mdtable(sec, "{:.3f}"), ""]

t3 = pd.DataFrame({m: {"Coverage val-B": V.loc[m, "cov80"], "Coverage test": T.loc[m, "cov80"],
                       "Skill (vol-wtd) val-B": V.loc[m, "ES skill"], "Skill (vol-wtd) test": T.loc[m, "ES skill"],
                       "Size IC val-B": V.loc[m, "size IC"], "Size IC test": T.loc[m, "size IC"],
                       "nDCG orig val-B": V.loc[m, "nDCG orig"], "nDCG orig test": T.loc[m, "nDCG orig"]}
                   for m in ORDER}).T
md += ["## Table 3. Val-B (496 queries) vs test (1,000 queries)", "", mdtable(t3), ""]

md += ["## Table 4. Loss ablation, val nDCG@10: paired difference vs the listwise softmax loss (3 seeds; 95% CI)", "",
       "| Loss | Type | Original labels | Scale-free labels |", "|---|---|---|---|",
       "| Softmax cross-entropy (default) | listwise | reference | reference |",
       "| LambdaRank (E9, asym+obs) | pairwise, nDCG-weighted | -0.0027 [-0.0065, +0.0011] | -0.0376 [-0.0439, -0.0313] |",
       "| Plackett-Luce ES (E12, sym+ctx) | listwise, permutation | -0.0318 [-0.0382, -0.0255] | n/a |",
       "| Plackett-Luce ES, warm start (E12) | listwise, permutation | -0.0214 [-0.0274, -0.0155] | n/a |",
       "| Plackett-Luce ES (E12, asym+obs) | listwise, permutation | -0.0498 [-0.0567, -0.0429] | n/a |",
       "| Softmax + PL-ES (E14, sym+ctx) | listwise, mixed | -0.0046 [-0.0091, -0.0001] | -0.0135 [-0.0189, -0.0081] |",
       "| Energy-score loss (E8, r2_es_obs) | listwise, set-level | 0.2675 vs 0.3428 (unpaired means) | n/a |", ""]

md += ["## Table 5. TS-RAG plug-in (same checkpoint, swapped retrieved windows), test", "",
       mdtable(PLs, "{:.5f}"), "", "Paired difference vs TS-RAG's own retrieval (95% day-block CI; negative = better):",
       "", "| Variant | wQL@12 | wQL@64 | MSE@12 |", "|---|---|---|---|"]
for v, d in PLd.items():
    md.append(f"| {v} | " + " | ".join(tstr(d.get(k), "{:+.5f}") for k in ("wql@12", "wql@64", "mse@12")) + " |")
md.append("")

md += ["## Table 6. 1-second retrieval, 7 stocks pooled (16,296 queries; 95% CI, block bootstrap)", "",
       "| Method | Size IC 10s | Size IC 60s | Dir hit 10s | Dir hit 60s |", "|---|---|---|---|---|"]
for m in TK[10]:
    md.append(f"| {m} | {tstr(tk_size(TK[10][m]))} | {tstr(tk_size(TK[60][m]))} | "
              f"{tstr(tk_hit(TK[10][m]), '{:.3f}')} | {tstr(tk_hit(TK[60][m]), '{:.3f}')} |")
md += ["", "## Table 7. 1-second lead-lag direction test, 5 single stocks pooled (69,930 queries)", "",
       "| Method | Hit 2s | Hit 10s | Hit 60s |", "|---|---|---|---|"]
for m in LL[2]:
    md.append(f"| {m} | " + " | ".join(tstr(LL[h][m][1], "{:.3f}") for h in (2, 10, 60)) + " |")
md.append("")
for name, f in [("Table 8. Volatility filter (val; verbatim output)", "voltest.txt"),
                ("Table 9. Size calibration of the top-10 (val; verbatim output)", "sizecal.txt")]:
    if (RES / f).exists():
        md += [f"## {name}", "", "```", (RES / f).read_text().strip(), "```", ""]
(RES / "report_tables_final2.md").write_text("\n".join(md))


# ---------- figures ----------
def dot_ci(ax, names, est, lo, hi, xlabel, ref=None, ref_label=None):
    y = np.arange(len(names))[::-1]
    for yi, n, e, a, b in zip(y, names, est, lo, hi):
        ax.plot([a, b], [yi, yi], color=color(n), lw=2, solid_capstyle="round", zorder=2)
        ax.plot(e, yi, "o", ms=6, color=color(n), mec="white", mew=1.5, zorder=3)
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        if ref_label:
            ax.text(ref, len(names) - 0.4, ref_label, color=MUTED, fontsize=7.5, ha="center", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([short(n) for n in names])
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(axis="y", length=0)


fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.8), sharey=True)
P = PC.loc[ORDER].astype(float)
dot_ci(axs[0], ORDER, P.cov80, P.cov80_lo, P.cov80_hi, "Coverage of\n10-member range", COV_TARGET, "calibrated")
dot_ci(axs[1], ORDER, P.skill_vw, P.skill_vw_lo, P.skill_vw_hi, "Skill vs random\n(volatile weighted fully)", 0)
dot_ci(axs[2], ORDER, P.size_ic, P.size_ic_lo, P.size_ic_hi, "Size IC\n(Spearman)", 0)
fig.suptitle("Primary metrics on test. Blue: ours. Orange: TS-RAG and Cross-RAG retrievers.", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(OUT / "fig_primary_test.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 3.6))
# label offsets in points; the calibrated cluster (top left) gets leader lines, three of its members stay unlabelled
OFF = {"Random": (-6, 14, "right"), "Cross-RAG": (6, -26, "left"), "TS-RAG (price)": (-4, -22, "center"),
       "Bi-encoder (ours)": (40, -26, "left"), "BM25": (0, 12, "center"), "Euclidean (ret)": (8, 0, "left"),
       "LambdaMART aware": (8, 4, "left"), "LambdaMART blind": (8, -6, "left"), "Cross-encoder": (-8, 4, "right"),
       "Flat-future prior": (-8, 0, "right")}
for m in ORDER + ["Random"]:
    x, yv = T.loc[m, "nDCG orig"], T.loc[m, "cov80"]
    ax.plot(x, yv, "o", ms=8, color=color(m) if m != "Random" else INK, mec="white", mew=1.5,
            zorder=4 if m in OURS else 3)
    if m in OFF:
        dx, dy, ha = OFF[m]
        lead = abs(dy) > 10
        ax.annotate(short(m), (x, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK,
                    va="center", ha=ha, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6) if lead else None)
ax.annotate("unlabelled, also calibrated:\nContext-match, Vol-match, Multi-facet", (0.215, 0.674),
            xytext=(0.215, 0.47), fontsize=7.5, color=MUTED, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.set_ylim(top=0.76)
ax.axhline(COV_TARGET, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
ax.text(T["nDCG orig"].max(), COV_TARGET + 0.015, "calibrated coverage (0.663)", color=MUTED, fontsize=7.5,
        ha="right")
ax.set_xlabel("nDCG@10, original pairwise relevance labels")
ax.set_ylabel("Coverage of retrieved range")
ax.grid(color=GRID, lw=0.8, zorder=0)
ax.set_title("Test: the highest-nDCG retrievers return ranges that miss most outcomes", fontsize=9, color=INK,
             loc="left")
fig.tight_layout()
fig.savefig(OUT / "fig_ndcg_vs_coverage.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 2.4))
lab = {"Chronos-Bolt (no retrieval)": "No retrieval (Chronos-Bolt)", "hybrid": "TS-RAG top-20 re-ranked by size",
       "random": "Random windows", "volmatch": "Size-matched windows", "oracle_size": "Oracle true-size windows"}
vs = [v for v in lab if v in PLd]
y = np.arange(len(vs))[::-1]
for yi, v in zip(y, vs):
    e, a, b = PLd[v]["wql@12"]
    c = GRAY
    ax.plot([a, b], [yi, yi], color=c, lw=2, solid_capstyle="round")
    ax.plot(e, yi, "o", ms=6, color=c, mec="white", mew=1.5)
ax.axvline(0, color=MUTED, lw=1, ls=(0, (3, 3)))
ax.set_yticks(y)
ax.set_yticklabels([lab[v] for v in vs])
ax.set_xlabel("wQL@12 minus TS-RAG with its own retrieval (negative = better)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.tick_params(axis="y", length=0)
ax.set_title("TS-RAG plug-in, test: size-matched windows, even oracle ones, do not help", fontsize=9, color=INK,
             loc="left")
fig.tight_layout()
fig.savefig(OUT / "fig_plugin_test.png", dpi=300)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
meths = list(TK[60])
y = np.arange(len(meths))[::-1]
for ax, kind in zip(axs, ["size", "hit"]):
    for yi, m in zip(y, meths):
        t = tk_size(TK[60][m]) if kind == "size" else tk_hit(TK[60][m])
        if t is None:
            continue
        c = BLUE if m == "Vol-match" else GRAY
        ax.plot([t[1], t[2]], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(t[0], yi, "o", ms=6, color=c, mec="white", mew=1.5)
    ax.axvline(0.5 if kind == "hit" else 0, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.set_xlabel("Size IC, next 60 s" if kind == "size" else "Direction hit rate, next 60 s")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks(y)
axs[0].set_yticklabels(meths)
fig.suptitle("1-second data, 7 stocks pooled: size is retrievable, direction is not", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(OUT / "fig_tick_size_direction.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 2.8))
hs = [2, 10, 60]
styles = {"Ridge (lead features)": (ORANGE, "Ridge on SPY/QQQ lead features"),
          "Lead-lag kNN": (BLUE, "Retrieval with lead features"),
          "Own-only kNN": (GRAY, "Retrieval on own past only"), "Random": (INK, "Random")}
xs = np.arange(len(hs))
for m, (c, name) in styles.items():
    e, lo, hi = (np.array([LL[h][m][1][j] for h in hs]) for j in range(3))
    if m in ("Ridge (lead features)", "Lead-lag kNN"):
        ax.fill_between(xs, lo, hi, color=c, alpha=0.12, lw=0)
    ax.plot(xs, e, "-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label=name)
ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
ax.set_xticks(xs)
ax.set_xticklabels([f"next {h} s" for h in hs])
ax.set_xlim(-0.2, 2.2)
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
ax.text(2.2, 0.4935, "bands: 95% CI (shown for the two lead-feature methods)", color=MUTED, fontsize=7, ha="right")
ax.set_ylabel("Direction hit rate")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_title("Lead-lag at 1 s, 5 single stocks pooled: direction signal only within about 10 s", fontsize=9,
             color=INK, loc="left")
fig.tight_layout()
fig.savefig(OUT / "fig_leadlag.png", dpi=300)
plt.close(fig)
print("wrote", RES / "report_tables_final2.md", "and 5 figures in", OUT)
