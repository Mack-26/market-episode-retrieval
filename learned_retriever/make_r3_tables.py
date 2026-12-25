"""Round 3: compact markdown tables for the research log, read straight from the generated files
(summary.json, forecast_esval*.csv, forecast_val*.csv, extra_ci_r3.json). No numbers are computed here
beyond picking rows.

python make_r3_tables.py <round3_dir>   -> <round3_dir>/round3_tables.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1]).expanduser()
summ = json.loads((d / "summary.json").read_text())
BASE = ["Random", "BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match", "Flat-future prior",
        "Hub-shape prior"]
KEEP_R12 = ["r1_sym [original]", "r1_symctx [original]", "r1_symctx [scalefree]", "r1_asymobs [original]",
            "r1_asymobs [scalefree]", "r1_prior [original]", "r1_prior [scalefree]", "r2_es_obs [original]"]
learned = sorted(m for m in summ["original"]["val"] if m.startswith("r3_"))
rows = BASE + KEEP_R12 + learned


def f(p):
    return f"{p['diff']:+.4f} [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]"


md = ["## nDCG@10, official val pool (from summary.json; mean of 3 seeds; CIs mean +- 1.96 SE)\n"]
for labels in ("original", "scalefree"):
    md.append(f"\n### {labels} labels\n")
    md.append("| Method | All | Q4 | vs BM25 | Q4 vs BM25 | vs TS-RAG | vs Cross-RAG | vs r1_symctx (same labels) | seed sd |")
    md.append("|---" * 9 + "|")
    res = summ[labels]["val"]
    for m in rows:
        if m not in res:
            continue
        r = res[m]
        cells = [f"{r['overall']['ndcg@10']:.4f}", f"{r['ndcg10_by_quartile']['Q4 (most volatile)']:.4f}"]
        for k in ("vs_bm25", "vs_bm25_q4", "vs_tsrag", "vs_crossrag", "vs_ref"):
            cells.append(f(r[k]) if k in r else "–")
        cells.append(f"{r['seed_std_ndcg10']:.4f}" if "seed_std_ndcg10" in r else "–")
        md.append(f"| {m} | " + " | ".join(cells) + " |")

for tag, title in (("esval", "independent val ES pool (8,000 queries)"), ("val", "official val pool (1,000 queries)")):
    df = pd.read_csv(d / f"forecast_{tag}.csv")
    df = df[df.variant == "mean"].set_index(["method", "subset"])
    sd = pd.read_csv(d / f"forecast_{tag}_seeds.csv")
    sd = sd[sd.metric == "es"].set_index(["method", "subset"])
    ci = pd.read_csv(d / f"forecast_{tag}_ci.csv").set_index(["method", "vs", "subset"])
    meth = [m for m in ["Climatology", "Random"] + BASE[1:6] + KEEP_R12 + learned if (m, "all") in df.index]
    md.append(f"\n## ES on the {title} (from forecast_{tag}.csv / _seeds.csv)\n")
    md.append("| Method | ES skill | Q4 ES skill | rvES skill | Q4 rvES skill | Q4 cov80 (0.663) | Q4 cov_mm (0.818) "
              "| seeds all | seeds Q4 | sd all / Q4 |")
    md.append("|---" * 10 + "|")
    for m in meth:
        a, b = df.loc[(m, "all")], df.loc[(m, "Q4")]
        if (m, "all") in sd.index:
            sa, sq = sd.loc[(m, "all")], sd.loc[(m, "Q4")]
            seeds = [" ".join(f"{s[f'skill_s{j}']:+.4f}" for j in range(int(s.n_seeds))) for s in (sa, sq)]
            sds = f"{sa['sd']:.4f} / {sq['sd']:.4f}"
        else:
            seeds, sds = ["–", "–"], "–"
        md.append(f"| {m} | {a.es_skill:+.4f} | {b.es_skill:+.4f} | {a.rves_skill:+.4f} | {b.rves_skill:+.4f} | "
                  f"{b.cov80:.3f} | {b.cov_minmax:.3f} | {seeds[0]} | {seeds[1]} | {sds} |")
    bases = [b for b in ["BM25", "Vol-match", "PredVol-match", "TS-RAG (price)", "Cross-RAG", "r1_symctx [original]"]
             if (meth[0], b, "all") in ci.index or any((m, b, "all") in ci.index for m in meth)]
    md.append(f"\n### ES difference in skill units, {title} (positive = better; * = all 3 seeds on the same side)\n")
    md.append("| Method | " + " | ".join(f"vs {b} | Q4 vs {b}" for b in bases) + " |")
    md.append("|---" * (1 + 2 * len(bases)) + "|")
    for m in [m for m in meth if m in sd.index.get_level_values(0) or m in BASE]:
        cells = []
        for b in bases:
            for sub in ("all", "Q4"):
                if (m, b, sub) in ci.index:
                    r = ci.loc[(m, b, sub)]
                    star = "*" if ((m, "all") in sd.index and r.seeds_same_side) else ""
                    cells.append(f"{r.d_es_skill:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]{star}")
                else:
                    cells.append("–")
        md.append(f"| {m} | " + " | ".join(cells) + " |")

ex = d / "extra_ci_r3.json"
if ex.exists():
    md.append("\n## Extra nDCG@10 CIs (extra_ci_r3.json)\n")
    md.append("| Comparison | All | Q4 |")
    md.append("|---|---|---|")
    for k, v in json.loads(ex.read_text()).items():
        md.append(f"| {k} | {f(v['all'])} | {f(v['Q4'])} |")

best = []
for p in sorted(d.iterdir()):
    if (p / "run.json").exists() and p.name.startswith("r3_"):
        j = json.loads((p / "run.json").read_text())
        best.append((p.name, j["best_epoch"], len(pd.read_csv(p / "history.csv"))))
md.append("\n## Best epoch / epochs run (run.json, history.csv)\n")
md.append("| Run | best epoch | epochs run |")
md.append("|---|---|---|")
md += [f"| {n} | {b} | {e} |" for n, b, e in best]
(d / "round3_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
