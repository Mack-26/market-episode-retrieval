"""Round 4: compact tables for the research log, read from the generated files only (ndcg/h<N>/summary.json and
the forecast_esval_A_h<N> outputs). python make_r4_tables.py <round4_dir> -> <round4_dir>/round4_tables.md
(round4_tables_A.md and round4_tables_B.md hold the full A and B tables)."""
import json
import sys
from pathlib import Path

from r4_common import Stage, cross_ci, fmt

d = Path(sys.argv[1]).expanduser()
stages = [d / "herd/stage1", d / "herd/stage2", d / "herd/e17_h10"]
ROWS = ["BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match", "r1_prior [original]", "r1_prior [scalefree]",
        "r1_symctx [original]", "r3_symctx_slow [original]", "r3_both_symctx [both]", "r4_ens [original]",
        "r4_symctx_lv [original]", "r4_symctx_orglv [original]", "r4_symctx_es [original]", "r4_symctx_volq [original]"]
f = lambda p: f"{p['diff']:+.4f} [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]"
md = ["# Round 4 compact tables (generated)\n"]
for n in (10, 50):
    p = d / f"ndcg/h{n}/summary.json"
    s = json.loads(p.read_text())
    md.append(f"\n## Official val pool nDCG@10, herd N={n} (all methods herded the same way; mean of 3 seeds)\n")
    md.append("| Method | Orig | Orig Q4 | Orig vs BM25 | sd | SF | SF Q4 | SF vs BM25 | sd |")
    md.append("|---" * 9 + "|")
    rows = ROWS + sorted(m for m in s["original"]["val"] if m.startswith("r4_fuse"))
    for m in rows:
        if m not in s["original"]["val"]:
            continue
        cells = []
        for ls in ("original", "scalefree"):
            r = s[ls]["val"][m]
            cells += [f"{r['overall']['ndcg@10']:.4f}", f"{r['ndcg10_by_quartile']['Q4 (most volatile)']:.4f}",
                      f(r["vs_bm25"]) if "vs_bm25" in r else "–",
                      f"{r['seed_std_ndcg10']:.4f}" if "seed_std_ndcg10" in r else "–"]
        md.append(f"| {m} | " + " | ".join(cells) + " |")

md.append("\n## E17/E18 on E11-A: vs r1_symctx [original] at the same N (skill units, positive = better)\n")
md.append("| Model | N | plain ES all | plain ES Q4 | fair ES all | fair ES Q4 |")
md.append("|---|---|---|---|---|---|")
for n in (10, 50, 100):
    st = Stage(stages, "A", n)
    for m in [m for m in st.methods if m.startswith("r4_")]:
        if m == "r1_symctx [original]":
            continue
        md.append(f"| {m} | {n} | " + " | ".join(fmt(cross_ci(st, m, st, "r1_symctx [original]", met, sub))
                                                for met in ("es", "es_fair") for sub in ("all", "Q4")) + " |")
# E18 criterion: each config vs the best herded baseline for that metric and subset (baseline at its own best N)
pj = json.loads((d / "pick.json").read_text())
bn = pj["baseline_best_n_on_A"]
STS = {n: Stage(stages, "A", n) for n in (10, 20, 30, 50, 100)}
best_b = {}
for met in ("es", "es_fair"):
    for sub in ("all", "Q4"):
        b = max([x for x in bn if x != "Random"], key=lambda x: STS[bn[x][met][sub]].skill(x, met, sub))
        best_b[(met, sub)] = (b, bn[b][met][sub])
md.append("\n## E18 criterion on E11-A: each r4 config vs the best herded baseline (own best N) per metric/subset\n")
md.append("Best baselines: " + "; ".join(f"{k[0]} {k[1]}: {v[0]} N={v[1]}" for k, v in best_b.items()) + "\n")
md.append("| Model | N | plain ES all | plain ES Q4 | fair ES Q4 | meets E18 |")
md.append("|---|---|---|---|---|---|")
for n in (10, 30, 50, 100):
    st = STS[n]
    for m in [m for m in st.methods if m.startswith("r4_")]:
        r = {k: cross_ci(st, m, STS[v[1]], v[0], k[0], k[1]) for k, v in best_b.items() if k != ("es_fair", "all")}
        ok = all(x["lo"] > 0 and x["same_side"] and all(y > 0 for y in x["seeds"]) for x in r.values())
        md.append(f"| {m} | {n} | {fmt(r[('es', 'all')])} | {fmt(r[('es', 'Q4')])} | {fmt(r[('es_fair', 'Q4')])} | {'yes' if ok else 'no'} |")
(d / "round4_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
