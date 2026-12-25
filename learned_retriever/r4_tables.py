"""Round 4 tables on E11-A and the pre-registered pick (selection only; nothing from E11-B is read).

Reads forecast_eval outputs (forecast_esval_A_h<N>*) from the stage folders and the evaluate.py outputs of the
official val pool for each herd N (<ndcg_root>/h<N>/summary.json, per_query_*.csv). Writes
<out>/round4_tables_A.md and <out>/pick.json.

Pick rule (round-4 plan, frozen before B): among the learned observation-only configs (model, N), the highest
Q4 plain ES skill on A such that
  1. its overall plain ES skill >= the best herded baseline's (each baseline at its own best N on A),
  2. its herded list keeps official-pool original nDCG@10 above BM25, TS-RAG and Cross-RAG with CI > 0, both
     against the baselines herded at the same N and against the plain (unherded) baselines,
  3. its scale-free nDCG@10 is not significantly below BM25 (same two comparisons).
A baseline's "own best N" is chosen per metric and subset (the strongest version of the baseline each time).

python r4_tables.py <out_dir> --stages DIR ... --ndcg-root DIR [--ns 10 20 30 50 100]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from r4_common import BASES, METS, Stage, cross_ci, fmt, ndcg_ci, ndcg_rows

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--stages", nargs="+", required=True)
ap.add_argument("--ndcg-root", required=True)
ap.add_argument("--ns", nargs="*", type=int, default=[10, 20, 30, 50, 100])
cli = ap.parse_args()
out = Path(cli.out_dir).expanduser()
NS = cli.ns
st = {n: Stage(cli.stages, "A", n) for n in NS}
nd = {}
for n in NS:
    d = Path(cli.ndcg_root).expanduser() / f"h{n}"
    if (d / "summary.json").exists():
        nd[n] = ndcg_rows(d)
learned = [m for m in st[10].methods if m.endswith("]")]
fixed = ["Climatology", "Random"] + [b for b in BASES if b in st[10].methods]
md = ["# Round 4 tables, E11-A (4,000 val queries; selection half)\n",
      "Every number is read from forecast_eval.py / evaluate.py outputs. Skills are against Climatology on A. "
      "Learned models: per-query metric averaged over 3 seeds; CIs are paired bootstrap (1,000, rng 650) in skill "
      "units, positive = better; * = all 3 seeds on the same side. N = members herded from the top-N "
      "(N = 10: plain top-10).\n"]


def has(m, n):
    return n in st and (m, "all") in st[n].fc.index


# ---- E16: skill by N
for met in METS:
    md.append(f"\n## {METS[met]} skill by herd N (all / Q4)\n")
    md.append("| Method | " + " | ".join(f"N={n}" for n in NS) + " | best N (all) | best N (Q4) |")
    md.append("|---" * (3 + len(NS)) + "|")
    for m in fixed + learned:
        cells, ba, bq = [], {}, {}
        for n in NS:
            if has(m, n):
                a, q = st[n].skill(m, met, "all"), st[n].skill(m, met, "Q4")
                ba[n], bq[n] = a, q
                cells.append(f"{a:+.4f} / {q:+.4f}")
            else:
                cells.append("–")
        bn = lambda d: max(d, key=d.get) if d else "–"
        md.append(f"| {m} | " + " | ".join(cells) + f" | {bn(ba)} | {bn(bq)} |")

md.append("\n## Q4 calibration by herd N: cov80 (target 0.663) / log(member rms / actual rms) (target 0)\n")
md.append("| Method | " + " | ".join(f"N={n}" for n in NS) + " |")
md.append("|---" * (1 + len(NS)) + "|")
for m in fixed + learned:
    cells = []
    for n in NS:
        if has(m, n):
            r = st[n].fc.loc[(m, "Q4")]
            cells.append(f"{r.cov80:.3f} / {r.log_rms_ratio:+.3f}")
        else:
            cells.append("–")
    md.append(f"| {m} | " + " | ".join(cells) + " |")

# best N of each baseline, per metric and subset
best_n = {b: {met: {sub: max([n for n in NS if has(b, n)], key=lambda n: st[n].skill(b, met, sub))
                    for sub in ("all", "Q4")} for met in METS} for b in BASES + ["Random"] if has(b, 10)}

# ---- E16 hypothesis: herding at the best N (by overall plain ES) vs N = 10
md.append("\n## E16: herding at the best N (picked on overall plain ES) vs the plain top-10, same method\n")
md.append("| Method | best N | plain ES all | plain ES Q4 | fair ES all | fair ES Q4 |")
md.append("|---|---|---|---|---|---|")
e16 = {}
for m in BASES + ["r1_symctx [original]"]:
    if not has(m, 10):
        continue
    n = max([n for n in NS if has(m, n)], key=lambda n: st[n].skill(m, "es", "all"))
    r = {(met, sub): cross_ci(st[n], m, st[10], m, met, sub) for met in ("es", "es_fair") for sub in ("all", "Q4")}
    e16[m] = {"best_n": n, **{f"{a}_{b}": v for (a, b), v in r.items()}}
    md.append(f"| {m} | {n} | " + " | ".join(fmt(r[(met, sub)]) for met in ("es", "es_fair") for sub in ("all", "Q4")) + " |")
ok_b = [b for b in BASES if b in e16 and all(e16[b][f"es{x}_all"]["lo"] > 0 for x in ("", "_fair"))]
sym = e16.get("r1_symctx [original]")
md.append(f"\nBaselines whose herded version beats N=10 with CI > 0 on plain and fair overall ES: {len(ok_b)} of "
          f"{len([b for b in BASES if b in e16])} ({', '.join(ok_b)}); r1_symctx [original]: "
          f"{'yes' if sym and sym['es_all']['lo'] > 0 and sym['es_fair_all']['lo'] > 0 else 'no'}.\n")

# ---- learned configs against herded baselines
md.append("\n## Learned models vs baselines: same N, and each baseline at its own best N (A)\n")
md.append("Columns: Q4 plain ES vs Vol-match (same N) | Q4 fair ES vs Vol-match (same N) | overall plain ES vs best "
          "baseline at its own best N | Q4 plain ES vs Vol-match at its best N | Q4 fair ES vs Vol-match at its best N.\n")
md.append("| Model | N | Q4 plain skill | Q4 fair skill | Q4 cov80 | Q4 log rms ratio | Q4 plain vs VM (N) | Q4 fair vs VM (N) "
          "| all plain vs best base | Q4 plain vs VM best | Q4 fair vs VM best |")
md.append("|---" * 11 + "|")
top_base_all = max(BASES, key=lambda b: st[best_n[b]["es"]["all"]].skill(b, "es", "all")) if best_n else None
configs = []
for m in learned:
    for n in NS:
        if not has(m, n):
            continue
        s = st[n]
        r = s.fc.loc[(m, "Q4")]
        vm_same = {met: cross_ci(s, m, s, "Vol-match", met, "Q4") for met in ("es", "es_fair")}
        bb = best_n[top_base_all]["es"]["all"]
        vs_best = cross_ci(s, m, st[bb], top_base_all, "es", "all")
        vm_best = {met: cross_ci(s, m, st[best_n["Vol-match"][met]["Q4"]], "Vol-match", met, "Q4") for met in ("es", "es_fair")}
        configs.append({"model": m, "n": n, "q4_es": float(r.es_skill), "all_es": s.skill(m, "es", "all"),
                        "q4_es_fair": float(r.es_fair_skill), "vs_best_base_all": vs_best})
        md.append(f"| {m} | {n} | {r.es_skill:+.4f} | {r.es_fair_skill:+.4f} | {r.cov80:.3f} | {r.log_rms_ratio:+.3f} | "
                  f"{fmt(vm_same['es'])} | {fmt(vm_same['es_fair'])} | {fmt(vs_best)} | {fmt(vm_best['es'])} | {fmt(vm_best['es_fair'])} |")
md.append(f"\nBest baseline on overall plain ES (at its own best N): {top_base_all} at N={best_n[top_base_all]['es']['all']}, "
          f"skill {st[best_n[top_base_all]['es']['all']].skill(top_base_all, 'es', 'all'):+.4f}.\n")

# ---- official-pool nDCG@10 of the herded lists
if nd:
    md.append("\n## Official val pool nDCG@10 of the herded lists (evaluate.py --herd N)\n")
    md.append("vs X (N) = against X herded at the same N; vs X (plain) = against the unherded X.\n")
    md.append("| Model | N | orig | orig vs BM25 (N) | orig vs BM25 (plain) | vs TS-RAG (plain) | vs Cross-RAG (plain) | sf | sf vs BM25 (N) | sf vs BM25 (plain) |")
    md.append("|---" * 10 + "|")


def ndcg_check(m, n):
    """Constraints 2 and 3 for config (m, n); returns (ok, cells)."""
    if n not in nd or 10 not in nd:
        return False, None
    summ, pq = nd[n]
    _, pq10 = nd[10]
    lab = m.rsplit("[", 1)[1].rstrip("]")
    if m not in summ["original"]["val"] or m not in pq["original"]:
        return False, None
    ok, cells = True, {}
    for ls in ("original", "scalefree"):
        res = summ[ls]["val"][m]
        cells[f"{ls}_ndcg"] = res["overall"]["ndcg@10"]
        cells[f"{ls}_vs_bm25_N"] = res["vs_bm25"]
        cells[f"{ls}_vs_bm25_plain"] = ndcg_ci(pq[ls], m, pq10[ls], "BM25")
        if ls == "original":
            for b, key in (("TS-RAG (price)", "tsrag"), ("Cross-RAG", "crossrag")):
                cells[f"vs_{key}_N"] = res[f"vs_{key}"]
                cells[f"vs_{key}_plain"] = ndcg_ci(pq[ls], m, pq10[ls], b)
            ok &= all(cells[k]["ci_low"] > 0 for k in ("original_vs_bm25_N", "original_vs_bm25_plain", "vs_tsrag_N",
                                                         "vs_tsrag_plain", "vs_crossrag_N", "vs_crossrag_plain"))
        else:
            ok &= all(cells[k]["ci_high"] >= 0 for k in ("scalefree_vs_bm25_N", "scalefree_vs_bm25_plain"))
    return bool(ok), cells


f2 = lambda p: f"{p['diff']:+.4f} [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]"
best_base_all = st[best_n[top_base_all]["es"]["all"]].skill(top_base_all, "es", "all")
for c in configs:
    c["ndcg_ok"], c["ndcg"] = ndcg_check(c["model"], c["n"])
    c["es_ok"] = c["all_es"] >= best_base_all
    if c["ndcg"]:
        x = c["ndcg"]
        md.append(f"| {c['model']} | {c['n']} | {x['original_ndcg']:.4f} | {f2(x['original_vs_bm25_N'])} | "
                  f"{f2(x['original_vs_bm25_plain'])} | {f2(x['vs_tsrag_plain'])} | {f2(x['vs_crossrag_plain'])} | "
                  f"{x['scalefree_ndcg']:.4f} | {f2(x['scalefree_vs_bm25_N'])} | {f2(x['scalefree_vs_bm25_plain'])} |")

# ---- the pick
md.append("\n## Pre-registered pick on E11-A\n")
md.append("| Model | N | Q4 plain skill | all plain skill | >= best base all | nDCG ok |")
md.append("|---|---|---|---|---|---|")
for c in sorted(configs, key=lambda c: -c["q4_es"])[:25]:
    md.append(f"| {c['model']} | {c['n']} | {c['q4_es']:+.4f} | {c['all_es']:+.4f} | {c['es_ok']} | {c['ndcg_ok']} |")
elig = [c for c in configs if c["es_ok"] and c["ndcg_ok"]]
pick = max(elig, key=lambda c: c["q4_es"]) if elig else None
md.append(f"\n(top 25 configs by Q4 plain ES skill shown; {len(configs)} configs in all, {len(elig)} eligible)\n")
if pick:
    md.append(f"**Pick: {pick['model']} with members herded from the top-{pick['n']}** (A: Q4 plain ES skill "
              f"{pick['q4_es']:+.4f}, overall {pick['all_es']:+.4f}; best baseline overall {best_base_all:+.4f}).\n")
else:
    md.append("**No config meets the constraints; no pick.**\n")
(out / "round4_tables_A.md").write_text("\n".join(md) + "\n")
json.dump({"pick": None if not pick else {"model": pick["model"], "n": pick["n"], "A_q4_es_skill": pick["q4_es"],
                                          "A_all_es_skill": pick["all_es"]},
           "baseline_best_n_on_A": best_n, "best_baseline_all": {"method": top_base_all, "skill": best_base_all},
           "e16": {m: {"best_n": v["best_n"]} for m, v in e16.items()}},
          open(out / "pick.json", "w"), indent=2, default=int)
print("\n".join(md))
