"""Round 4 confirmation on E11-B of the pick frozen in pick.json (written by r4_tables.py from E11-A only).

For the pick (model, N) and each baseline (BM25, Vol-match, PredVol-match, TS-RAG, Cross-RAG): paired bootstrap
CIs (1,000, rng 650) on plain ES, fair ES and CRPS, overall and Q4, against the baseline herded at the same N
and at its own A-best N for that metric and subset, with the per-seed skill differences.

python r4_confirm.py <out_dir> --pick pick.json --stages DIR ...  -> <out_dir>/round4_tables_B.md, confirm.json
"""
import argparse
import json
from pathlib import Path

from r4_common import BASES, METS, Stage, cross_ci, fmt

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--pick", required=True)
ap.add_argument("--stages", nargs="+", required=True)
ap.add_argument("--subset", default="B", help="B (round 4) or all (final test)")
ap.add_argument("--pool", default="esval", help="esval (round 4) or estest (final test)")
ap.add_argument("--name", default="round4_tables_B", help="output name stem")
cli = ap.parse_args()
out = Path(cli.out_dir).expanduser()
pj = json.loads(Path(cli.pick).expanduser().read_text())
m, n = pj["pick"]["model"], int(pj["pick"]["n"])
best = pj["baseline_best_n_on_A"]
ns = {n, 10} | {int(best[b][met][sub]) for b in BASES for met in METS for sub in ("all", "Q4")}
st = {k: Stage(cli.stages, cli.subset, k, cli.pool) for k in sorted(ns)}
s = st[n]
WHERE = "B" if cli.pool == "esval" else f"{cli.pool} {cli.subset}"
title = ("Round 4 confirmation on E11-B (4,000 held-out val queries" if cli.pool == "esval"
         else f"Final test, {cli.pool} pool, subset {cli.subset} ({len(s.q4)} test queries")
md = [f"# {title}, {int(s.q4.sum())} in Q4)\n",
      f"Pick frozen on A: **{m}, members herded from the top-{n}**. Skills against Climatology on {WHERE}; CIs paired "
      "bootstrap in skill units (positive = the pick is better); * = all 3 seeds on the same side.\n",
      f"\n## Skills on {WHERE}\n", "| Method | N | plain ES all | plain ES Q4 | fair ES all | fair ES Q4 | CRPS all | CRPS Q4 | Q4 cov80 | Q4 log rms ratio |",
      "|---" * 10 + "|"]
rows = [(m, n), ("Climatology", 10), ("Random", n)] + [(b, k) for b in BASES for k in sorted({n, 10})]
for meth, k in rows:
    t = st[k]
    q = t.fc.loc[(meth, "Q4")]
    md.append(f"| {meth} | {k} | " + " | ".join(f"{t.skill(meth, met, sub):+.4f}" for met in METS for sub in ("all", "Q4"))
              + f" | {q.cov80:.3f} | {q.log_rms_ratio:+.3f} |")
res = {}
for label, pick_n in (("same N", lambda b, met, sub: n), ("baseline at its A-best N", lambda b, met, sub: int(best[b][met][sub]))):
    md.append(f"\n## Pick vs baselines on {WHERE}, baseline at {label}\n")
    md.append("| Baseline | " + " | ".join(f"{METS[met]} {sub}" for met in METS for sub in ("all", "Q4")) + " |")
    md.append("|---" * 7 + "|")
    for b in BASES:
        cells = []
        for met in METS:
            for sub in ("all", "Q4"):
                k = pick_n(b, met, sub)
                r = cross_ci(s, m, st[k], b, met, sub)
                res[f"{label}|{b}|{met}|{sub}"] = {**r, "baseline_n": k}
                cells.append(fmt(r) + ("" if label == "same N" else f" (N={k})"))
        md.append(f"| {b} | " + " | ".join(cells) + " |")


def win(label, b, sub):
    p, f = res[f"{label}|{b}|es|{sub}"], res[f"{label}|{b}|es_fair|{sub}"]
    return p["lo"] > 0 and p["same_side"] and all(x > 0 for x in p["seeds"]) and f["hi"] >= 0


md.append(f"\n## Pre-registered success criterion on {WHERE}\n")
md.append("Beats all five baselines overall and Vol-match and PredVol-match on Q4: plain ES CI > 0 with all seeds "
          "above, and fair ES not significantly worse (CI upper end >= 0).\n")
md.append("| Comparison | " + " | ".join(f"{b} all" for b in BASES) + " | Vol-match Q4 | PredVol-match Q4 | met |")
md.append("|---" * (4 + len(BASES)) + "|")
verdict = {}
for label in ("same N", "baseline at its A-best N"):
    w = [win(label, b, "all") for b in BASES] + [win(label, "Vol-match", "Q4"), win(label, "PredVol-match", "Q4")]
    verdict[label] = all(w)
    md.append(f"| {label} | " + " | ".join("yes" if x else "no" for x in w) + f" | {'MET' if all(w) else 'NOT MET'} |")
(out / f"{cli.name}.md").write_text("\n".join(md) + "\n")
json.dump({"pick": pj["pick"], "results": res, "verdict": verdict}, open(out / ("confirm.json" if cli.name == "round4_tables_B" else f"{cli.name}.json"), "w"), indent=2)
print("\n".join(md))
