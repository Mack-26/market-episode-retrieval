"""Final round (E19): val and test nDCG@10 tables for the frozen finalists, from the evaluate.py outputs.

Reads <final>/ndcg_h10 (plain lists: baselines, r1_prior on both label sets, the pick unherded) and
<final>/ndcg_h50 (every method herded from its top-50, the pick as delivered). The pick at N=50 is also compared
with the plain (unherded) baselines, using the per-query files of both folders (seed-averaged, paired CI =
mean +- 1.96 SE over queries, as in evaluate.py).

python make_final_tables.py <final_dir>  -> <final_dir>/final_ndcg_tables.md, final_ndcg.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

F = Path(sys.argv[1]).expanduser()
QS = ["Q1 (calmest)", "Q2", "Q3", "Q4 (most volatile)"]
PICK = "r4_symctx_orglv [original]"
ROWS = ["Random", "BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match", "Flat-future prior",
        "Hub-shape prior", "r1_prior [original]", "r1_prior [scalefree]", PICK]
BASES = {"Random": "Random", "BM25": "BM25", "TS-RAG": "TS-RAG (price)", "Cross-RAG": "Cross-RAG"}


def per_query(d, lab):
    p = pd.read_csv(d / f"per_query_{lab}.csv", usecols=["query_id", "query_split", "vol_quartile", "method", "ndcg@10"])
    p["model"] = np.where(p.method.str.contains(r"\] s\d+$"), p.method.str.rsplit(" ", n=1).str[0], p.method)
    w = p.groupby(["query_split", "query_id", "model"])["ndcg@10"].mean().unstack()
    q = p.drop_duplicates("query_id").set_index("query_id").vol_quartile
    return w, q


def ci(d):
    d = d.dropna()
    return {"diff": float(d.mean()), "lo": float(d.mean() - 1.96 * d.sem()), "hi": float(d.mean() + 1.96 * d.sem())}


def f(r):
    return f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"


out, md = {}, ["# Final nDCG@10 tables (val and test, official pools)\n",
               "Learned models: mean of 3 seeds; CIs paired over queries (mean +- 1.96 SE). N=10 = plain top-10; "
               "N=50 = the 10 herded from the top-50 first. 'vs X' columns compare with the plain (N=10) X, except "
               "the 'herded' rows, which also show the comparison with X herded at N=50.\n"]
for lab in ("original", "scalefree"):
    w10, quart = per_query(F / "ndcg_h10", lab)
    w50, _ = per_query(F / "ndcg_h50", lab)
    for split in ("val", "test"):
        a, b = w10.loc[split], w50.loc[split]
        assert (a.index == b.index).all()
        q = quart.reindex(a.index)
        q4 = (q == QS[-1]).to_numpy()
        md.append(f"\n## {lab} labels, {split} ({len(a)} queries, {int(q4.sum())} in Q4)\n")
        md.append("| Method | N | All | Q1 | Q2 | Q3 | Q4 | " + " | ".join(f"vs {k} | Q4 vs {k}" for k in BASES) + " |")
        md.append("|---" * (7 + 2 * len(BASES)) + "|")
        res = {}
        items = [(m, 10, a) for m in ROWS if m in a] + [(PICK, 50, b), ("BM25", 50, b), ("TS-RAG (price)", 50, b),
                                                          ("Cross-RAG", 50, b), ("Vol-match", 50, b)]
        for m, n, w in items:
            r = {"all": float(w[m].mean()), **{qq: float(w[m][(q == qq).to_numpy()].mean()) for qq in QS}}
            cells = []
            for k, bm in BASES.items():
                if bm == m and n == 10:
                    cells += ["–", "–"]
                    continue
                d = w[m] - a[bm]
                r[f"vs_{k}"], r[f"vs_{k}_q4"] = ci(d), ci(d[q4])
                cells += [f(r[f"vs_{k}"]), f(r[f"vs_{k}_q4"])]
                if n == 50 and k != "Random":
                    d2 = w[m] - b[bm]
                    r[f"vs_{k}_h50"], r[f"vs_{k}_h50_q4"] = ci(d2), ci(d2[q4])
            res[f"{m}|{n}"] = r
            md.append(f"| {m} | {n} | {r['all']:.4f} | " + " | ".join(f"{r[qq]:.4f}" for qq in QS) + " | "
                      + " | ".join(cells) + " |")
        r = res[f"{PICK}|50"]
        md.append(f"\nPick at N=50 vs baselines herded at N=50 ({split}, {lab}): "
                  + "; ".join(f"{k} {f(r[f'vs_{k}_h50'])} (Q4 {f(r[f'vs_{k}_h50_q4'])})" for k in BASES if k != "Random")
                  + f"; Vol-match {f(ci(b[PICK] - b['Vol-match']))}.")
        # seed sd of the learned models on this split
        for m in ("r1_prior [original]", "r1_prior [scalefree]", PICK):
            for n, d in ((10, F / "ndcg_h10"), (50, F / "ndcg_h50")):
                s = json.loads((d / "summary.json").read_text())[lab][split].get(m, {})
                if "seed_std_ndcg10" in s:
                    res[f"{m}|{n}"]["seed_sd"] = s["seed_std_ndcg10"]
        out[f"{lab}|{split}"] = res
(F / "final_ndcg.json").write_text(json.dumps(out, indent=2))
(F / "final_ndcg_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
