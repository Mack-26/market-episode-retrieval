"""Round 9 (E39): confirm the frozen val-A picks on es_pool_val2 (8,000 val queries), then write phase3_frozen.json.
No test pool is read anywhere here.

  python e39_val2.py spec <round9_dir>    -> e39/val2_spec.json (entries setlevel_r9.py val2 must score)
  python e39_val2.py tables <round9_dir>  -> e39/e39_*.csv, e39_tables.md, phase3_frozen.json

What is scored on val2 (settings frozen from val-A, per view):
  references: Random (closed form), Pool-herd, Flat and Calm priors, BM25, Vol-match, PredVol-match, Cross-RAG
  (plain top-10); TS-RAG has no val2 scores (they need the TS-RAG model, not run here);
  Vol-only best (raw and rescaled picks); the 3 best shape-aware E36 entries per view on val-A ('<base> +best*',
  bases with val2 scores, round-0 runs excluded); the best E37 entry (own view).
Finalists (at most 3), mechanically: slot 1 = best raw entry on val-A, slot 2 = best rescaled entry on val-A, slot 3 =
best raw shape-aware or learned entry on val-A if different from slot 1; each slot takes the first candidate in val-A
order whose difference to Pool-herd has the same sign on val2 as on val-B under both nES@10 and sES@10.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import paired_boot_cluster

mode, O = sys.argv[1], Path(sys.argv[2]).resolve()
E36, E39 = O / "e36", O / "e39"
E39.mkdir(parents=True, exist_ok=True)
R = Path.home() / "learned_retriever/runs"
VIEWS = ("raw", "resc")
POOL = "Pool-herd (query-blind)"
VOB = "Vol-only best"
REFS = ["BM25", "Vol-match", "PredVol-match", "Cross-RAG", "Flat-future prior", "Calm prior"]
VAL2_LEARNED = {"r4_symctx_orglv [original]": "round4/r4_symctx_orglv_original_s{}",
                "r6_std_law [original]": "round6/r6_std_law_original_s{}",
                "r3_ples_symctx [original]": "round3/r3_ples_symctx_original_s{}",
                "r2_es_top10 [original]": "round2/r2_es_top10_original_s{}",
                "r2_es [original]": "round2/r2_es_original_s{}", "r2_es_obs [original]": "round2/r2_es_obs_original_s{}"}
tun = json.loads((E36 / "e36_tuning.json").read_text())
summ = pd.read_csv(E36 / "r9_summary.csv")
src = json.loads((E36 / "r9_src.json").read_text())


def base_of(n):
    return re.sub(r" \+.*$", "", n)


def grid_of(tuned, view):
    """The val-A grid label behind a tuned entry in one view."""
    if tuned == VOB:
        return tun[VOB][view]["entry"]
    b = base_of(tuned)
    if tuned == "E37 best":
        return tun["E37 best"]["entry"]
    fam = tuned[len(b) + 2:-1]
    t = tun[b][view]
    e = t["best"] if fam == "best" else t[fam]["entry"]
    if e.endswith("*"):                       # +best* points at a family pick
        e = t[e[len(b) + 2:-1]]["entry"]
    return e


def seeded(label):
    """[label, col, kind, param] rows (one per seed) for a seed-averaged grid label or a plain method."""
    rows = [v for k, v in src.items() if re.sub(r" s\d+$", "", k) == label]
    if rows:
        return rows
    seeds = [k for k in src if k.startswith(label + " s")]
    return [[label, label, "top", None]] if not seeds else [[k, k, "top", None] for k in seeds]


if mode == "spec":
    plain = set(summ.method)
    learned_ok = set(VAL2_LEARNED) | {b for b in tun if b.startswith("r9_es")}
    A = summ.set_index(["view", "method"]).nES10_A
    pick = {}
    for vi, view in enumerate(VIEWS):
        cand = [n for n in plain if n.endswith("+best*") and summ[(summ.view == view) & (summ.method == n)].kind.iloc[0]
                == "shape-aware" and (base_of(n) in learned_ok or base_of(n) in ("BM25", "Cross-RAG"))]
        pick[view] = sorted(cand, key=lambda n: -A[(view, n)])[:3]
    tuned = {VOB: {v: grid_of(VOB, v) for v in VIEWS}}
    for view in VIEWS:
        for n in pick[view]:
            tuned[n] = {v: grid_of(n, v) for v in VIEWS}
    if "E37 best" in tun:
        b37 = tun["E37 best"]["entry"]
        own = tun["E37 best"]["view"]
        g = b37 if not b37.endswith("*") else grid_of(b37, own)
        tuned[f"E37 best ({b37})"] = {v: g for v in VIEWS}
    ent, need = {}, set()
    for n in REFS:
        ent[n] = [n, n, "top", None]
    for n, per in tuned.items():
        for v, g in per.items():
            for row in seeded(g):
                ent[row[0]] = row
                need.add(re.sub(r" s\d+$", "", row[1]))
    dirs = []
    for m in sorted(need):
        if m in VAL2_LEARNED:
            dirs += [str(R / VAL2_LEARNED[m].format(s)) for s in range(3)]
        elif m.startswith("r9_es"):
            dirs += [str(p) for p in sorted((O / "e37").glob(m.split(" [")[0] + "_original_s?"))]
    spec = {"learned_dirs": sorted(set(dirs)), "entries": list(ent.values()), "tuned": tuned, "top3_shape_aware": pick}
    (E39 / "val2_spec.json").write_text(json.dumps(spec, indent=1))
    print(json.dumps({k: spec[k] for k in ("tuned", "top3_shape_aware", "learned_dirs")}, indent=1))
    raise SystemExit(0)

# ---------- tables on val2 ----------
spec = json.loads((E39 / "val2_spec.json").read_text())
z = np.load(E39 / "curves/curves.npz")
info = json.loads((E39 / "curves/entries.json").read_text())
qm = pd.read_parquet(E39 / "curves/queries.parquet")
rnd, orc = z["rnd"], z["orc"]
gap = rnd - orc
scale = np.maximum(qm.rv.to_numpy(), info["floor"])[:, None, None]
Q = qm.Q.to_numpy()
day = qm.session_date.to_numpy()
lab_i = {l: i for i, l in enumerate(info["labels"])}


def es_of(label):
    ks = [i for l, i in lab_i.items() if re.sub(r" s\d+$", "", l) == label]
    assert ks, label
    return z["es"][ks].mean(0)


ES = {"Random": rnd, POOL: z["es"][lab_i[POOL]]}
for n in REFS:
    ES[n] = es_of(n)
for n, per in spec["tuned"].items():
    ES[n] = np.stack([es_of(per[v])[:, vi] for vi, v in enumerate(VIEWS)], 1)
nes = {n: (rnd - v) / gap for n, v in ES.items()}
ses = {n: (rnd - v) / scale for n, v in ES.items()}
rows, ci = [], []
for vi, view in enumerate(VIEWS):
    for n in ES:
        rows.append({"view": view, "method": n, "nES10": nes[n][:, vi, 9].mean(),
                     "nES10_ratio_sums": (rnd[:, vi, 9] - ES[n][:, vi, 9]).sum() / gap[:, vi, 9].sum(),
                     "sES10": ses[n][:, vi, 9].mean(), "nES10_Q1": nes[n][Q == 1, vi, 9].mean(),
                     "nES10_Q4": nes[n][Q == 4, vi, 9].mean(), "sES10_Q4": ses[n][Q == 4, vi, 9].mean()})
        for ref in (POOL, VOB):
            if n in (ref, "Random"):
                continue
            for sub, m in (("all", np.ones(len(Q), bool)), ("Q1", Q == 1), ("Q4", Q == 4)):
                for sc, f in (("nES", nes), ("sES", ses)):
                    mu, lo, hi = paired_boot_cluster(f[n][m, vi, 9] - f[ref][m, vi, 9], day[m], n_boot=2000, seed=650)
                    ci.append({"view": view, "method": n, "ref": ref, "subset": sub, "score": sc, "diff": mu, "lo": lo, "hi": hi})
S2 = pd.DataFrame(rows)
C2 = pd.DataFrame(ci)
S2.to_csv(E39 / "e39_summary.csv", index=False)
C2.to_csv(E39 / "e39_ci.csv", index=False)
CB = pd.read_csv(E36 / "r9_ci.csv")


def cival(C, view, n, ref, sc, sub="all"):
    r = C[(C.view == view) & (C.method == n) & (C.ref == ref) & (C.subset == sub) & (C.score == sc)]
    return r.iloc[0] if len(r) else None


def fmt(r):
    return "–" if r is None else f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"


def b_name(n):
    return re.sub(r"^E37 best \((.*)\)$", r"\1", n)


# sign check vs Pool-herd: val-B (r9_ci) vs val2
signs = {}
for n in spec["tuned"]:
    for view in VIEWS:
        ok = True
        for sc in ("nES", "sES"):
            rb, r2 = cival(CB, view, b_name(n), POOL, sc), cival(C2, view, n, POOL, sc)
            ok &= rb is not None and np.sign(rb["diff"]) == np.sign(r2["diff"])
        signs[(n, view)] = bool(ok)
A = pd.read_csv(E36 / "r9_summary.csv").set_index(["view", "method"])
final, used = [], set()
for slot, view, filt in (("best raw (val-A)", "raw", None), ("best rescaled (val-A)", "resc", None),
                         ("best raw shape-aware / learned (val-A)", "raw", "shape")):
    # an E37 model only counts in the view it was trained for
    cands = [n for n in spec["tuned"] if not n.startswith("E37 best") or tun["E37 best"]["view"] == view]
    if filt == "shape":
        cands = [n for n in cands if n != VOB]
    cands = sorted(cands, key=lambda n: -A.loc[(view, b_name(n)), "nES10_A"])
    for n in cands:
        if signs[(n, view)]:
            if (n, view) not in used and not (filt == "shape" and final and final[0]["entry"] == n):
                final.append({"slot": slot, "view": view, "entry": n, "A_nES10": float(A.loc[(view, b_name(n)), "nES10_A"]),
                              "grid_source": spec["tuned"][n][view]})
                used.add((n, view))
            break
md = [f"es_pool_val2: {len(qm)} queries, {len(np.unique(day))} dates, Q1 {int((Q == 1).sum())}, Q4 {int((Q == 4).sum())}. "
      "TS-RAG: no val2 scores (not run).\n"]
for vi, view in enumerate(VIEWS):
    md.append(f"\n### {view} view, val2, k = 10\n")
    md.append("| Method | nES@10 | ratio of sums | sES@10 | Q1 | Q4 | vs Pool-herd nES | vs Pool-herd sES | vs VOB nES | vs VOB sES "
              "| Q4 vs Pool-herd nES | Q4 vs Pool-herd sES | val-B vs Pool-herd nES / sES | sign held |")
    md.append("|---" * 14 + "|")
    for r in S2[S2.view == view].sort_values("nES10", ascending=False).itertuples():
        n = r.method
        vb = f"{fmt(cival(CB, view, b_name(n), POOL, 'nES'))} / {fmt(cival(CB, view, b_name(n), POOL, 'sES'))}" \
            if n in spec["tuned"] else ""
        md.append(f"| {n}{' (shape-blind, vol-scaled)' if n == POOL and view == 'resc' else ''} | {r.nES10:.3f} | "
                  f"{r.nES10_ratio_sums:.3f} | {r.sES10:.3f} | {r.nES10_Q1:.3f} | {r.nES10_Q4:.3f} | "
                  f"{fmt(cival(C2, view, n, POOL, 'nES'))} | {fmt(cival(C2, view, n, POOL, 'sES'))} | "
                  f"{fmt(cival(C2, view, n, VOB, 'nES'))} | {fmt(cival(C2, view, n, VOB, 'sES'))} | "
                  f"{fmt(cival(C2, view, n, POOL, 'nES', 'Q4'))} | {fmt(cival(C2, view, n, POOL, 'sES', 'Q4'))} | {vb} | "
                  f"{signs.get((n, view), '')} |")
md.append("\n### Finalists (mechanical rule)\n")
for f in final:
    md.append(f"- {f['slot']}: {f['entry']} ({f['view']}; val-A nES@10 {f['A_nES10']:.3f}; source {f['grid_source']})")
(E39 / "e39_tables.md").write_text("\n".join(md) + "\n")

frozen = {
    "phase": 3, "frozen_on": "val-A tuning, val-B claims, es_pool_val2 sign check; no test pool read",
    "finalists": final,
    "references": {"Random": "closed form", "Pool-herd": "herd 10 of the whole pool (query-blind; in the rescaled view "
                   "shape-blind, vol-scaled)", "Vol-only best": spec["tuned"][VOB], "Flat-future prior": "top-10 by -rms(y_c)",
                   "BM25": "top-10", "TS-RAG (price)": "top-10", "Cross-RAG": "top-10"},
    "metric": {"ES": "energy score of the equal-weight law of the first k picks' futures vs the realised 12-step path",
               "views": {"raw": "y_c", "resc": "y_c * exp(ls_predvol_q - ls_predvol_c)"},
               "nES@k": "(Rand - M) / (Rand - Oracle), Rand closed form, Oracle greedy y-aware; mean and ratio of sums",
               "sES@k": "(Rand - M) / max(rv_q, train p10 of rv)", "k": list(range(1, 11)), "headline": "k = 10",
               "ci": "paired cluster bootstrap over session dates, 2,000 resamples, seed 650"},
    "label_sets": {"original": "stored", "scalefree": "stored", "L-pq": "e35_labels.py", "L-mg9": "e35_labels.py",
                   "L-mgPH": "e38_labels.py"},
    "tuned_parameters": {"tuned_entries": spec["tuned"], "e36_tuning": str(E36 / "e36_tuning.json"),
                         "val_split": "session dates shuffled with np.random.default_rng(8); first half val-A"},
    "learned_runs": spec["learned_dirs"],
    "not_eligible": "round-0 runs (all / volq / volonly; early-stopped on val)",
}
(O / "phase3_frozen.json").write_text(json.dumps(frozen, indent=1, default=str))
print("\n".join(md))
