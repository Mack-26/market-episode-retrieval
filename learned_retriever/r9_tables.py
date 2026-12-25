"""Round 9 (E36 / E37): tables over the E34 + E36 (+ E37) set-level curves. Val only.

val-A / val-B as in e34_tables.py (session dates shuffled with rng 8, first half A). Every selector is tuned per
view on val-A (mean nES@10): for each base and family (herd N, mmr lambda, wr n0, ws tau, wk tau) the best
parameter in that view gives '<base> +<fam>*'; '<base> +best*' is the best family on A in that view.
'Vol-only best' (per view) is the best val-A grid entry among the vol-only sets: Vol-match / PredVol-match with
herd, mmr or wr, and the three vol kernels (wk). E37 models are tuned in their own view only (r9_es_resc: rescaled,
the others raw). Learned runs: per-query ES averaged over seeds.
Every number in the tables is val-B. CIs: paired, cluster bootstrap over session dates (2,000 resamples).

python r9_tables.py <e34_dir> <e36_dir> <e37_curves_dir or -> <out_dir>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import paired_boot_cluster
from setlevel import PRIORS

e34, e36, e37, out = (Path(a) for a in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
VIEWS = ("raw", "resc")
POOL = "Pool-herd (query-blind)"
VOB = "Vol-only best"


def load(d):
    z = np.load(d / "curves.npz")
    info = json.loads((d / "entries.json").read_text())
    return z, info, pd.read_parquet(d / "queries.parquet")


parts = [load(e34), load(e36)]
if e37.name != "-" and (e37 / "curves.npz").exists():
    parts.append(load(e37))
qm = parts[0][2]
for z, info, q in parts[1:]:
    assert (q.query_id.to_numpy() == qm.query_id.to_numpy()).all()
    assert np.allclose(z["rnd"], parts[0][0]["rnd"]) and np.allclose(z["orc"], parts[0][0]["orc"])
    # the Pool-herd slot of every part must agree with E34's
    assert np.allclose(z["es"][-1], parts[0][0]["es"][-1])
rnd, orc = parts[0][0]["rnd"], parts[0][0]["orc"]
floor = parts[0][1]["floor"]
labels, arrs, src = [], [], {}
for i, (z, info, _) in enumerate(parts):
    for j, l in enumerate(info["labels"]):
        if i > 0 and l == POOL:
            continue
        labels.append(l)
        arrs.append(z["es"][j])
        if j < len(info["entries"]):
            src[l] = info["entries"][j]          # [label, col, kind, param]
base_name = [re.sub(r" s\d+$", "", l) for l in labels]
names = list(dict.fromkeys(base_name))
idx = {}
for i, b in enumerate(base_name):
    idx.setdefault(b, []).append(i)
ES = {n: np.mean([arrs[i] for i in idx[n]], 0) for n in names}
nseed = {n: len(idx[n]) for n in names}
gap = rnd - orc
scale = np.maximum(qm.rv.to_numpy(), floor)[:, None, None]
ES["Random"] = rnd
nseed["Random"] = 1


def nes(n):
    return (rnd - ES[n]) / gap


def ses(n):
    return (rnd - ES[n]) / scale


dates = np.sort(qm.session_date.unique())
perm = np.random.default_rng(8).permutation(dates)
inA = qm.session_date.isin(set(perm[: len(perm) // 2])).to_numpy()
inB = ~inA
day = qm.session_date.to_numpy()
Q = qm.Q.to_numpy()
A10 = {n: nes(n)[inA, :, 9].mean(0) for n in ES}     # (view,) val-A mean nES@10

FAM = re.compile(r"^(.*) \+(herd|mmr|wr|ws|wk)([\d.]+|nat)$")
grid = {}
for n in names:
    m = FAM.match(n)
    if m:
        grid.setdefault((m.group(1), m.group(2)), []).append((m.group(3), n))
E37_BASES = [n for n in names if n.startswith("r9_es") and not FAM.match(n)]
OWN = {b: (1 if "resc" in b else 0) for b in E37_BASES}
VOL_BASES = {"Vol-match", "PredVol-match", "PredVol kernel", "PredVol(volfc) kernel", "Vol-match kernel"}
BLIND = set(PRIORS) | {"r1_prior [original]", "r1_prior [scalefree]", POOL, "Random"}
ROUND0 = re.compile(r"^(all|volq|volonly) \[")


def compose(srcs, name, ns=None):
    """A tuned entry: view v taken from srcs[v]."""
    ES[name] = np.stack([ES[srcs[v]][:, v] for v in range(2)], 1)
    nseed[name] = ns or nseed[srcs[0]]
    A10[name] = nes(name)[inA, :, 9].mean(0)


tun = {}
for (b, fam), lst in sorted(grid.items()):
    views = [OWN[b]] if b in OWN else [0, 1]
    pick = []
    for v in range(2):
        vv = v if v in views else views[0]
        best = max(lst, key=lambda t: A10[t[1]][vv])
        pick.append(best[1])
        if v in views:
            tun.setdefault(b, {}).setdefault(VIEWS[v], {})[fam] = {
                "param": best[0], "entry": best[1], "A_nES10": float(A10[best[1]][vv]),
                "grid_A": {p: round(float(A10[e][vv]), 4) for p, e in lst}}
    compose(pick, f"{b} +{fam}*")
for b in sorted({b for b, _ in grid}):
    fams = [f for (bb, f) in grid if bb == b]
    pick = []
    for v in range(2):
        vv = v if b not in OWN else OWN[b]
        cand = [f"{b} +{f}*" for f in fams] + ([b] if b in ES else [])
        pick.append(max(cand, key=lambda n: A10[n][vv]))
        if b not in OWN or v == OWN[b]:
            tun[b][VIEWS[v]]["best"] = pick[-1]
    compose(pick, f"{b} +best*")
# vol-only best: best single val-A grid entry of a vol-only set, per view
vol_grid = [n for (b, f), lst in grid.items() if b in VOL_BASES and f in ("herd", "mmr", "wr", "wk") for _, n in lst]
vpick = [max(vol_grid, key=lambda n: A10[n][v]) for v in range(2)]
compose(vpick, VOB)
tun[VOB] = {VIEWS[v]: {"entry": vpick[v], "A_nES10": float(A10[vpick[v]][v])} for v in range(2)}
# best E37 entry in its own view (A)
e37_cands = [n for b in E37_BASES for n in ([b] if b in ES else []) + [f"{b} +herd*", f"{b} +ws*"] if n in ES]
if e37_cands:
    own = lambda n: OWN[re.sub(r" \+.*$", "", n)]
    best37 = max(e37_cands, key=lambda n: A10[n][own(n)])
    tun["E37 best"] = {"entry": best37, "view": VIEWS[own(best37)], "A_nES10": float(A10[best37][own(best37)])}
(out / "e36_tuning.json").write_text(json.dumps(tun, indent=1, default=str))
# for E39: grid label (with seed suffix) -> [label, col, kind, param]
(out / "r9_src.json").write_text(json.dumps(src, indent=0))


def kind(n):
    b = re.sub(r" \+.*$", "", n)
    if n in BLIND:
        return "blind"
    if b in VOL_BASES or n == VOB:
        return "vol-only"
    if b in E37_BASES:
        return "E37"
    if ROUND0.match(b):
        return "round0 (val-stopped)"
    return "shape-aware"


tuned = [n for n in ES if n.endswith("*") or n == VOB]
plain = [n for n in names if not FAM.match(n)] + ["Random"]
main = list(dict.fromkeys(plain + tuned))
rows, ci_rows = [], []
for v, view in enumerate(VIEWS):
    for n in main:
        x, s = nes(n)[inB, v, 9], ses(n)[inB, v, 9]
        rows.append({"view": view, "method": n, "kind": kind(n), "seeds": nseed[n], "nES10": x.mean(),
                     "nES10_median": np.median(x),
                     "nES10_ratio_sums": (rnd[inB, v, 9] - ES[n][inB, v, 9]).sum() / gap[inB, v, 9].sum(),
                     "sES10": s.mean(), "nES10_Q1": nes(n)[inB & (Q == 1), v, 9].mean(),
                     "nES10_Q4": nes(n)[inB & (Q == 4), v, 9].mean(), "sES10_Q1": ses(n)[inB & (Q == 1), v, 9].mean(),
                     "sES10_Q4": ses(n)[inB & (Q == 4), v, 9].mean(), "nES10_A": A10[n][v]})
        if n in ("Random",) or kind(n) == "blind" and n != POOL:
            continue
        for ref in (POOL, VOB):
            if n == ref:
                continue
            for sub, mask in (("all", inB), ("Q1", inB & (Q == 1)), ("Q4", inB & (Q == 4))):
                for sc, f in (("nES", nes), ("sES", ses)):
                    dd = f(n)[mask, v, 9] - f(ref)[mask, v, 9]
                    mu, lo, hi = paired_boot_cluster(dd, day[mask], n_boot=2000, seed=650)
                    ci_rows.append({"view": view, "method": n, "ref": ref, "subset": sub, "score": sc,
                                    "diff": mu, "lo": lo, "hi": hi})
summ = pd.DataFrame(rows)
ci = pd.DataFrame(ci_rows)
summ.to_csv(out / "r9_summary.csv", index=False)
ci.to_csv(out / "r9_ci.csv", index=False)
pq = []
for v, view in enumerate(VIEWS):
    for n in main:
        pq.append(pd.DataFrame({"query_id": qm.query_id, "view": view, "method": n, "valB": inB,
                                "nES10": nes(n)[:, v, 9], "sES10": ses(n)[:, v, 9]}))
pd.concat(pq).to_parquet(out / "method_es10_r9.parquet", index=False)
# k curves (val-B) of the tuned entries and references
cur = []
for v, view in enumerate(VIEWS):
    for n in main:
        cur.append({"view": view, "method": n, **{f"k{k}": nes(n)[inB, v, k - 1].mean() for k in range(1, 11)}})
pd.DataFrame(cur).to_csv(out / "r9_curve.csv", index=False)


# ---------- markdown ----------
def c(view, n, ref, sub="all", sc="nES"):
    r = ci[(ci.view == view) & (ci.method == n) & (ci.ref == ref) & (ci.subset == sub) & (ci.score == sc)]
    if not len(r):
        return "–"
    r = r.iloc[0]
    return f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"


md = [f"val-A {inA.sum()} queries; val-B {inB.sum()} queries ({len(dates) - len(dates) // 2} dates), "
      f"Q1 {int((inB & (Q == 1)).sum())}, Q4 {int((inB & (Q == 4)).sum())}.\n"]
md.append("### Tuning on val-A (mean nES@10), per view\n")
md.append("| Base | view | herd N | mmr lambda | wr n0 | ws tau | wk tau | best family (A nES@10) |")
md.append("|---" * 8 + "|")
for b in sorted(tun):
    if b in (VOB, "E37 best"):
        continue
    for view in VIEWS:
        t = tun[b].get(view)
        if not t:
            continue
        cell = lambda f: f"{t[f]['param']} ({t[f]['A_nES10']:.3f})" if f in t else ""
        md.append(f"| {b} | {view} | {cell('herd')} | {cell('mmr')} | {cell('wr')} | {cell('ws')} | {cell('wk')} | "
                  f"{t['best'].replace(b, '').strip() or 'plain'} ({A10[t['best']][VIEWS.index(view)]:.3f}) |")
md.append(f"\n**Vol-only best:** raw = {vpick[0]} (A {A10[vpick[0]][0]:.3f}); resc = {vpick[1]} (A {A10[vpick[1]][1]:.3f}).")
if "E37 best" in tun:
    md.append(f"**E37 best (own view, A):** {tun['E37 best']['entry']} ({tun['E37 best']['view']}, A {tun['E37 best']['A_nES10']:.3f}).")
for view in VIEWS:
    s = summ[summ.view == view].sort_values("nES10", ascending=False)
    md.append(f"\n### {view} view, val-B, k = 10 (top 25 by nES@10 + references)\n")
    md.append("| # | Method | kind | nES@10 | ratio of sums | sES@10 | Q1 nES | Q4 nES | Q4 sES | vs Pool-herd nES | vs Pool-herd sES "
              "| vs Vol-only best nES | vs Vol-only best sES | Q4 vs VOB nES | Q4 vs VOB sES |")
    md.append("|---" * 16 + "|")
    keep = set(s.method[:25]) | {"Random", POOL, VOB, "BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match",
                                 *PRIORS} | {n for n in s.method if kind(n) == "E37" and n.endswith("*")}
    for i, r in enumerate(s.itertuples(), 1):
        if r.method not in keep:
            continue
        nm = r.method + (" (shape-blind, vol-scaled)" if r.method == POOL and view == "resc" else "")
        md.append(f"| {i} | {nm} | {r.kind} | {r.nES10:.3f} | {r.nES10_ratio_sums:.3f} | {r.sES10:.3f} | {r.nES10_Q1:.3f} | "
                  f"{r.nES10_Q4:.3f} | {r.sES10_Q4:.3f} | {c(view, r.method, POOL)} | {c(view, r.method, POOL, sc='sES')} | "
                  f"{c(view, r.method, VOB)} | {c(view, r.method, VOB, sc='sES')} | {c(view, r.method, VOB, 'Q4')} | "
                  f"{c(view, r.method, VOB, 'Q4', 'sES')} |")


def passes(n, view, ref, sub):
    r1 = ci[(ci.view == view) & (ci.method == n) & (ci.ref == ref) & (ci.subset == sub) & (ci.score == "nES")]
    r2 = ci[(ci.view == view) & (ci.method == n) & (ci.ref == ref) & (ci.subset == sub) & (ci.score == "sES")]
    return len(r1) and r1.lo.iloc[0] > 0 and r2.lo.iloc[0] > 0, r1, r2


pre = {}
md.append("\n### Pre-registered checks (val-B, k = 10; candidates = plain rankings and val-A-tuned entries)\n")
shape = [n for n in main if kind(n) in ("shape-aware", "E37", "round0 (val-stopped)")]
for view, sub in (("raw", "all"), ("resc", "all"), ("raw", "Q4")):
    w = []
    for n in shape:
        ok, r1, r2 = passes(n, view, VOB, sub)
        if ok:
            w.append(f"{n} ({r1['diff'].iloc[0]:+.3f} / {r2['diff'].iloc[0]:+.3f})")
    pre[f"c_{view}_{sub}"] = w
    md.append(f"- (c) {view} {sub}: shape-aware entries above Vol-only best with CI > 0 under both nES and sES: "
              f"{'YES' if w else 'NO'}" + (f" ({len(w)}): " + "; ".join(w) if w else ""))
for view in VIEWS:
    ok, r1, r2 = passes(VOB, view, POOL, "all")
    pre[f"d_{view}"] = bool(ok)
    md.append(f"- (d) {view}: Vol-only best vs Pool-herd: nES {c(view, VOB, POOL)}, sES {c(view, VOB, POOL, sc='sES')} -> "
              f"{'YES' if ok else 'NO'}")
if "E37 best" in tun:
    b37, v37 = tun["E37 best"]["entry"], tun["E37 best"]["view"]
    ok1, _, _ = passes(b37, v37, VOB, "all")
    ok2, _, _ = passes(b37, v37, POOL, "all")
    pre["E37_beats_VOB"], pre["E37_beats_Pool"] = bool(ok1), bool(ok2)
    md.append(f"- E37 success criterion ({b37}, {v37}): vs Vol-only best nES {c(v37, b37, VOB)}, sES "
              f"{c(v37, b37, VOB, sc='sES')} -> {'YES' if ok1 else 'NO'}; vs Pool-herd nES {c(v37, b37, POOL)}, "
              f"sES {c(v37, b37, POOL, sc='sES')} -> {'YES' if ok2 else 'NO'}")
    md.append("\nE37 models, every deployment in its own view (val-B):\n")
    md.append("| Entry | view | A nES@10 | nES@10 | ratio of sums | sES@10 | Q1 | Q4 | vs VOB nES | vs VOB sES | vs Pool-herd nES | vs Pool-herd sES |")
    md.append("|---" * 12 + "|")
    for n in [n for n in main if kind(n) == "E37"]:
        view = VIEWS[OWN[re.sub(r" \+.*$", "", n)]]
        r = summ[(summ.view == view) & (summ.method == n)].iloc[0]
        md.append(f"| {n} | {view} | {r.nES10_A:.3f} | {r.nES10:.3f} | {r.nES10_ratio_sums:.3f} | {r.sES10:.3f} | "
                  f"{r.nES10_Q1:.3f} | {r.nES10_Q4:.3f} | {c(view, n, VOB)} | {c(view, n, VOB, sc='sES')} | "
                  f"{c(view, n, POOL)} | {c(view, n, POOL, sc='sES')} |")
(out / "r9_prereg.json").write_text(json.dumps(pre, indent=1))
(out / "r9_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
