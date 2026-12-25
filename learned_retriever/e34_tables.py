"""Round 8 (E34): tables from setlevel.py run output. Val only.

val-A / val-B: the unique session dates of the val pool queries are shuffled with np.random.default_rng(8);
the first half is A (tuning), the rest B (every reported number).
On A, each diversity base gets its best herd N and its best MMR lambda (mean nES@10, raw view); '+herd*' / '+mmr*'
are those picks and '+div*' is the better of the two on A. Learned runs: per-query ES averaged over the 3 seeds.

Scores per query: nES@k = (Rand - M) / (Rand - Orc), sES@k = (Rand - M) / max(rv_q, train p10 rv).
CIs: paired, cluster bootstrap over session dates (2,000 resamples, retrieval_metrics.paired_boot_cluster).

python e34_tables.py <run_dir>  -> e34_summary.csv, e34_ci.csv, e34_curve.csv, e34_grid_B.csv, e34_tuning.json,
                                    e34_tables.md, method_es10.parquet (seed-averaged per-query nES@10, for E35)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import paired_boot_cluster
from setlevel import DIV_BASES, PRIORS

d = Path(sys.argv[1])
z = np.load(d / "curves.npz")
info = json.loads((d / "entries.json").read_text())
qm = pd.read_parquet(d / "queries.parquet")
labels = info["labels"]
floor = info["floor"]
es, rnd, orc = z["es"], z["rnd"], z["orc"]           # es: (methods, nq, view, k)

# seed average
base_name = [re.sub(r" s\d+$", "", l) for l in labels]
names = list(dict.fromkeys(base_name))
ES = {n: es[[i for i, b in enumerate(base_name) if b == n]].mean(0) for n in names}
nseed = {n: sum(b == n for b in base_name) for n in names}
gap = rnd - orc
nES = {n: (rnd - v) / gap for n, v in ES.items()}
scale = np.maximum(qm.rv.to_numpy(), floor)[:, None, None]
sES = {n: (rnd - v) / scale for n, v in ES.items()}
nES["Random"] = np.zeros_like(rnd)
sES["Random"] = np.zeros_like(rnd)
ES["Random"] = rnd
nseed["Random"] = 1

# val-A / val-B
dates = np.sort(qm.session_date.unique())
perm = np.random.default_rng(8).permutation(dates)
A_dates = set(perm[: len(perm) // 2])
inA = qm.session_date.isin(A_dates).to_numpy()
inB = ~inA
day = qm.session_date.to_numpy()
Q = qm.Q.to_numpy()
print(f"val-A {inA.sum()} queries / {len(A_dates)} dates, val-B {inB.sum()} queries / {len(dates) - len(A_dates)} dates")

# tuning on A (raw view, k = 10)
tun = {}
for m in DIV_BASES:
    h = {n: nES[f"{m} +herd{n}"][inA, 0, 9].mean() for n in (20, 50, 100, 200)}
    l = {lam: nES[f"{m} +mmr{lam}"][inA, 0, 9].mean() for lam in (0.3, 0.5, 0.7, 0.9)}
    bn, bl = max(h, key=h.get), max(l, key=l.get)
    for tag, src in (("herd*", f"{m} +herd{bn}"), ("mmr*", f"{m} +mmr{bl}")):
        for dct in (ES, nES, sES):
            dct[f"{m} +{tag}"] = dct[src]
        nseed[f"{m} +{tag}"] = nseed[src]
    best = f"{m} +herd*" if h[bn] >= l[bl] else f"{m} +mmr*"
    for dct in (ES, nES, sES):
        dct[f"{m} +div*"] = dct[best]
    nseed[f"{m} +div*"] = nseed[best]
    tun[m] = {"herd_N": bn, "herd_A_nES10": h[bn], "mmr_lambda": bl, "mmr_A_nES10": l[bl],
              "div": best.split("+")[1], "herd_grid_A": h, "mmr_grid_A": l}
(d / "e34_tuning.json").write_text(json.dumps(tun, indent=1, default=float))

grid = [n for n in nES if re.search(r"\+(herd\d+|mmr[\d.]+)$", n)]
main = [n for n in nES if n not in grid and not n.endswith("+div*")]
POOL = "Pool-herd (query-blind)"
PVH = "PredVol-match +herd*"
blind = set(PRIORS) | {"r1_prior [original]", "r1_prior [scalefree]", POOL, "Random"}

VIEWS = info["views"]
rows, ci_rows = [], []
for v, view in enumerate(VIEWS):
    for n in main + [f"{m} +div*" for m in DIV_BASES]:
        b = inB
        x, s = nES[n][b, v, 9], sES[n][b, v, 9]
        num = (rnd[b, v, 9] - ES[n][b, v, 9]).sum()
        r = {"view": view, "method": n, "seeds": nseed[n], "query_blind": n in blind,
             "nES10": x.mean(), "nES10_median": np.median(x), "nES10_ratio_sums": num / gap[b, v, 9].sum(),
             "sES10": s.mean(), "sES10_median": np.median(s),
             "nES10_Q1": nES[n][b & (Q == 1), v, 9].mean(), "nES10_Q4": nES[n][b & (Q == 4), v, 9].mean(),
             "sES10_Q4": sES[n][b & (Q == 4), v, 9].mean(),
             "nES10_A": nES[n][inA, v, 9].mean()}
        rows.append(r)
        if n.endswith("+div*"):
            continue
        for ref in ("Random", POOL, PVH):
            if n == ref:
                continue
            for sub, mask in (("all", b), ("Q1", b & (Q == 1)), ("Q4", b & (Q == 4))):
                for sc, dct in (("nES", nES), ("sES", sES)):
                    dd = dct[n][mask, v, 9] - dct[ref][mask, v, 9]
                    mu, lo, hi = paired_boot_cluster(dd, day[mask], n_boot=2000, seed=650)
                    ci_rows.append({"view": view, "method": n, "ref": ref, "subset": sub, "score": sc,
                                    "diff": mu, "lo": lo, "hi": hi})
summ = pd.DataFrame(rows)
ci = pd.DataFrame(ci_rows)
summ.to_csv(d / "e34_summary.csv", index=False)
ci.to_csv(d / "e34_ci.csv", index=False)

# k curve on B
cur = []
for v, view in enumerate(VIEWS):
    for n in main:
        cur.append({"view": view, "method": n, **{f"k{k}": nES[n][inB, v, k - 1].mean() for k in range(1, 11)},
                    **{f"sES_k{k}": sES[n][inB, v, k - 1].mean() for k in (1, 5, 10)}})
pd.DataFrame(cur).to_csv(d / "e34_curve.csv", index=False)

# every grid variant on B (for transparency)
pd.DataFrame([{"view": view, "method": n, "nES10_A": nES[n][inA, v, 9].mean(), "nES10_B": nES[n][inB, v, 9].mean(),
               "sES10_B": sES[n][inB, v, 9].mean()} for v, view in enumerate(VIEWS) for n in grid]).to_csv(
    d / "e34_grid_B.csv", index=False)

# seed-averaged per-query nES@10 / sES@10, for E35's tau
pq = []
for v, view in enumerate(VIEWS):
    for n in main:
        pq.append(pd.DataFrame({"query_id": qm.query_id, "view": view, "method": n, "valB": inB,
                                "nES10": nES[n][:, v, 9], "sES10": sES[n][:, v, 9]}))
pd.concat(pq).to_parquet(d / "method_es10.parquet", index=False)


# ---------- markdown ----------
def c(view, n, ref, sub="all", sc="nES"):
    r = ci[(ci.view == view) & (ci.method == n) & (ci.ref == ref) & (ci.subset == sub) & (ci.score == sc)]
    if not len(r):
        return "–"
    r = r.iloc[0]
    return f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"


md = [f"val-B: {inB.sum()} queries, {len(dates) - len(A_dates)} dates; Q4 {int((inB & (Q == 4)).sum())}, "
      f"Q1 {int((inB & (Q == 1)).sum())}. Diversity picks on val-A (raw nES@10):"]
for m, t in tun.items():
    md.append(f"- {m}: herd N {t['herd_N']} ({t['herd_A_nES10']:.3f}), MMR lambda {t['mmr_lambda']} "
              f"({t['mmr_A_nES10']:.3f}) -> {t['div']}")
for view in VIEWS:
    s = summ[(summ.view == view) & ~summ.method.str.endswith("+div*")].sort_values("nES10", ascending=False)
    md.append(f"\n### {view} view, val-B, k = 10 (sorted by nES@10 mean; top 25 + references)\n")
    md.append("| # | Method | nES@10 | median | ratio of sums | sES@10 | Q1 nES | Q4 nES | vs Pool-herd nES | vs Pool-herd sES "
              "| Q4 vs Pool-herd nES | Q4 vs Pool-herd sES | vs Random nES | vs PredVol+herd* nES |")
    md.append("|---" * 14 + "|")
    keep = set(s.method[:25]) | {"Random", POOL, PVH, "BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match",
                                 "PredVol-match", *PRIORS, "r1_prior [original]", "r1_prior [scalefree]"}
    for i, r in enumerate(s.itertuples(), 1):
        if r.method not in keep:
            continue
        md.append(f"| {i} | {r.method}{' (blind)' if r.query_blind else ''} | {r.nES10:.3f} | {r.nES10_median:.3f} | "
                  f"{r.nES10_ratio_sums:.3f} | {r.sES10:.3f} | {r.nES10_Q1:.3f} | {r.nES10_Q4:.3f} | "
                  f"{c(view, r.method, POOL)} | {c(view, r.method, POOL, sc='sES')} | {c(view, r.method, POOL, 'Q4')} | "
                  f"{c(view, r.method, POOL, 'Q4', 'sES')} | {c(view, r.method, 'Random')} | {c(view, r.method, PVH)} |")

# pre-registered checks
raw = summ[(summ.view == "raw") & ~summ.method.str.endswith("+div*")].sort_values("nES10", ascending=False)
top3 = raw.method[:3].tolist()
bad = [m for m in top3 if m in PRIORS or m.startswith("r1_prior")]
md.append(f"\n### Pre-registered checks (val-B, k = 10)\n")
md.append(f"- (a) top 3 raw by nES@10: {top3}. Any of Flat / Calm / Hub / r1_prior among them: "
          f"{'YES' if bad else 'NO'} -> (a) {'fails' if bad else 'holds'}.")
for view, sub in (("raw", "all"), ("resc", "all"), ("raw", "Q4"), ("resc", "Q4")):
    w = []
    for n in main:
        if n in blind:
            continue
        r1 = ci[(ci.view == view) & (ci.method == n) & (ci.ref == POOL) & (ci.subset == sub) & (ci.score == "nES")]
        r2 = ci[(ci.view == view) & (ci.method == n) & (ci.ref == POOL) & (ci.subset == sub) & (ci.score == "sES")]
        if len(r1) and r1.lo.iloc[0] > 0 and r2.lo.iloc[0] > 0:
            w.append(f"{n} ({r1['diff'].iloc[0]:+.3f} / {r2['diff'].iloc[0]:+.3f})")
    md.append(f"- (b) {view} {sub}: query-aware methods above Pool-herd with CI > 0 under both nES and sES: "
              f"{'YES' if w else 'NO'}" + (f" ({len(w)}): " + "; ".join(w) if w else ""))

md.append("\n### k curve, raw, val-B (mean nES@k; references and the top 6 at k = 10)\n")
cu = pd.read_csv(d / "e34_curve.csv")
sel_m = ["Random", POOL, "Flat-future prior", "Calm prior", "r1_prior [original]", "BM25", "TS-RAG (price)",
         "PredVol-match", PVH] + [m for m in raw.method[:6] if m not in (POOL, PVH)]
for view in VIEWS:
    md.append(f"\n{view} view\n")
    md.append("| Method | " + " | ".join(f"k={k}" for k in range(1, 11)) + " |")
    md.append("|---" * 11 + "|")
    for m in dict.fromkeys(sel_m):
        r = cu[(cu.view == view) & (cu.method == m)]
        if len(r):
            md.append(f"| {m} | " + " | ".join(f"{r[f'k{k}'].iloc[0]:.3f}" for k in range(1, 11)) + " |")
(d / "e34_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
