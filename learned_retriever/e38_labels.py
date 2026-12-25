"""Round 9 (E38): label sets marginal to a reference 9-set, on the train and val pools (never test), plus one
summary over every phase-3 label set: does a query-blind ranker win it?

  L-mgPH  0.9 * mean_{s in S9} d(c, x_s) - d(c, y), S9 = the first 9 Pool-herd picks of the query's pool (raw paths)
  L-mgPV  the same with S9 = the first 9 picks of the PredVol-kernel wherd (kernel and tau from E36, raw view)
Graded per query by rank among the candidates outside S9: ranks < 25 / 75 / 175 (5 / 15 / 35 % of 500) -> 3 / 2 / 1;
S9 members and the rest get 0, so every query has 25 / 50 / 100 / 325 grades 3 / 2 / 1 / 0.
The other label sets are read as stored (original, scalefree) or from E35's parquet files (L-pq .. L-mg9).

Query-blind rankers: Calm, Flat, Hub, Central, Outlier (as E35), Outlier-from-S9 (+mean d(c, S9); for L-mgPV it
depends on the query's predicted vol, so it is vol-aware, not strictly blind) and Blind-GBM (E35 features; for the
two new sets plus mean d(c, S9)), fitted on the train pools only. Best blind and best baseline picked on val-A,
sound = baseline - blind on val-B with a date-clustered CI above 0. Methods' nDCG@10 use their raw-view top-10 picks
from E34 / E36 / E37 (tuned entries use their raw-view val-A pick). Kendall tau vs raw nES@10 on val-B.

python e38_labels.py <e34_dir> <e36_dir> <e37_curves_dir> <e35_dir> <out_dir>
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent))
from retrieval_metrics import paired_boot_cluster  # noqa: E402
from setlevel import KEY, P, herd, load_base  # noqa: E402
from setlevel_r9 import vol_dists, wherd  # noqa: E402

t0 = time.time()
e34, e36, e37, e35, out = (Path(a) for a in sys.argv[1:6])
out.mkdir(parents=True, exist_ok=True)
BASES = ["BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match"]
OLD = ["original", "scalefree", "L-pq", "L-pq-sf", "L-dec", "L-tail", "L-mg9"]
NEW = ["L-mgPH", "L-mgPV"]
LSETS = OLD + NEW
tun = json.loads((e36 / "e36_tuning.json").read_text())

d = load_base("val")
ep, row, Y, rv, train = d["ep"], d["row"], d["Y"], d["rv"], d["train"]
rms = np.sqrt((Y ** 2).mean(1))
U = np.where(rms[:, None] > 0, Y / np.where(rms > 0, rms, 1)[:, None], 0.0)
ubar = U[train].mean(0)
h12 = Y[:, -1]

orig = pd.read_parquet(P / "labels/q12_h12/labels.parquet")
orig = orig[orig.query_split.isin(["train", "val"])].reset_index(drop=True)
sf = pd.read_parquet(P / "labels/q12_h12_scalefree/labels.parquet", columns=KEY + ["grade"])
orig = orig.merge(sf.rename(columns={"grade": "grade_sf"}), on=KEY, how="left", validate="1:1")
orig["qr"] = row[orig.query_id].to_numpy()
orig["cr"] = row[orig.candidate_id].to_numpy()
qr, cr = orig.qr.to_numpy(), orig.cr.to_numpy()
groups = list(orig.groupby("query_id", sort=False).indices.values())
assert all(len(ix) == 500 for ix in groups)

# the PredVol kernel picked on val-A (raw view) among the two PredVol kernels
kk = max(["PredVol kernel", "PredVol(volfc) kernel"], key=lambda k: tun[k]["raw"]["wk"]["A_nES10"])
ktau = float(tun[kk]["raw"]["wk"]["param"])
kdist = vol_dists(d, qr, cr)[kk]
print(f"L-mgPV reference: {kk}, tau {ktau}", flush=True)

meand = np.empty(len(orig))
mdS = {n: np.empty(len(orig)) for n in NEW}
inS = {n: np.zeros(len(orig), bool) for n in NEW}
gain_raw = {n: np.empty(len(orig)) for n in NEW}
for ix in groups:
    X = Y[cr[ix]]
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    dy = np.linalg.norm(X - Y[qr[ix[0]]], axis=1)
    meand[ix] = D.sum(1) / (len(ix) - 1)
    w = np.exp(-kdist[ix] / ktau)
    for n, s9 in (("L-mgPH", herd(D, np.arange(len(ix)))[:9]), ("L-mgPV", wherd(D, w / w.sum())[:9])):
        m = D[:, s9].mean(1)
        mdS[n][ix] = m
        gain_raw[n][ix] = 0.9 * m - dy
        inS[n][ix[s9]] = True
print(f"reference sets done {time.time() - t0:.0f}s", flush=True)


def grade_excl(v, excl):
    g = np.zeros(len(v), np.int8)
    for ix in groups:
        x = np.where(excl[ix], -np.inf, v[ix])
        r = np.empty(len(ix), np.int64)
        r[np.argsort(-x, kind="stable")] = np.arange(len(ix))
        g[ix] = np.select([r < 25, r < 75, r < 175], [3, 2, 1], 0)
        g[ix[excl[ix]]] = 0
    return g


L = {"original": orig.grade.to_numpy(np.int8), "scalefree": orig.grade_sf.to_numpy(np.int8)}
use = {"original": np.ones(len(orig), bool), "scalefree": np.ones(len(orig), bool)}
for n in OLD[2:]:
    f = pd.read_parquet(e35 / f"labels_{n}.parquet")
    m = orig[KEY].merge(f[KEY + ["grade"]], on=KEY, how="left", validate="1:1").grade
    use[n] = m.notna().to_numpy()
    L[n] = m.fillna(0).to_numpy(np.int8)
for n in NEW:
    L[n] = grade_excl(gain_raw[n], inS[n])
    use[n] = np.ones(len(orig), bool)
    orig[KEY + ["query_split"]].assign(grade=L[n], in_S9=inS[n]).to_parquet(out / f"labels_{n}.parquet", index=False)

vmask = (orig.query_split == "val").to_numpy()
sh = []
for n in LSETS:
    for sp in ("train", "val"):
        m = use[n] & ((orig.query_split == sp).to_numpy())
        g = L[n][m]
        sh.append({"labels": n, "split": sp, "queries": orig.query_id[m].nunique(),
                   **{f"g{k}": float((g == k).mean()) for k in (0, 1, 2, 3)}, "g2plus": float((g >= 2).mean())})
sh = pd.DataFrame(sh)
sh.to_csv(out / "e38_grade_shares.csv", index=False)
chk = {"pv_kernel": kk, "pv_tau": ktau}
for n in NEW:
    per_q = orig.assign(g=L[n]).groupby("query_id").g.value_counts().unstack(fill_value=0)
    chk[f"{n}_per_query_counts_unique"] = per_q.drop_duplicates().astype(int).to_dict("records")
    chk[f"{n}_S9_size_per_query"] = sorted(set(pd.Series(inS[n]).groupby(orig.query_id.to_numpy()).sum().tolist()))
chk["S9_overlap_PH_PV_mean"] = float(pd.Series(inS["L-mgPH"] & inS["L-mgPV"]).groupby(orig.query_id.to_numpy()).sum().mean())
print(sh.round(4).to_string(), "\n", json.dumps(chk, default=str), flush=True)

# ---------- Blind-GBM (train pools only) ----------
feat = np.stack([rms[cr], rv[cr], h12[cr], np.abs(h12[cr]), U[cr] @ ubar, meand], 1)
blind_score = {}
for n in LSETS:
    F = np.concatenate([feat, mdS[n][:, None]], 1) if n in NEW else feat
    m_tr = use[n] & ~vmask
    blind_score[n] = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(F[m_tr], L[n][m_tr]).predict(F)
print(f"gbm done {time.time() - t0:.0f}s", flush=True)

# ---------- picks of every method on the val pool (raw view) ----------
v = orig[vmask].reset_index(drop=True)
lab34 = d["lab"]
assert (lab34.query_id.to_numpy() == v.query_id.to_numpy()).all()
GI = np.stack(list(v.groupby("query_id", sort=False).indices.values()))
picks = {}
for dd in [e34, e36] + ([e37] if (e37 / "curves.npz").exists() else []):
    z = np.load(dd / "curves.npz")
    info = json.loads((dd / "entries.json").read_text())
    qm = pd.read_parquet(dd / "queries.parquet")
    assert (qm.query_id.to_numpy() == v.query_id.to_numpy()[GI[:, 0]]).all()
    for i, lab in enumerate(info["labels"]):
        picks.setdefault(lab, z["sel"][i, :, 0, :].astype(np.int64))
dates = np.sort(qm.session_date.unique())
perm = np.random.default_rng(8).permutation(dates)
inA = qm.session_date.isin(set(perm[: len(perm) // 2])).to_numpy()
inB = ~inA
day = qm.session_date.to_numpy()
disc = 1 / np.log2(np.arange(2, 12))
vi = np.flatnonzero(vmask)
extra = {"Central prior": -meand[vi], "Outlier prior": meand[vi]}
for n in NEW:
    extra[f"Outlier-from-S9[{n}]"] = mdS[n][vi]
for n in LSETS:
    extra[f"Blind-GBM[{n}]"] = blind_score[n][vi]
for k, s in extra.items():
    picks[k] = np.argsort(-s[GI], axis=1, kind="stable")[:, :10]

# tuned entries (raw-view val-A pick), as r9_tables.py builds them
alias = {}
for b, t in tun.items():
    if b == "Vol-only best":
        alias[b] = t["raw"]["entry"]
        continue
    if b == "E37 best" or "raw" not in t:
        continue
    for fam, x in t["raw"].items():
        if fam == "best":
            continue
        alias[f"{b} +{fam}*"] = x["entry"]
    alias[f"{b} +best*"] = t["raw"]["best"]


def ndcg_all(n):
    g = L[n][vi][GI].astype(np.float64)
    gain = 2 ** g - 1
    ideal = (np.sort(gain, 1)[:, ::-1][:, :10] * disc).sum(1)
    nrel = (g >= 2).sum(1)
    ND, RC = {}, {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for lab, s in picks.items():
            ND[lab] = (np.take_along_axis(gain, s, 1) * disc).sum(1) / ideal
            RC[lab] = (np.take_along_axis(g, s, 1) >= 2).sum(1) / nrel
        ND["Random"] = gain.mean(1) * disc.sum() / ideal
        RC["Random"] = 10 * nrel / 500 / nrel
    base = {}
    for lab, x in ND.items():
        base.setdefault(re.sub(r" s\d+$", "", lab), []).append(x)
    nd = {k: np.mean(x, 0) for k, x in base.items()}
    base = {}
    for lab, x in RC.items():
        base.setdefault(re.sub(r" s\d+$", "", lab), []).append(x)
    rc = {k: np.mean(x, 0) for k, x in base.items()}
    for a, src in alias.items():
        if src in nd:
            nd[a], rc[a] = nd[src], rc[src]
    return nd, rc


es10 = pd.read_parquet(e36 / "method_es10_r9.parquet")
nes_raw = es10[(es10.view == "raw") & es10.valB].groupby("method").nES10.mean()
BLIND = ["Calm prior", "Flat-future prior", "Hub-shape prior", "Central prior", "Outlier prior"]
rows, brows = [], []
for n in LSETS:
    nd, rc = ndcg_all(n)
    nd["Blind-GBM"], rc["Blind-GBM"] = nd[f"Blind-GBM[{n}]"], rc[f"Blind-GBM[{n}]"]
    blind_all = BLIND + ["Blind-GBM", "Pool-herd (query-blind)"]
    if n in NEW:
        nd["Outlier-from-S9"], rc["Outlier-from-S9"] = nd[f"Outlier-from-S9[{n}]"], rc[f"Outlier-from-S9[{n}]"]
        blind_all.append("Outlier-from-S9")
    drop = [k for k in nd if k.startswith(("Blind-GBM[", "Outlier-from-S9["))]
    for k in drop:
        nd.pop(k), rc.pop(k)
    qm_ = use[n][vi][GI[:, 0]]
    for m in nd:
        rows.append({"labels": n, "method": m, "ndcg10_B": np.nanmean(nd[m][inB & qm_]),
                     "ndcg10_A": np.nanmean(nd[m][inA & qm_]), "recall10_B": np.nanmean(rc[m][inB & qm_])})
    bA = {m: np.nanmean(nd[m][inA & qm_]) for m in blind_all}
    qA = {m: np.nanmean(nd[m][inA & qm_]) for m in BASES}
    bb, qb = max(bA, key=bA.get), max(qA, key=qA.get)
    mk = inB & qm_
    mu, lo, hi = paired_boot_cluster(nd[qb][mk] - nd[bb][mk], day[mk], n_boot=2000, seed=650)
    aware = [m for m in nd if m not in blind_all + ["Random", "r1_prior [original]", "r1_prior [scalefree]"]
             and not re.search(r"\+(herd|mmr|wr|ws|wk)[\d.]+$|\+wsnat$", m) and not m.startswith(("all [", "volq [", "volonly ["))]
    aA = {m: np.nanmean(nd[m][inA & qm_]) for m in aware}
    ab = max(aA, key=aA.get)
    mu2, lo2, hi2 = paired_boot_cluster(nd[ab][mk] - nd[bb][mk], day[mk], n_boot=2000, seed=650)
    ms = [m for m in nes_raw.index if m in nd]
    a = np.array([np.nanmean(nd[m][mk]) for m in ms])
    b = nes_raw[ms].to_numpy()
    plain = [i for i, m in enumerate(ms) if "+" not in m and m != "Pool-herd (query-blind)"]
    t_all, t_pl = kendalltau(a, b), kendalltau(a[plain], b[plain])
    brows.append({"labels": n, "queries_B": int(mk.sum()), "random_B": np.nanmean(nd["Random"][mk]),
                  "blind_best_on_A": bb, "blind_B": np.nanmean(nd[bb][mk]),
                  "blind_ranks_B": {m: round(float(np.nanmean(nd[m][mk])), 4) for m in blind_all},
                  "baseline_best_on_A": qb, "baseline_B": np.nanmean(nd[qb][mk]),
                  "baseline_minus_blind": mu, "lo": lo, "hi": hi, "sound": bool(lo > 0),
                  "aware_best_on_A": ab, "aware_B": np.nanmean(nd[ab][mk]), "aware_minus_blind": mu2,
                  "aware_lo": lo2, "aware_hi": hi2, "blind_wins": bool(hi2 < 0),
                  "n_methods_tau": len(ms), "tau_all": t_all.correlation, "p_all": t_all.pvalue,
                  "n_plain": len(plain), "tau_plain": t_pl.correlation, "p_plain": t_pl.pvalue})
nd_tab = pd.DataFrame(rows)
nd_tab.to_csv(out / "e38_ndcg.csv", index=False)
bl = pd.DataFrame(brows)
bl.to_csv(out / "e38_blind.csv", index=False)
(out / "e38_checks.json").write_text(json.dumps(chk, indent=1, default=str))

md = ["### Grade shares, train vs val pools\n", "| Labels | split | queries | g0 | g1 | g2 | g3 | g>=2 |", "|---" * 8 + "|"]
for r in sh[sh.labels.isin(NEW)].itertuples():
    md.append(f"| {r.labels} | {r.split} | {r.queries} | {r.g0:.3f} | {r.g1:.3f} | {r.g2:.3f} | {r.g3:.3f} | {r.g2plus:.3f} |")
md.append(f"\nL-mgPV reference set: {kk}, tau {ktau}. Mean overlap of the two S9 sets: {chk['S9_overlap_PH_PV_mean']:.2f} of 9.")
md.append("\n### Summary: every phase-3 label set (nDCG@10; picks on val-A, numbers on val-B; date-clustered CIs)\n")
md.append("| Labels | B queries | Random | best blind (A) | blind | best baseline (A) | baseline - blind | sound | best query-aware (A) "
          "| aware - blind | blind ranker wins? | tau vs raw nES@10 (all / plain) |")
md.append("|---" * 12 + "|")
for r in bl.itertuples():
    md.append(f"| {r.labels} | {r.queries_B} | {r.random_B:.3f} | {r.blind_best_on_A} | {r.blind_B:.3f} | {r.baseline_best_on_A} "
              f"({r.baseline_B:.3f}) | {r.baseline_minus_blind:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {'yes' if r.sound else 'no'} | "
              f"{r.aware_best_on_A} ({r.aware_B:.3f}) | {r.aware_minus_blind:+.3f} [{r.aware_lo:+.3f}, {r.aware_hi:+.3f}] | "
              f"{'yes' if r.aware_hi < 0 else ('tie' if r.aware_lo <= 0 else 'no')} | {r.tau_all:.3f} / {r.tau_plain:.3f} |")
md.append("\nBlind rankers on val-B (nDCG@10), new label sets:\n")
for r in bl[bl.labels.isin(NEW)].itertuples():
    md.append(f"- {r.labels}: " + ", ".join(f"{k} {x:.3f}" for k, x in r.blind_ranks_B.items()))
key_m = ["Random", "Pool-herd (query-blind)", "Calm prior", "Flat-future prior", "Central prior", "Outlier prior",
         "Blind-GBM", "BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match", "Vol-only best",
         "PredVol-match +herd*", "r4_symctx_orglv [original]", "r4_symctx_orglv [original] +best*",
         "r3_ples_symctx [original] +best*", "r6_std_law [original]"]
md.append("\n### nDCG@10 on val-B, selected methods (full table e38_ndcg.csv)\n")
pv = nd_tab.pivot(index="method", columns="labels", values="ndcg10_B")
md.append("| Method | " + " | ".join(LSETS) + " |")
md.append("|---" * (len(LSETS) + 1) + "|")
for m in key_m + [m for m in pv.index if m.startswith("r9_es") and "+" not in m]:
    if m in pv.index:
        md.append(f"| {m} | " + " | ".join(f"{pv.loc[m, c]:.3f}" for c in LSETS) + " |")
(out / "e38_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
print(f"total {time.time() - t0:.0f}s")
