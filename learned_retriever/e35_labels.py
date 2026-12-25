"""Round 8 (E35): new relevance label sets on the train and val pools (never test), the era-matched train pool,
the query-blind ceiling per label set, and how each label set's nDCG@10 ranks methods against the set metric.

Label sets (same pairs as labels/q12_h12; thresholds from train only or per query):
  L-pq     original RMSE distance, graded within the query's own 500: best 25 / next 50 / next 100 -> 3 / 2 / 1
  L-pq-sf  the same with the scale-free distance (labels/q12_h12_scalefree)
  L-dec    h12 move class up (> 5 bp) / flat / down (< -5 bp): 2 if query and candidate share up or down, 1 if both
           flat, else 0
  L-tail   only queries with |y_q,h12| >= train p90 of |h12|: 2 if the candidate is also in the tail with the same
           sign, 1 if in the tail with the opposite sign, else 0
  L-mg9    0.9 * mean_j d(c, x_j) - d(c, y) (expected marginal ES gain over a random 9-set; raw paths), graded per
           query like L-pq (largest gain = grade 3)
Query-blind rankers: Calm, Flat-future, Hub-shape priors, Central (-mean d(c, pool)), Outlier (+mean d(c, pool)),
and Blind-GBM (HistGB regression of the grade on candidate-only features, fitted on the train pools only).
The best blind ranker and the best query-aware baseline (BM25, TS-RAG, Cross-RAG, Vol-match, PredVol-match) are
picked on val-A; a label set is 'sound' if best baseline - blind ceiling > 0 on val-B with a clustered CI above 0.
Method rankings come from setlevel.py (raw-view top-10 picks), so diversity variants get an nDCG too.

Era-matched train pool: 1,000 train queries from sessions >= 2024-01-01 (rng 651), 500 candidates each, sampled
like build_relevance_labels.py (uniform over episodes with future_end <= query obs_end, same ticker-session
excluded), graded with the original fixed thresholds.

python e35_labels.py <e34_dir> <out_dir>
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
from setlevel import KEY, P, load_base  # noqa: E402

t0 = time.time()
e34 = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
BASES = ["BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match"]
LSETS = ["original", "scalefree", "L-pq", "L-pq-sf", "L-dec", "L-tail", "L-mg9"]
DEC_BP = 0.0005
md = []

d = load_base("val")
ep, row, Y, rv, train = d["ep"], d["row"], d["Y"], d["rv"], d["train"]
rms = np.sqrt((Y ** 2).mean(1))
U = np.where(rms[:, None] > 0, Y / np.where(rms > 0, rms, 1)[:, None], 0.0)
ubar = U[train].mean(0)
h12 = Y[:, -1]
p90 = float(np.quantile(np.abs(h12[train]), 0.90))
cfg = json.loads((P / "labels/q12_h12/label_config.json").read_text())
thr = cfg["grade_thresholds"]


def fixed_grade(dist):
    return np.select([dist <= thr["grade3_max_distance"], dist <= thr["grade2_max_distance"],
                      dist <= thr["grade1_max_distance"]], [3, 2, 1], 0).astype(np.int8)


def pq_grade(v, groups, higher_better=False):
    """Per-query grade by rank (stable): best 5 / 15 / 35 % -> 3 / 2 / 1."""
    g = np.zeros(len(v), np.int8)
    for ix in groups:
        x = -v[ix] if higher_better else v[ix]
        r = np.empty(len(ix), np.int64)
        r[np.argsort(x, kind="stable")] = np.arange(len(ix))
        n = len(ix)
        g[ix] = np.select([r < 0.05 * n, r < 0.15 * n, r < 0.35 * n], [3, 2, 1], 0)
    return g


def dec_class(x):
    return np.where(x > DEC_BP, 1, np.where(x < -DEC_BP, -1, 0))


# ---------- labels on the train and val pools ----------
orig = pd.read_parquet(P / "labels/q12_h12/labels.parquet")
orig = orig[orig.query_split.isin(["train", "val"])].reset_index(drop=True)
sf = pd.read_parquet(P / "labels/q12_h12_scalefree/labels.parquet", columns=KEY + ["distance", "grade"])
orig = orig.merge(sf.rename(columns={"distance": "dist_sf", "grade": "grade_sf"}), on=KEY, how="left", validate="1:1")
assert orig.dist_sf.notna().all()
orig["qr"] = row[orig.query_id].to_numpy()
orig["cr"] = row[orig.candidate_id].to_numpy()
qr, cr = orig.qr.to_numpy(), orig.cr.to_numpy()

# the stored distance is the RMSE between the two paths and the grades use <= thresholds; check both
dchk = np.sqrt(((Y[qr] - Y[cr]) ** 2).mean(1))
chk = {"rmse_max_abs_diff": float(np.abs(dchk - orig.distance.to_numpy()).max()),
       "fixed_grade_match_train": float((fixed_grade(orig.distance.to_numpy()) == orig.grade.to_numpy())[orig.query_split == "train"].mean())}
print("label checks", chk, flush=True)

groups = list(orig.groupby("query_id", sort=False).indices.values())
meand = np.empty(len(orig))
dy = np.empty(len(orig))
for ix in groups:
    X = Y[cr[ix]]
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    meand[ix] = D.sum(1) / (len(ix) - 1)
    dy[ix] = np.linalg.norm(X - Y[qr[ix[0]]], axis=1)
orig["meand"] = meand
L = {"original": orig.grade.to_numpy(np.int8), "scalefree": orig.grade_sf.to_numpy(np.int8),
     "L-pq": pq_grade(orig.distance.to_numpy(np.float64), groups),
     "L-pq-sf": pq_grade(orig.dist_sf.to_numpy(np.float64), groups),
     "L-mg9": pq_grade(0.9 * meand - dy, groups, higher_better=True)}
cq, cc = dec_class(h12[qr]), dec_class(h12[cr])
L["L-dec"] = np.where((cq == cc) & (cq != 0), 2, np.where((cq == 0) & (cc == 0), 1, 0)).astype(np.int8)
tail_q = np.abs(h12[qr]) >= p90
ctail = np.abs(h12[cr]) >= p90
same = np.sign(h12[qr]) == np.sign(h12[cr])
L["L-tail"] = np.where(ctail & same, 2, np.where(ctail, 1, 0)).astype(np.int8)
use = {n: np.ones(len(orig), bool) for n in L}
use["L-tail"] = tail_q
for n in LSETS[2:]:
    m = use[n]
    orig.loc[m, KEY + ["query_split"]].assign(grade=L[n][m]).to_parquet(out / f"labels_{n}.parquet", index=False)

# grade shares
sh = []
for n in LSETS:
    for sp in ("train", "val"):
        m = use[n] & (orig.query_split == sp).to_numpy()
        g = L[n][m]
        sh.append({"labels": n, "split": sp, "queries": orig.query_id[m].nunique(), "pairs": int(m.sum()),
                   **{f"g{k}": float((g == k).mean()) for k in (0, 1, 2, 3)}, "g>=2": float((g >= 2).mean())})
sh = pd.DataFrame(sh).rename(columns={"g>=2": "g2plus"})
sh.to_csv(out / "e35_grade_shares.csv", index=False)
print(sh.round(4).to_string(), flush=True)

# ---------- era-matched train pool ----------
fe = pd.read_parquet(P / "episodes/q12_h12/episodes.parquet",
                             columns=["row", "ticker", "session_date", "obs_end", "future_end", "split"]).sort_values("row")
order = np.argsort(fe.future_end.to_numpy(), kind="stable")
fe_sorted = fe.future_end.to_numpy()[order]
pool = np.searchsorted(fe_sorted, fe.obs_end.to_numpy(), side="right")
tkey = (fe.ticker.astype(str) + "|" + fe.session_date.astype(str)).to_numpy()
tcode = pd.factorize(tkey)[0]
same_ts = pd.Series(np.arange(len(tcode))).groupby(tcode).apply(lambda x: x.to_numpy()).to_dict()


def sample_candidates(rng, pool_size, k, exclude):
    # same loop as build_relevance_labels.sample_candidates
    chosen, seen = [], set()
    while len(chosen) < k:
        draw = rng.integers(0, pool_size, size=2 * (k - len(chosen)) + 8)
        for p in draw:
            r = int(order[p])
            if r in seen or r in exclude:
                continue
            seen.add(r)
            chosen.append(r)
            if len(chosen) == k:
                break
    return np.array(chosen, dtype=np.int64)


def draw_pool(rng, idx, nq=1000, k=500):
    q_sel = np.sort(rng.choice(idx, size=min(nq, len(idx)), replace=False))
    rows = []
    for q in q_sel:
        excl = set(same_ts[tcode[q]].tolist())
        rows.append(pd.DataFrame({"q_row": q, "c_row": sample_candidates(rng, int(pool[q]), k, excl)}))
    return pd.concat(rows, ignore_index=True)


# sampler check: seed 650 reproduces the stored train pool (train is the first split drawn, so nothing else is needed)
is_tr = (fe.split == "train").to_numpy()
rep = draw_pool(np.random.default_rng(650), np.flatnonzero(is_tr & (pool >= 1000)))
st = orig[orig.query_split == "train"]
chk["sampler_reproduces_train_pool"] = bool((rep.q_row.to_numpy() == st.qr.to_numpy()).all()
                                            and (rep.c_row.to_numpy() == st.cr.to_numpy()).all())
sess = pd.to_datetime(fe.session_date.astype(str)).to_numpy()
era_idx = np.flatnonzero(is_tr & (sess >= np.datetime64("2024-01-01")) & (pool >= 1000))
era = draw_pool(np.random.default_rng(651), era_idx)
eq, ec = era.q_row.to_numpy(), era.c_row.to_numpy()
assert (fe.future_end.to_numpy()[ec] <= fe.obs_end.to_numpy()[eq]).all()
assert is_tr[ec].all() and (tkey[ec] != tkey[eq]).all()
era["query_id"] = ep.episode_id.to_numpy()[eq]
era["candidate_id"] = ep.episode_id.to_numpy()[ec]
era["query_split"] = "train"
era["candidate_split"] = fe.split.to_numpy()[ec]
era["distance"] = np.sqrt(((Y[eq] - Y[ec]) ** 2).mean(1)).astype(np.float32)
era["grade"] = fixed_grade(era.distance.to_numpy())
era.to_parquet(out / "era_pool.parquet", index=False)
cyear = pd.Series(sess[ec]).dt.year.value_counts(normalize=True).sort_index()
vmask = (orig.query_split == "val").to_numpy()
val_g2 = float((orig.grade.to_numpy()[vmask] >= 2).mean())
era_g2 = float((era.grade >= 2).mean())
chk.update({"era_queries": int(era.query_id.nunique()), "era_query_sessions": [str(sess[eq].min())[:10], str(sess[eq].max())[:10]],
            "era_g>=2": era_g2, "val_g>=2": val_g2, "train_g>=2": float((orig.grade.to_numpy()[~vmask] >= 2).mean()),
            "era_minus_val_points": 100 * (era_g2 - val_g2),
            "era_grade_shares": {int(k): float(v) for k, v in era.grade.value_counts(normalize=True).sort_index().items()},
            "era_candidate_year_shares": {int(k): float(v) for k, v in cyear.items()},
            "era_median_candidate_future_rms": float(np.median(rms[ec])),
            "val_median_candidate_future_rms": float(np.median(rms[cr[vmask]])),
            "train_median_candidate_future_rms": float(np.median(rms[cr[~vmask]])),
            "p90_abs_h12_train": p90})
(out / "e35_checks.json").write_text(json.dumps(chk, indent=1, default=str))
print(json.dumps(chk, indent=1, default=str), flush=True)

# ---------- Blind-GBM (train pools only) ----------
feat = np.stack([rms[cr], rv[cr], h12[cr], np.abs(h12[cr]), U[cr] @ ubar, meand], 1)
blind_score = {}
for n in LSETS:
    m_tr = use[n] & ~vmask
    gb = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(feat[m_tr], L[n][m_tr])
    blind_score[n] = gb.predict(feat)
print(f"gbm done {time.time() - t0:.0f}s", flush=True)

# ---------- nDCG@10 of every E34 entry on the val pool ----------
v = orig[vmask].reset_index(drop=True)
lab34 = d["lab"]
assert (lab34.query_id.to_numpy() == v.query_id.to_numpy()).all() and (lab34.candidate_id.to_numpy() == v.candidate_id.to_numpy()).all()
vg = list(v.groupby("query_id", sort=False).indices.values())
assert all(len(ix) == 500 for ix in vg)
GI = np.stack(vg)                                       # (nq, 500) rows of v per query, E34 group order
z = np.load(e34 / "curves.npz")
info = json.loads((e34 / "entries.json").read_text())
sel = z["sel"][:, :, 0, :].astype(np.int64)             # raw view picks (entries, nq, 10)
labels34 = info["labels"]
tun = json.loads((e34 / "e34_tuning.json").read_text())
qm = pd.read_parquet(e34 / "queries.parquet")
GI = GI[: len(qm)]                                      # a smoke run may cover only the first queries
assert (qm.query_id.to_numpy() == v.query_id.to_numpy()[GI[:, 0]]).all()
dates = np.sort(qm.session_date.unique())
perm = np.random.default_rng(8).permutation(dates)
inA = qm.session_date.isin(set(perm[: len(perm) // 2])).to_numpy()
inB = ~inA
day = qm.session_date.to_numpy()
disc = 1 / np.log2(np.arange(2, 12))

# extra query-blind rankers on the val pool
extra = {"Central prior": -v.meand.to_numpy(), "Outlier prior": v.meand.to_numpy()}
for n in LSETS:
    extra[f"Blind-GBM[{n}]"] = blind_score[n][vmask]
extra_sel = {k: np.argsort(-s[GI], axis=1, kind="stable")[:, :10] for k, s in extra.items()}

ND, RC = {}, {}
qmask = {}
for n in LSETS:
    g = L[n][vmask][GI].astype(np.float64)              # (nq, 500)
    gain = 2 ** g - 1
    ideal = (np.sort(gain, 1)[:, ::-1][:, :10] * disc).sum(1)
    nrel = (g >= 2).sum(1)
    qmask[n] = use[n][vmask][GI[:, 0]]
    with np.errstate(invalid="ignore", divide="ignore"):
        qi = np.arange(len(g))[None, :, None]
        ND[n] = (gain[qi, sel] * disc).sum(2) / ideal
        RC[n] = (g[qi, sel] >= 2).sum(2) / nrel
        ND[n] = {lab: ND[n][i] for i, lab in enumerate(labels34)}
        RC[n] = {lab: RC[n][i] for i, lab in enumerate(labels34)}
        for k, s in extra_sel.items():
            ND[n][k] = (np.take_along_axis(gain, s, 1) * disc).sum(1) / ideal
            RC[n][k] = (np.take_along_axis(g, s, 1) >= 2).sum(1) / nrel
        ND[n]["Random"] = gain.mean(1) * disc.sum() / ideal
        RC[n]["Random"] = 10 * nrel / 500 / nrel
print(f"ndcg done {time.time() - t0:.0f}s", flush=True)


def seed_avg(dct):
    base = {}
    for lab, x in dct.items():
        base.setdefault(re.sub(r" s\d+$", "", lab), []).append(x)
    res = {k: np.mean(x, 0) for k, x in base.items()}
    for m, t in tun.items():
        res[f"{m} +herd*"] = res[f"{m} +herd{t['herd_N']}"]
        res[f"{m} +mmr*"] = res[f"{m} +mmr{t['mmr_lambda']}"]
    return res


es10 = pd.read_parquet(e34 / "method_es10.parquet")
nes_raw = es10[(es10.view == "raw") & es10.valB].groupby("method").nES10.mean()
rows, blind_rows, tau_rows = [], [], []
BLIND = ["Calm prior", "Flat-future prior", "Hub-shape prior", "Central prior", "Outlier prior"]
for n in LSETS:
    nd, rc = seed_avg(ND[n]), seed_avg(RC[n])
    nd["Blind-GBM"], rc["Blind-GBM"] = nd.pop(f"Blind-GBM[{n}]"), rc.pop(f"Blind-GBM[{n}]")
    for k in [k for k in nd if k.startswith("Blind-GBM[")]:
        nd.pop(k), rc.pop(k)
    qm_ = qmask[n]
    for m in nd:
        rows.append({"labels": n, "method": m, "ndcg10_B": np.nanmean(nd[m][inB & qm_]),
                     "ndcg10_all": np.nanmean(nd[m][qm_]), "recall10_B": np.nanmean(rc[m][inB & qm_]),
                     "ndcg10_A": np.nanmean(nd[m][inA & qm_])})
    # blind ceiling vs best query-aware baseline: picks on A, CI on B
    blind_all = BLIND + ["Blind-GBM", "Pool-herd (query-blind)"]
    bA = {m: np.nanmean(nd[m][inA & qm_]) for m in blind_all}
    qA = {m: np.nanmean(nd[m][inA & qm_]) for m in BASES}
    bb, qb = max(bA, key=bA.get), max(qA, key=qA.get)
    mk = inB & qm_
    dd = nd[qb][mk] - nd[bb][mk]
    mu, lo, hi = paired_boot_cluster(dd, day[mk], n_boot=2000, seed=650)
    # best query-aware anything (learned / diversity included), picked on A, for information
    aware = [m for m in nd if m not in blind_all + ["Random", "r1_prior [original]", "r1_prior [scalefree]"]
             and not re.search(r"\+(herd\d+|mmr[\d.]+)$", m)]
    aA = {m: np.nanmean(nd[m][inA & qm_]) for m in aware}
    ab = max(aA, key=aA.get)
    mu2, lo2, hi2 = paired_boot_cluster(nd[ab][mk] - nd[bb][mk], day[mk], n_boot=2000, seed=650)
    blind_rows.append({"labels": n, "queries_B": int(mk.sum()), "blind_best_on_A": bb, "blind_ndcg10_B": np.nanmean(nd[bb][mk]),
                       "blind_ranks_B": {m: round(float(np.nanmean(nd[m][mk])), 4) for m in blind_all},
                       "baseline_best_on_A": qb, "baseline_ndcg10_B": np.nanmean(nd[qb][mk]),
                       "baseline_minus_blind": mu, "lo": lo, "hi": hi, "sound": bool(lo > 0),
                       "aware_best_on_A": ab, "aware_ndcg10_B": np.nanmean(nd[ab][mk]),
                       "aware_minus_blind": mu2, "aware_lo": lo2, "aware_hi": hi2,
                       "random_ndcg10_B": np.nanmean(nd["Random"][mk])})
    # Kendall tau across methods: label set nDCG@10 vs raw nES@10 (both val-B; methods in both tables)
    ms = [m for m in nes_raw.index if m in nd]
    a = np.array([np.nanmean(nd[m][mk]) for m in ms])
    b = nes_raw[ms].to_numpy()
    t_all = kendalltau(a, b)
    plain = [i for i, m in enumerate(ms) if not re.search(r"\+(herd|mmr)", m) and m != "Pool-herd (query-blind)"]
    t_pl = kendalltau(a[plain], b[plain])
    tau_rows.append({"labels": n, "n_methods": len(ms), "tau_all": t_all.correlation, "p_all": t_all.pvalue,
                     "n_plain": len(plain), "tau_plain_top10": t_pl.correlation, "p_plain": t_pl.pvalue})
nd_tab = pd.DataFrame(rows)
nd_tab.to_csv(out / "e35_ndcg.csv", index=False)
bl = pd.DataFrame(blind_rows)
bl.to_csv(out / "e35_blind.csv", index=False)
tau = pd.DataFrame(tau_rows).sort_values("tau_all", ascending=False)
tau.to_csv(out / "e35_tau.csv", index=False)

# ---------- markdown ----------
md.append("### Grade shares, train vs val pools\n")
md.append("| Labels | split | queries | g0 | g1 | g2 | g3 | g>=2 |")
md.append("|---" * 8 + "|")
for r in sh.itertuples():
    md.append(f"| {r.labels} | {r.split} | {r.queries} | {r.g0:.3f} | {r.g1:.3f} | {r.g2:.3f} | {r.g3:.3f} | {r.g2plus:.3f} |")
md.append(f"\nEra-matched pool: g>=2 {era_g2:.4f} vs val {val_g2:.4f} ({100 * (era_g2 - val_g2):+.2f} points); "
          f"train pool {chk['train_g>=2']:.4f}. Sampler reproduces the stored train pool: {chk['sampler_reproduces_train_pool']}.")
md.append("\n### Query-blind ceiling vs best query-aware baseline (nDCG@10, picks on val-A, val-B numbers)\n")
md.append("| Labels | B queries | Random | best blind (A) | blind | best baseline (A) | baseline | baseline - blind [cl. CI] "
          "| sound | best query-aware (A) | aware - blind [cl. CI] |")
md.append("|---" * 11 + "|")
for r in bl.itertuples():
    md.append(f"| {r.labels} | {r.queries_B} | {r.random_ndcg10_B:.3f} | {r.blind_best_on_A} | {r.blind_ndcg10_B:.3f} | "
              f"{r.baseline_best_on_A} | {r.baseline_ndcg10_B:.3f} | {r.baseline_minus_blind:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | "
              f"{'yes' if r.sound else 'no'} | {r.aware_best_on_A} ({r.aware_ndcg10_B:.3f}) | "
              f"{r.aware_minus_blind:+.3f} [{r.aware_lo:+.3f}, {r.aware_hi:+.3f}] |")
md.append("\nBlind rankers on val-B (nDCG@10):\n")
for r in bl.itertuples():
    md.append(f"- {r.labels}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.blind_ranks_B.items()))
md.append("\n### Kendall tau across methods: label-set nDCG@10 vs raw nES@10 (val-B)\n")
md.append("| Labels | methods | tau (all) | p | plain top-10 methods | tau (plain) | p |")
md.append("|---" * 7 + "|")
for r in tau.itertuples():
    md.append(f"| {r.labels} | {r.n_methods} | {r.tau_all:.3f} | {r.p_all:.1e} | {r.n_plain} | {r.tau_plain_top10:.3f} | {r.p_plain:.1e} |")
key_m = ["Random", "Pool-herd (query-blind)", "Calm prior", "Flat-future prior", "Hub-shape prior", "Central prior",
         "Outlier prior", "Blind-GBM", "r1_prior [original]", "BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match",
         "PredVol-match", "PredVol-match +herd*", "r4_symctx_orglv [original]", "r4_symctx_orglv [original] +herd*",
         "r6_std_law [original]", "r3_ples_symctx [original]"]
md.append("\n### nDCG@10 on val-B by label set (selected methods; full table e35_ndcg.csv)\n")
pv = nd_tab.pivot(index="method", columns="labels", values="ndcg10_B")[LSETS]
md.append("| Method | " + " | ".join(LSETS) + " |")
md.append("|---" * (len(LSETS) + 1) + "|")
for m in key_m:
    if m in pv.index:
        md.append(f"| {m} | " + " | ".join(f"{pv.loc[m, c]:.3f}" for c in LSETS) + " |")
(out / "e35_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
print(f"total {time.time() - t0:.0f}s")
