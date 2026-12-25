"""Phase-2 final: reference rows and descriptive extras next to phase2_final.py. Nothing here is tuned or tested.

Written after the phase-2 selection and before the test run; every setting is copied from the frozen file, so
these rows cannot change any finalist or any T1-T4 outcome. Three parts:

1. Reference retrieval laws for the phase-1 baselines TS-RAG (price; only where the pool has its score file),
   Cross-RAG, BM25 and Vol-match, scored exactly like the frozen retrieval rows with two configs copied from the
   frozen file: P7's (raw top-50, s of P7) and P5's (top-200 rescaled by predvol, beta 1, s of P5). Skill vs
   Clim-1000, and the paired difference vs P0 (iid and clustered by session date).
2. Direction: hit rate of sign(law mean at h12) against sign(y_h12) (zeros dropped) for every law with a
   non-zero mean (retrieval, FHS, the E27 hybrid) and the always-up rule. The parametric laws are centred at 0 and
   make no call. 95% CIs iid and clustered by session date. Seeds: per-query mean of the per-seed hit indicators.
3. Volatility ranking of each law: Spearman IC between the law's log mean step rms (from lrr) and the realised
   step rms of the 12 future bars, overall and Q4, next to the IC of each vol model on the same queries. Clustered
   CI of the difference vs predvol.

python p2_refs.py <si650_root> --frozen F --pool POOL --split val|test --out DIR
       [--p2-dir <phase2_final out, for P0 and the finalists' lrr>] [--p0-e25 <round6/e25, E11 only>]
       [--score-name NAME] [--runs-dirs ...] [--extra-vol FILE] [--subset all|B]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_common import E11, bar_perquery, clim_scores, law_terms, step_rms_paths, unit_law  # noqa: E402
from retrieval_metrics import cross_rag_vectors  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("--frozen", required=True)
ap.add_argument("--pool", required=True)
ap.add_argument("--split", default="val")
ap.add_argument("--out", required=True)
ap.add_argument("--p2-dir", help="phase2_final output on the same pool (P0 per-query scores and lrr)")
ap.add_argument("--p0-e25", help="E11 only: take P0's per-query ES from the E25 bar npz instead")
ap.add_argument("--score-name", default="scores_esval.parquet")
ap.add_argument("--runs-dirs", nargs="*")
ap.add_argument("--volfc-dir")
ap.add_argument("--extra-vol")
ap.add_argument("--subset", default="all", choices=["all", "B"], help="B = the E11 report half")
ap.add_argument("--n-boot", type=int, default=2000)
cli = ap.parse_args()
t0 = time.time()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)
assert not (out / "refs_summary.csv").exists(), f"{out} already holds results"


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


FZ = json.loads(Path(cli.frozen).expanduser().read_text())
fin = FZ["finalists"]
R = Path("~/learned_retriever/runs").expanduser()
runs_dirs = cli.runs_dirs or [str(R / d) for d in FZ["runs_dirs"]]
volfc = cli.volfc_dir or str(R / FZ["volfc_dir"])
xvol = cli.extra_vol or str(R / FZ["extra_vol"])
pool = Path(cli.pool).expanduser()
E = E11(cli.si650_root, pool / "processed", volfc, 0, extra_vol=xvol, split=cli.split)
nq, yQ = E.nq, E.yQ
keep = np.ones(nq, bool) if cli.subset == "all" else ~E.isA
SUBS = {"all": keep, "Q4": keep & E.q4}
log(f"{nq} queries, {int(keep.sum())} kept ({int((keep & E.q4).sum())} Q4)")

# Clim-1000, as phase2_final
CLIM = dict(zip(("es", "crps"), clim_scores(E)))

# P0 per query (the primary bar), for the differences
P0 = FZ["primary_bar"]
p2 = None
if cli.p2_dir:
    p2 = np.load(Path(cli.p2_dir).expanduser() / "phase2_perquery.npz", allow_pickle=True)
    assert (p2["query_id"] == E.qids).all()
    assert np.allclose(p2["clim_es"], CLIM["es"])
    P0_ES = p2[f"{P0}|es|s0"]
elif cli.p0_e25:
    b = bar_perquery(cli.p0_e25, "es all")
    assert b["config"] == fin[P0]["config"] and abs(b["s"] - fin[P0]["s"]) < 1e-9, b["config"]
    P0_ES = b["es"]
    assert len(P0_ES) == nq
else:
    P0_ES = None

codes, uniq = pd.factorize(E.day)
G_ = len(uniq)
IDX = np.random.default_rng(9651).integers(0, G_, (cli.n_boot, G_))
IID = np.random.default_rng(9652).integers(0, nq, (cli.n_boot, nq))


def boot(dd, msk):
    """(iid 95% CI, clustered 95% CI) of the mean of dd over msk."""
    s = np.bincount(codes[msk], weights=dd[msk], minlength=G_)
    c = np.bincount(codes[msk], minlength=G_).astype(np.float64)
    bc = s[IDX].sum(1) / c[IDX].sum(1)
    w = msk.astype(np.float64)
    bi = np.array([(dd[i] * w[i]).sum() / w[i].sum() for i in IID])
    q = lambda b_: (float(np.quantile(b_, 0.025)), float(np.quantile(b_, 0.975)))
    return q(bi), q(bc)


def skill(v, met, msk):
    return 1 - v[msk].mean() / CLIM[met][msk].mean()


sig = E.sig("predvol")
y12 = yQ[:, -1]
ystep_lr = np.log(step_rms_paths(yQ) + 1e-7)

# ---- score matrices of the reference retrievers
ref_mats = {}
ts_file = pool / "baselines" / "scores_tsrag.parquet"
if ts_file.exists():
    b = pd.read_parquet(ts_file)
    b = E.lab[["query_id", "candidate_id"]].merge(b, on=["query_id", "candidate_id"], how="left", validate="1:1")
    assert b["TS-RAG (price)"].notna().all()
    ref_mats["TS-RAG (price)"] = b["TS-RAG (price)"].to_numpy().reshape(nq, E.k)
ep_dir = Path(cli.si650_root).expanduser() / "data/processed/episodes/q12_h12"
W_cr = cross_rag_vectors(np.load(ep_dir / "features_raw.npy", mmap_mode="r")[:, :, 0])
ref_mats["Cross-RAG"] = (W_cr[E.Q][:, None, :] * W_cr[E.C]).sum(-1)
del W_cr
ref_mats["BM25"] = E.score_matrix("BM25", baselines_dir=pool / "baselines")[0]
ref_mats["Vol-match"] = E.score_matrix("Vol-match")[0]
log("reference scores:", list(ref_mats))

# the two configs, copied from the frozen file
CFG = {"raw N50 (P7 config)": dict(N=fin["P7"]["N"], beta=fin["P7"]["beta"], s=fin["P7"]["s"]),
       "b1 N200 (P5 config)": dict(N=fin["P5"]["N"], beta=fin["P5"]["beta"], s=fin["P5"]["s"])}
log("configs:", CFG)

summ, cis = [], []
MEAN12 = {}    # law name -> {seed: (nq,) mean of the law at h12}
LAWLR = {}     # law name -> (nq,) log mean step rms of the law (seed mean)


def law_of(rows, beta):
    return E.y[rows] * ((sig[E.Q][:, None] / sig[rows]) ** beta)[..., None]


for x, mat in ref_mats.items():
    for cn, c in CFG.items():
        rows = E.topn_rows(mat, c["N"])
        X = law_of(rows, c["beta"])
        r = {k: a[0].astype(np.float64) for k, a in law_terms(X, yQ, [c["s"]], center="mean").items()}
        name = f"{x} {cn}"
        MEAN12[name] = {0: X[:, :, -1].mean(1)}
        LAWLR[name] = r["lrr"] + ystep_lr
        row = {"law": name, "kind": "reference"}
        for sub, msk in SUBS.items():
            row[f"es {sub}"] = skill(r["es"], "es", msk)
            row[f"crps {sub}"] = skill(r["crps"], "crps", msk)
            row[f"cov80 {sub}"] = float(r["cov80"][msk].mean())
            row[f"lrr {sub}"] = float(r["lrr"][msk].mean())
            if P0_ES is not None:
                dd = (P0_ES - r["es"]) / CLIM["es"][msk].mean()
                (lo, hi), (clo, chi) = boot(dd, msk)
                cis.append({"law": name, "vs": P0, "metric": "es", "subset": sub, "diff": float(dd[msk].mean()),
                            "lo": lo, "hi": hi, "cl_lo": clo, "cl_hi": chi})
        summ.append(row)
        log(f"  {name}: es all {row['es all']:+.4f} Q4 {row['es Q4']:+.4f}")
        del X

# check of this code path: P5 seed 0 rebuilt here must match phase2_final's per-query ES
if p2 is not None:
    v5 = fin["P5"]
    m5 = E.score_matrix(v5["x"], runs_dirs, cli.score_name, pool / "baselines")
    X5 = law_of(E.topn_rows(m5[0], v5["N"]), v5["beta"])
    e5 = law_terms(X5, yQ, [v5["s"]], center="mean")["es"][0]
    gap = float(np.max(np.abs(e5 - p2["P5|es|s0"])))
    log(f"P5 seed 0 check: max abs gap vs phase2_final {gap:.2e}")
    assert gap < 1e-6
    del X5, m5

# ---- law means of the frozen non-parametric finalists (for direction)
mats = {}


def learned(x):
    if x not in mats:
        mats[x] = E.score_matrix(x, runs_dirs, cli.score_name, pool / "baselines")
    return mats[x]


for name, v in fin.items():
    if v["kind"] == "retr":
        if v["x"] == "FHS":
            rr = {0: E.fhs_rows(500)[:, :v["N"]]}
        else:
            rr = {sd: E.topn_rows(m, v["N"]) for sd, m in learned(v["x"]).items()}
        MEAN12[name] = {sd: law_of(r_, v["beta"])[:, :, -1].mean(1) for sd, r_ in rr.items()}
    elif v["kind"] == "hybrid":
        g = v["gauss"]
        Gm = unit_law(E, g["dist"], g["shape"], M=g["M"], seed=g["rng"])[:, :, -1].astype(np.float64) * \
            (g["s"] * E.sig(g["model"])[E.Q])[:, None]
        g12 = Gm.mean(1)
        X12 = E.y[E.C][:, :, -1] * (sig[E.Q][:, None] / sig[E.C])
        MEAN12[name] = {}
        for sd, sc in learned(v["x"]).items():
            z = (sc - sc.max(1, keepdims=True)) / (v["T"] * sc.std(1, keepdims=True) + 1e-12)
            w = np.exp(z)
            w /= w.sum(1, keepdims=True)
            MEAN12[name][sd] = (1 - v["lambda"]) * (w * X12).sum(1) + v["lambda"] * g12
log("law means done:", list(MEAN12))

# ---- direction
nz = y12 != 0
up = (y12 > 0).astype(np.float64)
drows = []


def add_dir(name, hit_by_seed, note=""):
    seeds = sorted(hit_by_seed)
    h = np.mean([hit_by_seed[s] for s in seeds], 0)
    for sub, msk0 in SUBS.items():
        msk = msk0 & nz
        (lo, hi), (clo, chi) = boot(h, msk)
        dd = h - up
        (dlo, dhi), (dclo, dchi) = boot(dd, msk)
        drows.append({"law": name, "subset": sub, "n": int(msk.sum()), "hit": float(h[msk].mean()),
                      "lo": lo, "hi": hi, "cl_lo": clo, "cl_hi": chi,
                      "hit_minus_always_up": float(dd[msk].mean()), "d_cl_lo": dclo, "d_cl_hi": dchi,
                      "seed_hits": " ".join(f"{float(hit_by_seed[s][msk].mean()):.4f}" for s in seeds), "note": note})


add_dir("always up (constant rule; E24 M1 collapsed to it on val)", {0: up})
for name, d in MEAN12.items():
    add_dir(name, {sd: (np.sign(m) == np.sign(y12)).astype(np.float64) for sd, m in d.items()})
dirdf = pd.DataFrame(drows)
log("direction done")

# ---- volatility ranking (Spearman IC) of the laws and of the vol models on these queries
rv_true = step_rms_paths(yQ)
cand = {f"vol model {m}": E.ls[m][E.Q] for m in
        ("rv_hour", "rv_open", "ewma", "tod", "har", "har_tod", "histgb", "predvol", "predvol_ol") if m in E.ls}
if p2 is not None:
    lrr_keys = {}
    for k in p2.files:
        parts = k.split("|")
        if len(parts) == 3 and parts[1] == "lrr":
            lrr_keys.setdefault(parts[0], []).append(k)
    for nm, ks in lrr_keys.items():
        # seed mean of the law's log rms ratio, plus the realised log step rms = the law's log mean step rms
        cand[f"law {nm}"] = np.mean([p2[k] for k in ks], 0).astype(np.float64) + ystep_lr
cand.update({f"law {k}": v for k, v in LAWLR.items()})
ref_key = "vol model predvol"
NB_IC = min(cli.n_boot, 1000)


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


vrows = []
for sub, msk in SUBS.items():
    ii = np.flatnonzero(msk)
    gi = codes[ii]
    members = [ii[gi == g] for g in range(G_)]
    rs = np.random.default_rng(9653)
    bidx = [np.concatenate([members[g] for g in rs.integers(0, G_, G_)]) for _ in range(NB_IC)]
    base_b = np.array([spearman(cand[ref_key][b_], rv_true[b_]) for b_ in bidx]) if ref_key in cand else None
    for nm, v in cand.items():
        assert np.isfinite(v[msk]).all(), nm
        ic = spearman(v[msk], rv_true[msk])
        rr = {"forecast": nm, "subset": sub, "n": int(msk.sum()), "ic": ic}
        if base_b is not None and nm != ref_key:
            bb = np.array([spearman(v[b_], rv_true[b_]) for b_ in bidx]) - base_b
            rr.update({"ic_minus_predvol": ic - spearman(cand[ref_key][msk], rv_true[msk]),
                       "cl_lo": float(np.quantile(bb, 0.025)), "cl_hi": float(np.quantile(bb, 0.975))})
        vrows.append(rr)
    log(f"IC done for {sub}")
vdf = pd.DataFrame(vrows)

pd.DataFrame(summ).to_csv(out / "refs_summary.csv", index=False, float_format="%.8f")
pd.DataFrame(cis).to_csv(out / "refs_ci.csv", index=False, float_format="%.8f")
dirdf.to_csv(out / "direction.csv", index=False, float_format="%.6f")
vdf.to_csv(out / "law_volic.csv", index=False, float_format="%.6f")
pd.set_option("display.width", 250)
print(pd.DataFrame(summ).to_string(index=False))
print(pd.DataFrame(cis).to_string(index=False))
print(dirdf.to_string(index=False))
print(vdf.to_string(index=False))
log("done")
