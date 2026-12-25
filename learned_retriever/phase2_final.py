"""Round 7 (E31, and later the phase-2 test run): score the frozen phase-2 finalists once on one ES pool.

Everything comes from the frozen file (configs, spread factors, draws, tests, margins). Nothing is tuned here.
Each finalist's whole law is scored with plain ES / plain CRPS (law_common), skill against Clim-1000 (rng 650);
secondary: cov80 at the law's own 10/90% quantiles, log rms ratio and the herded 10-member product. Learned rows
are the per-query mean over seeds; per-seed numbers are kept for the per-seed checks.

Kinds of finalist (see phase2_frozen.json):
  param    unit paths (law_common.unit_law, M = 1,000, rng 760, as law_eval) x s x sigma_q, centred at 0;
           herded 10 from the first 200 draws (retrieval_metrics.herd_select, as law_eval)
  retr     top-N (or FHS: 500 random train rows of rng 710, first N), rescaled (sigma_q / sigma_c)^beta (predvol),
           s around the member mean; herded 10 with law_common.fast_herd
  hybrid   the E27 law: the whole 500-candidate pool rescaled (beta 1), weights exp(score / (T sd_q)), s around the
           weighted mean, mixed with share lambda of the P0 law (M = 500, rng 770)
  e22      the frozen round-5 E22 config, rebuilt as law_eval --e22-frozen: its 200-member pool as a law (at the
           A-tuned s and at kappa), its herded 10 at kappa (new protocol, Clim-1000) and the old round-5 protocol
           (herded 10 at kappa, fair ES, skill vs the 10-member Climatology)
Tests: clustered paired bootstrap by session date (n_boot resamples), one-sided p-values, Holm at 0.05 over the
frozen list; every learned row must also pass with each seed on its own (same Holm level).

python phase2_final.py <si650_root> --frozen phase2_frozen.json --pool <ES pool root> --score-name NAME --out DIR
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_common import (E11, H, fast_herd, law_spread, law_terms, mix_cross_abs, mix_cross_norm,  # noqa: E402
                        small_terms, step_rms_paths, unit_law, wquant_sorted)
from retrieval_metrics import climatology_rows, ensemble_scores, herd_select  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("--frozen", required=True)
ap.add_argument("--pool", required=True, help="ES pool root (holds processed/ and baselines/)")
ap.add_argument("--score-name", required=True, help="score file of the learned runs on this pool")
ap.add_argument("--runs-dirs", nargs="*", help="default: the frozen file's runs_dirs")
ap.add_argument("--volfc-dir", help="default: the frozen file's volfc_dir")
ap.add_argument("--extra-vol", help="default: the frozen file's extra_vol (must cover this pool's queries)")
ap.add_argument("--split", default="val", help="query split of the pool (val; test only for the gated final run)")
ap.add_argument("--out", required=True)
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--max-queries", type=int, default=0, help="smoke test only")
cli = ap.parse_args()
t0 = time.time()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)
assert not (out / "phase2_summary.csv").exists(), f"{out} already holds results; use a new --out"


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


fz_path = Path(cli.frozen).expanduser()
fz_bytes = fz_path.read_bytes()
FZ = json.loads(fz_bytes)
log("frozen file sha256", hashlib.sha256(fz_bytes).hexdigest())
R = Path("~/learned_retriever/runs").expanduser()
runs_dirs = cli.runs_dirs or [str(R / d) for d in FZ["runs_dirs"]]
volfc = cli.volfc_dir or str(R / FZ["volfc_dir"])
xvol = cli.extra_vol or str(R / FZ["extra_vol"])
pool = Path(cli.pool).expanduser()
E = E11(cli.si650_root, pool / "processed", volfc, cli.max_queries, extra_vol=xvol, split=cli.split)
nq, yQ = E.nq, E.yQ
q4 = E.q4
log(f"{nq} queries ({int(q4.sum())} Q4), {len(set(E.day))} session dates")
S1 = lambda s: np.array([s])

# Clim-1000 and the old 10-member Climatology
cl = E.clim_law()[None]
sp, csp = law_spread(cl)
r = law_terms(np.broadcast_to(cl, (nq,) + cl.shape[1:]), yQ, [1.0], center="mean",
              spread=(np.full(nq, sp[0]), np.full(nq, csp[0])))
CLIM = {"es": r["es"][0].astype(np.float64), "crps": r["crps"][0].astype(np.float64)}
c10 = E.y[climatology_rows(E.train, 10)]
CLIM10_FAIR = ensemble_scores(np.broadcast_to(c10, (nq,) + c10.shape), yQ)["es_fair"]
log("climatologies done")

RES = {}   # name -> metric -> {seed: (nq,) float64}


def put(name, seed, d):
    for k, v in d.items():
        RES.setdefault(name, {}).setdefault(k, {})[seed] = np.asarray(v, dtype=np.float64).reshape(-1)


fin = FZ["finalists"]
mats_cache = {}


def mats_of(x):
    if x not in mats_cache:
        if x == "FHS":
            mats_cache[x] = None
        else:
            mats_cache[x] = E.score_matrix(x, runs_dirs, cli.score_name, pool / "baselines")
            log(f"scores of {x}: seeds {sorted(mats_cache[x])}")
    return mats_cache[x]


# ---- parametric laws, grouped by family so the spread and the herding are done once
par = {k: v for k, v in fin.items() if v["kind"] == "param"}
for dist in sorted({v["dist"] for v in par.values()}):
    for shape in sorted({v["shape"] for v in par.values() if v["dist"] == dist}):
        assert shape == "flat"
        U = unit_law(E, dist, shape, M=1000, seed=760)
        spread = law_spread(U)
        U10 = np.take_along_axis(U[:, :200], herd_select(U[:, :200], 10)[..., None], 1).astype(np.float64)
        for name, v in par.items():
            if v["dist"] != dist or v["shape"] != shape:
                continue
            sq = E.sig(v["model"])[E.Q]
            assert np.isfinite(sq).all(), name
            put(name, 0, {k: a[0] for k, a in law_terms(U, yQ, S1(v["s"]), center="zero", mult=sq, spread=spread).items()})
            put(name, 0, {k: a[0] for k, a in small_terms(U10 * sq[:, None, None], yQ, S1(v["s_h10"]), center="zero").items()})
            log(f"  {name}: {dist} x {v['model']} ({shape}) s {v['s']}")
        del U, U10

sig = E.sig("predvol")
# ---- retrieval / FHS laws
for name, v in fin.items():
    if v["kind"] != "retr":
        continue
    if v["x"] == "FHS":
        rows = {0: E.fhs_rows(500)[:, :v["N"]]}
    else:
        rows = {sd: E.topn_rows(m, v["N"]) for sd, m in mats_of(v["x"]).items()}
    for sd, Rr in rows.items():
        X = E.y[Rr] * ((sig[E.Q][:, None] / sig[Rr]) ** v["beta"])[..., None]
        put(name, sd, {k: a[0] for k, a in law_terms(X, yQ, S1(v["s"]), center="mean").items()})
        X10 = np.take_along_axis(X, fast_herd(X, 10)[..., None], 1)
        put(name, sd, {k: a[0] for k, a in small_terms(X10, yQ, S1(v["s_h10"]), center="mean").items()})
    log(f"  {name}: {v['x']} N{v['N']} b{v['beta']} s {v['s']} (seeds {sorted(rows)})")

# ---- the E27 hybrid
for name, v in fin.items():
    if v["kind"] != "hybrid":
        continue
    g = v["gauss"]
    Gm = unit_law(E, g["dist"], g["shape"], M=g["M"], seed=g["rng"]).astype(np.float64) * \
        (g["s"] * E.sig(g["model"])[E.Q])[:, None, None]
    spG, cspG = law_spread(Gm)
    aG = np.linalg.norm(Gm - yQ[:, None], axis=-1).mean(1)
    caG = np.abs(Gm - yQ[:, None]).mean(1).mean(1)
    Gs = np.sort(Gm, 1)
    Gcum = np.cumsum(Gs, 1)
    srG = step_rms_paths(Gm).mean(1)
    g12 = Gm[:, :, -1]
    ystep_lr = np.log(step_rms_paths(yQ) + 1e-7)
    lam, T, s = v["lambda"], v["T"], v["s"]
    for sd, sc in mats_of(v["x"]).items():
        X = E.y[E.C] * (sig[E.Q][:, None] / sig[E.C])[..., None]
        z = (sc - sc.max(1, keepdims=True)) / (T * sc.std(1, keepdims=True) + 1e-12)
        w = np.exp(z)
        w /= w.sum(1, keepdims=True)
        m = (w[:, :, None] * X).sum(1, keepdims=True)
        spR, cspR = law_spread(X, w)
        Rm = m + s * (X - m)
        aR = (w * np.linalg.norm(Rm - yQ[:, None], axis=-1)).sum(1)
        caR = (w[:, :, None] * np.abs(Rm - yQ[:, None])).sum(1).mean(1)
        srR = (w * step_rms_paths(Rm)).sum(1)
        dRG = mix_cross_norm(Rm, w, Gm)
        cRG = mix_cross_abs(Rm, w, Gs, Gcum)
        both = np.concatenate([Rm[:, :, -1], g12], 1)
        o = np.argsort(both, 1)
        bs = np.take_along_axis(both, o, 1)
        ww = np.concatenate([(1 - lam) * w, np.full(g12.shape, lam / g12.shape[1])], 1)
        ws = np.take_along_axis(ww, o, 1)
        lo, hi = wquant_sorted(bs, ws, 0.1), wquant_sorted(bs, ws, 0.9)
        put(name, sd, {
            "es": (1 - lam) * aR + lam * aG - ((1 - lam) ** 2 * s * spR + lam * (1 - lam) * dRG + lam ** 2 * spG),
            "crps": (1 - lam) * caR + lam * caG - ((1 - lam) ** 2 * s * cspR + lam * (1 - lam) * cRG + lam ** 2 * cspG),
            "cov80": ((yQ[:, -1] >= lo) & (yQ[:, -1] <= hi)).astype(float),
            "lrr": np.log((1 - lam) * srR + lam * srG + 1e-7) - ystep_lr})
        log(f"  {name}: seed {sd} done")
    del Gm, Gs, Gcum

# ---- the frozen E22 config
for name, v in fin.items():
    if v["kind"] != "e22":
        continue
    G = np.cumsum(np.random.default_rng(720).standard_normal((nq, 200, H)) * (v["c_g"] * sig[E.Q][:, None, None]), -1)
    for sd, m_ in mats_of(v["x"]).items():
        Rr = E.topn_rows(m_, 200)
        Xr = E.y[Rr] * ((sig[E.Q][:, None] / sig[Rr]) ** 0.5)[..., None]
        P = np.concatenate([Xr[:, :100], G[:, :100]], 1)
        put(name, sd, {k: a[0] for k, a in law_terms(P, yQ, S1(v["s_law"]), center="mean").items()})
        put(name + " law@kappa", sd, {k: a[0] for k, a in law_terms(P, yQ, S1(v["kappa"]), center="mean").items()})
        M10 = np.take_along_axis(P, fast_herd(P, 10)[..., None], 1)
        put(name, sd, {k: a[0] for k, a in small_terms(M10, yQ, S1(v["s_h10"]), center="mean").items()})
        put(name + " h10@kappa", sd, {"es": small_terms(M10, yQ, S1(v["kappa"]))["es_h10"][0],
                                      "crps": small_terms(M10, yQ, S1(v["kappa"]))["crps_h10"][0]})
        mu = M10.mean(1, keepdims=True)
        put(name + " old protocol", sd, {"es_fair": ensemble_scores(mu + v["kappa"] * (M10 - mu), yQ)["es_fair"]})
    del G
    log(f"  {name} done")

np.savez_compressed(out / "phase2_perquery.npz", query_id=E.qids, clim_es=CLIM["es"], clim_crps=CLIM["crps"],
                    **{f"{n_}|{m_}|s{s_}": v_ for n_, d_ in RES.items() for m_, dd_ in d_.items() for s_, v_ in dd_.items()})

# ---- tables
ALL = np.ones(nq, bool)
SUBS = {"all": ALL, "Q4": q4}


def avg(name, met):
    d = RES[name][met]
    return np.mean([d[s] for s in sorted(d)], 0)


def skill(v, met, msk):
    return 1 - v[msk].mean() / CLIM[met][msk].mean()


summ = []
for name in RES:
    seeds = sorted(RES[name].get("es", RES[name].get("es_fair", {})))
    r = {"finalist": name, "label": fin.get(name.split(" ")[0], {}).get("label", name), "n_seeds": len(seeds)}
    for sub, msk in SUBS.items():
        if "es" in RES[name]:
            r[f"es {sub}"] = skill(avg(name, "es"), "es", msk)
            r[f"crps {sub}"] = skill(avg(name, "crps"), "crps", msk)
            if len(seeds) > 1:
                r[f"es seed sd {sub}"] = float(np.std([skill(RES[name]["es"][s], "es", msk) for s in seeds]))
        if "cov80" in RES[name]:
            r[f"cov80 {sub}"] = float(avg(name, "cov80")[msk].mean())
            r[f"lrr {sub}"] = float(avg(name, "lrr")[msk].mean())
        if "es_h10" in RES[name]:
            r[f"es_h10 {sub}"] = skill(avg(name, "es_h10"), "es", msk)
            r[f"crps_h10 {sub}"] = skill(avg(name, "crps_h10"), "crps", msk)
        if "es_fair" in RES[name]:
            r[f"old-protocol fair ES skill vs Clim-10 {sub}"] = 1 - avg(name, "es_fair")[msk].mean() / CLIM10_FAIR[msk].mean()
    summ.append(r)
summ = pd.DataFrame(summ)
summ.to_csv(out / "phase2_summary.csv", index=False, float_format="%.8f")
log("summary written")

codes, uniq = pd.factorize(E.day)
G_ = len(uniq)
rb = np.random.default_rng(FZ["bootstrap"]["rng"])
IDX = rb.integers(0, G_, (cli.n_boot, G_))          # one set of clustered resamples shared by every comparison
ri = np.random.default_rng(FZ["bootstrap"]["rng"] + 1)
IID = [ri.integers(0, nq, nq) for _ in range(min(cli.n_boot, 2000))]


def boot_cl(dd, msk):
    """Clustered bootstrap means of dd over the rows in msk (whole session dates resampled)."""
    s = np.bincount(codes[msk], weights=dd[msk], minlength=G_)
    c = np.bincount(codes[msk], minlength=G_).astype(np.float64)
    return s[IDX].sum(1) / c[IDX].sum(1)


def boot_iid(dd, msk):
    w = msk.astype(np.float64)
    return np.array([(dd[i] * w[i]).sum() / w[i].sum() for i in IID])


def diff(ref, x, met, msk):
    """per-query skill difference: positive = x is better than ref."""
    return (ref - x) / CLIM[met][msk].mean()


P0 = FZ["primary_bar"]
cis = []
for name in RES:
    if name == P0 or "es" not in RES[name]:
        continue
    for met in ("es", "crps"):
        for sub, msk in SUBS.items():
            dd = diff(avg(P0, met), avg(name, met), met, msk)
            bc, bi = boot_cl(dd, msk), boot_iid(dd, msk)
            seeds = sorted(RES[name][met])
            cis.append({"finalist": name, "vs": P0, "metric": met, "subset": sub, "diff": float(dd[msk].mean()),
                        "lo": float(np.quantile(bi, 0.025)), "hi": float(np.quantile(bi, 0.975)),
                        "cl_lo": float(np.quantile(bc, 0.025)), "cl_hi": float(np.quantile(bc, 0.975)),
                        "seed_diffs": " ".join(f"{float(diff(avg(P0, met), RES[name][met][s], met, msk)[msk].mean()):+.5f}"
                                               for s in seeds)})
pd.DataFrame(cis).to_csv(out / "phase2_ci.csv", index=False, float_format="%.8f")
log("CIs written")

# ---- pre-registered tests, Holm over the frozen list
tests = []
for t in FZ["tests"]:
    msk = SUBS[t["subset"]]
    seeds = sorted(RES[t["a"]]["es"]) if len(RES[t["a"]]["es"]) > 1 else sorted(RES[t["b"]]["es"])

    def pval(da):
        b = boot_cl(da, msk)
        if t["type"] == "noninf":
            return float(np.mean(b <= t["margin"])), b
        if t["type"] == "sup":
            return float(np.mean(b <= 0.0)), b
        return float(max(np.mean(b <= -t["margin"]), np.mean(b >= t["margin"]))), b   # TOST
    # d = skill(a) - skill(b): positive = a is better
    da = diff(avg(t["b"], "es"), avg(t["a"], "es"), "es", msk)
    p, b = pval(da)
    sp_ = []
    for s in seeds:
        a_s = RES[t["a"]]["es"].get(s, avg(t["a"], "es")) if len(RES[t["a"]]["es"]) > 1 else avg(t["a"], "es")
        b_s = RES[t["b"]]["es"].get(s, avg(t["b"], "es")) if len(RES[t["b"]]["es"]) > 1 else avg(t["b"], "es")
        sp_.append(pval(diff(b_s, a_s, "es", msk))[0])
    tests.append({"test": t["id"], "a": t["a"], "b": t["b"], "type": t["type"], "subset": t["subset"],
                  "margin": t.get("margin", 0.0), "diff": float(da[msk].mean()), "p": p, "seed_p": sp_,
                  "cl_lo95": float(np.quantile(b, 0.025)), "cl_hi95": float(np.quantile(b, 0.975)), "boot": b})
order = np.argsort([t["p"] for t in tests], kind="stable")
alive = True
for rank, i in enumerate(order):
    t = tests[i]
    a_ = FZ["holm_alpha"] / (len(tests) - rank)
    t["holm_alpha"] = a_
    t["pass_mean"] = bool(alive and t["p"] <= a_)
    t["pass_seeds"] = bool(all(p_ <= a_ for p_ in t["seed_p"]))
    t["pass"] = t["pass_mean"] and t["pass_seeds"]
    if not t["pass_mean"]:
        alive = False
    b = t.pop("boot")
    if t["type"] == "tost":
        t["bound_at_holm"] = f"[{np.quantile(b, a_):+.5f}, {np.quantile(b, 1 - a_):+.5f}]"
    else:
        t["bound_at_holm"] = f"{np.quantile(b, a_):+.5f}"
tt = pd.DataFrame(tests)
tt["seed_p"] = tt.seed_p.map(lambda v: " ".join(f"{x:.4f}" for x in v))
tt.to_csv(out / "phase2_tests.csv", index=False, float_format="%.8f")
log("tests written")

# ---- drift: per-month skill, and the bar's skill on this pool vs E11-B
mon = pd.Series(E.day).str[:7].to_numpy()
mrows = []
for mo in sorted(set(mon)):
    mm = mon == mo
    rr = {"month": mo, "n": int(mm.sum())}
    for name in FZ["monthly"]:
        rr[name] = skill(avg(name, "es"), "es", mm)
    mrows.append(rr)
pd.DataFrame(mrows).to_csv(out / "phase2_monthly.csv", index=False, float_format="%.8f")
v0 = avg(P0, "es")
drift = []
for sub, msk in SUBS.items():
    s_ = np.bincount(codes[msk], weights=v0[msk], minlength=G_)
    c_ = np.bincount(codes[msk], weights=CLIM["es"][msk], minlength=G_)
    bs_ = 1 - s_[IDX].sum(1) / c_[IDX].sum(1)
    drift.append({"finalist": P0, "subset": sub, "skill_this_pool": skill(v0, "es", msk),
                  "cl_lo": float(np.quantile(bs_, 0.025)), "cl_hi": float(np.quantile(bs_, 0.975)),
                  "skill_E11_B": FZ["finalists"][P0]["E11_B"][f"es {sub}"]})
pd.DataFrame(drift).to_csv(out / "phase2_drift.csv", index=False, float_format="%.8f")
pd.set_option("display.width", 250)
print(summ.to_string(index=False))
print(pd.DataFrame(cis).to_string(index=False))
print(tt.to_string(index=False))
print(pd.DataFrame(mrows).to_string(index=False))
print(pd.DataFrame(drift).to_string(index=False))
log("done")
