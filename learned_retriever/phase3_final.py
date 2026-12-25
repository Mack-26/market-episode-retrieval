"""Phase-3 final: the frozen set-level rows (runs/round9/phase3_frozen.json) on one pool, then tables and T1-T4.

Pools (--pool):
  val     official labelled val pool (round 8/9 pool; used to check this code reproduces the round-9 curves)
  val2    runs/round5/es_pool_val2 (val; FHS and a few references only)
  test    official labelled test pool (1,000 queries) - primary
  estest  the E19 test ES pool (runs/final/es_pool_test, its query/candidate pairs and baseline score inputs only)

The rows are exactly the frozen references: plain top-10s, their val-A-tuned set versions, F1 (PredVol kernel
+wk0.5), F2 (r2_es_obs +wsnat), Pool-herd, Random (closed form) and FHS (10 random train futures per query,
rng 9652 + query index; rescaled view scales them like pool members). Selectors and the metric come unchanged from
setlevel.py / setlevel_r9.py. Learned scores: val = the run's stored scores.parquet; test = runs/final3/runs/<run>/
scores.parquet (rescored once with train.py --score-from --final-dir); estest = .../scores_estest3.parquet.

  python phase3_final.py curves <out> --pool val|val2|test|estest [--procs 8] [--nq N]
  python phase3_final.py check  <val_curves_dir> <out>          compare with the stored round-8/9 curves and tables
  python phase3_final.py tables <curves_dir> <out> [--valB]      tables, CIs, T1-T4 (10,000 cluster resamples)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from setlevel import K, KEY, R, VIEWS, baseline_scores, es_curve, load_base, pool_mats
from setlevel_r9 import VAL2, baselines_on, compute, val2_base, vol_dists

F3 = R / "final3"
ESTEST = R / "final/es_pool_test"
POOL = "Pool-herd (query-blind)"
FHS = "FHS (10 train futures)"
F1 = "PredVol kernel +wk0.5"
F2 = "r2_es_obs [original] +wsnat"
FLAT = "Flat-future prior"
VOB = {"raw": F1, "resc": "PredVol-match +herd400"}
SCORE_TEST = "scores_estest3.parquet"

# learned families: name [labels] -> run folder stem under runs/
FAMS = {
    "r4_symctx_orglv [original]": "round4/r4_symctx_orglv_original",
    "r6_std_law [original]": "round6/r6_std_law_original",
    "r2_es_obs [original]": "round2/r2_es_obs_original",
    "r9_es_raw [original]": "round9/e37/r9_es_raw_original",
    "r9_es_resc [original]": "round9/e37/r9_es_resc_original",
    "r1_prior [original]": "round1/r1_prior_original",
    "r1_prior [scalefree]": "round1/r1_prior_scalefree",
}
# the label-set 'aware' picks (plain top-10, only used by p3_labels.py)
AWARE = {
    "r2_resid_lam [original]": "round2/r2_resid_lam_original",
    "r2_resid_sm [scalefree]": "round2/r2_resid_sm_scalefree",
    "r1_fa [original]": "round1/r1_fa_original",
    "r1_fa [scalefree]": "round1/r1_fa_scalefree",
    "r1_fa_noctx [original]": "round1/r1_fa_noctx_original",
}
PLAIN = ["BM25", "Vol-match", "PredVol-match", "TS-RAG (price)", "Cross-RAG", "Calm prior", FLAT, "Hub-shape prior"]
# set versions, frozen (raw pick, resc pick) from e36_tuning.json; every entry is computed in both views
SETS = {
    "BM25": [("herd", 250), ("wr", 400)],
    "Vol-match": [("herd", 300), ("wr", 400)],
    "PredVol-match": [("herd", 250), ("herd", 400)],
    "TS-RAG (price)": [("herd", 250), ("herd", 400)],
    "Cross-RAG": [("herd", 400), ("herd", 300)],
    "r4_symctx_orglv [original]": [("herd", 200), ("herd", 400), ("herd", 50)],
    "r6_std_law [original]": [("wr", 50), ("herd", 200)],
    "r2_es_obs [original]": [("ws", "nat"), ("ws", 2.0)],
    "r9_es_raw [original]": [("ws", "nat")],
    "r9_es_resc [original]": [("herd", 250)],
}
# which entry is the val-A-tuned one in each view (for the tables)
TUNED = {"raw": ["BM25 +herd250", "Vol-match +herd300", "PredVol-match +herd250", "TS-RAG (price) +herd250",
                 "Cross-RAG +herd400", "r4_symctx_orglv [original] +herd200", "r4_symctx_orglv [original] +herd50",
                 "r6_std_law [original] +wr50", F2, "r9_es_raw [original] +wsnat", F1],
         "resc": ["BM25 +wr400", "Vol-match +wr400", "PredVol-match +herd400", "TS-RAG (price) +herd400",
                  "Cross-RAG +herd300", "r4_symctx_orglv [original] +herd400", "r4_symctx_orglv [original] +herd50",
                  "r6_std_law [original] +herd200", "r2_es_obs [original] +ws2.0", "r9_es_resc [original] +herd250"]}


def lab_name(base, kind, par):
    return f"{base} +{kind}{par}"


def score_file(stem, seed, pool):
    run = R / f"{stem}_s{seed}"
    if pool == "val":
        return run / "scores.parquet"
    if pool == "test":
        return F3 / "runs" / run.name / "scores.parquet"
    if pool == "estest":
        return F3 / "runs" / run.name / SCORE_TEST
    raise ValueError(pool)


def learned_cols(lab, fams, pool):
    """{'name [labels] sN': scores on lab's pairs} for every seed of every family."""
    cols = {}
    for name, stem in fams.items():
        for s in range(3):
            meta = json.loads((R / f"{stem}_s{s}" / "run.json").read_text())
            assert f"{meta['name']} [{meta['labels']}]" == name and int(meta["seed"]) == s, (name, s)
            f = score_file(stem, s, pool)
            v = lab[KEY].merge(pd.read_parquet(f), on=KEY, how="left", validate="1:1")["score"].to_numpy()
            assert np.isfinite(v).all(), f
            cols[f"{name} s{s}"] = v.astype(np.float64)
    return cols


def pool_data(pool):
    """d (load_base) and the pool pairs in the layout setlevel_r9.compute expects."""
    if pool in ("val", "test"):
        d = load_base(pool)
        return d, d["lab"]
    d = load_base("val")
    if pool == "val2":
        return d, val2_base(d)
    lab = pd.read_parquet(ESTEST / "processed/labels/q12_h12/labels.parquet", columns=KEY + ["query_split"])
    assert (lab.query_split == "test").all()
    lab["qr"] = d["row"][lab.query_id].to_numpy()
    lab["cr"] = d["row"][lab.candidate_id].to_numpy()
    assert (d["ep"].split.to_numpy()[lab.qr] == "test").all()
    return d, lab


def base_cols(d, lab, pool):
    if pool in ("val", "test"):
        return baseline_scores(d)          # the stored TS-RAG / BM25 files cover the val and test label pools
    if pool == "val2":
        return baselines_on(d, lab, VAL2 / "baselines/scores_bm25.parquet")
    S = baselines_on(d, lab, ESTEST / "baselines/scores_bm25.parquet")
    t = pd.read_parquet(ESTEST / "baselines/scores_tsrag.parquet", columns=KEY + ["TS-RAG (price)"])
    S["TS-RAG (price)"] = lab[KEY].merge(t, on=KEY, how="left", validate="1:1")["TS-RAG (price)"].to_numpy(np.float64)
    # hub prior, same definition as setlevel.baseline_scores
    Y, train = d["Y"], d["train"]
    rms = np.sqrt((Y ** 2).mean(1))
    U = np.where(rms[:, None] > 0, Y / np.where(rms > 0, rms, 1)[:, None], 0.0)
    S["Hub-shape prior"] = U[lab.cr.to_numpy()] @ U[train].mean(0)
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    return S


def entries(cols, pool):
    ent = []
    if pool == "val2":
        # val2 only needs the references FHS is compared with
        for c in ("BM25", "PredVol-match", FLAT, "Calm prior"):
            ent.append((c, c, "top", None))
        ent.append((F1, "PredVol kernel", "wk", 0.5))
        ent.append(("PredVol-match +herd400", "PredVol-match", "herd", 400))
        return ent
    for c in PLAIN:
        ent.append((c, c, "top", None))
    for name in FAMS:
        for s in range(3):
            ent.append((f"{name} s{s}", f"{name} s{s}", "top", None))
    for base, lst in SETS.items():
        for kind, par in lst:
            if base in cols:
                ent.append((lab_name(base, kind, par), base, kind, par))
            else:
                for s in range(3):
                    ent.append((lab_name(base, kind, par) + f" s{s}", f"{base} s{s}", kind, par))
    ent.append((F1, "PredVol kernel", "wk", 0.5))
    return ent


def fhs_curves(d, lab, nq=None):
    """FHS: 10 distinct train futures per query, rng 9652 + query index; ES@k in both views."""
    groups = list(lab.groupby("query_id", sort=False).indices.values())
    if nq:
        groups = groups[:nq]
    tr = np.flatnonzero(d["train"])
    Y, ls = d["Y"], d["ls"]
    qr_all = lab.qr.to_numpy()
    es = np.empty((len(groups), 2, K))
    rows = np.empty((len(groups), K), np.int64)
    for qi, ix in enumerate(groups):
        qr = qr_all[ix[0]]
        c = tr[np.random.default_rng(9652 + qi).choice(len(tr), K, replace=False)]
        rows[qi] = c
        for v, view in enumerate(VIEWS):
            X = Y[c] if view == "raw" else Y[c] * np.exp(ls[qr] - ls[c])[:, None]
            D, dy = pool_mats(X, Y[qr])
            es[qi, v] = es_curve(np.arange(K), dy, D)
    return es, rows


def curves(out, pool, procs, nq):
    out = Path(out)
    if pool in ("test", "estest"):
        assert not (out / "curves.npz").exists(), f"{out} already holds test curves"
    d, lab = pool_data(pool)
    cols = base_cols(d, lab, pool)
    if pool != "val2":
        cols.update(learned_cols(lab, FAMS, pool))
    dist = {"PredVol kernel": vol_dists(d, lab.qr.to_numpy(), lab.cr.to_numpy())["PredVol kernel"]}
    ent = entries(cols, pool)
    for _, c, kind, _ in ent:
        assert c in cols or c in dist, c
    compute(out, d, lab, cols, dist, ent, procs, nq)
    es, rows = fhs_curves(d, lab, nq)
    np.savez_compressed(out / "fhs.npz", es=es, rows=rows)
    (out / "pool.json").write_text(json.dumps({"pool": pool, "queries": int(len(es)), "entries": len(ent)}))
    print(f"FHS done: {len(es)} queries", flush=True)


# ---------- check against the stored round-8/9 val curves ----------

def check(vdir, out):
    vdir, out = Path(vdir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(vdir / "curves.npz")
    labels = json.loads((vdir / "entries.json").read_text())["labels"]
    mine = {l: z["es"][i] for i, l in enumerate(labels)}
    rep = {"compared": 0, "max_abs_diff": 0.0, "missing": [], "per_source": {}}
    srcs = [R / "round8/e34", R / "round9/e36", R / "round9/e37/curves"]
    for src in srcs:
        zz = np.load(src / "curves.npz")
        ll = json.loads((src / "entries.json").read_text())["labels"]
        q = pd.read_parquet(src / "queries.parquet")
        qm = pd.read_parquet(vdir / "queries.parquet")
        assert (q.query_id.to_numpy() == qm.query_id.to_numpy()).all()
        mx = max(float(np.abs(zz["rnd"] - z["rnd"]).max()), float(np.abs(zz["orc"] - z["orc"]).max()))
        n = 0
        for i, l in enumerate(ll):
            if l in mine:
                mx = max(mx, float(np.abs(zz["es"][i] - mine[l]).max()))
                n += 1
        rep["per_source"][src.name] = {"entries": n, "max_abs_diff": mx}
        rep["compared"] += n
        rep["max_abs_diff"] = max(rep["max_abs_diff"], mx)
    have = set()
    for src in srcs:
        have |= set(json.loads((src / "entries.json").read_text())["labels"])
    rep["missing"] = [l for l in labels if l not in have]
    # r9_summary / r9_ci rows for F1 (Vol-only best), F2, Pool-herd and Flat, rebuilt with r9_tables' bootstrap
    from retrieval_metrics import paired_boot_cluster
    qm = pd.read_parquet(vdir / "queries.parquet")
    info = json.loads((vdir / "entries.json").read_text())
    rnd, orc = z["rnd"], z["orc"]
    ES = seed_avg(mine)
    gap = rnd - orc
    scale = np.maximum(qm.rv.to_numpy(), info["floor"])[:, None, None]
    inA, inB = split_ab(qm)
    day, Q = qm.session_date.to_numpy(), qm.Q.to_numpy()
    nes = lambda n: (rnd - ES[n]) / gap
    ses = lambda n: (rnd - ES[n]) / scale
    summ = pd.read_csv(R / "round9/e36/r9_summary.csv")
    ci = pd.read_csv(R / "round9/e36/r9_ci.csv")
    old_name = {F1: "Vol-only best", F2: "r2_es_obs [original] +ws*", POOL: POOL, FLAT: FLAT}
    diffs = []
    for n, on in old_name.items():
        r = summ[(summ.view == "raw") & (summ.method == on)].iloc[0]
        new = {"nES10": nes(n)[inB, 0, 9].mean(), "sES10": ses(n)[inB, 0, 9].mean(),
               "nES10_ratio_sums": (rnd[inB, 0, 9] - ES[n][inB, 0, 9]).sum() / gap[inB, 0, 9].sum(),
               "nES10_Q1": nes(n)[inB & (Q == 1), 0, 9].mean(), "nES10_Q4": nes(n)[inB & (Q == 4), 0, 9].mean()}
        for k, v in new.items():
            diffs.append({"row": f"summary {on} {k}", "old": float(r[k]), "new": float(v), "diff": float(v - r[k])})
    for n, ref in ((F1, POOL), (F2, F1)):
        on, oref = old_name[n], old_name[ref]
        for sub, mk in (("all", inB), ("Q1", inB & (Q == 1)), ("Q4", inB & (Q == 4))):
            for sc, f in (("nES", nes), ("sES", ses)):
                mu, lo, hi = paired_boot_cluster(f(n)[mk, 0, 9] - f(ref)[mk, 0, 9], day[mk], n_boot=2000, seed=650)
                r = ci[(ci.view == "raw") & (ci.method == on) & (ci.ref == oref) & (ci.subset == sub) & (ci.score == sc)].iloc[0]
                for k, v in (("diff", mu), ("lo", lo), ("hi", hi)):
                    diffs.append({"row": f"ci {on} - {oref} {sub} {sc} {k}", "old": float(r[k]), "new": v,
                                  "diff": v - float(r[k])})
    dd = pd.DataFrame(diffs)
    dd.to_csv(out / "check_r9_rows.csv", index=False)
    rep["r9_rows_compared"] = len(dd)
    rep["r9_rows_max_abs_diff"] = float(dd["diff"].abs().max())
    rep["r9_rows_exact"] = bool((dd["diff"] == 0).all())
    (out / "check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


# ---------- tables ----------

def seed_avg(es_by_label):
    base = {}
    for l, x in es_by_label.items():
        base.setdefault(re.sub(r" s\d+$", "", l), []).append(x)
    return {k: np.mean(v, 0) for k, v in base.items()}


def split_ab(qm):
    dates = np.sort(qm.session_date.unique())
    perm = np.random.default_rng(8).permutation(dates)
    inA = qm.session_date.isin(set(perm[: len(perm) // 2])).to_numpy()
    return inA, ~inA


def boot(d, groups, n_boot=10000, seed=9651):
    """Paired cluster bootstrap over session dates: mean, 95% CI, and the resampled means."""
    d = np.asarray(d, np.float64)
    ok = ~np.isnan(d)            # nDCG is undefined for a query without relevant candidates; drop it like paired_boot_cluster
    d, groups = d[ok], np.asarray(groups)[ok]
    codes, uniq = pd.factorize(groups)
    G = len(uniq)
    s = np.bincount(codes, weights=d, minlength=G)
    n = np.bincount(codes, minlength=G).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, G, (n_boot, G))
    b = s[idx].sum(1) / n[idx].sum(1)
    return float(d.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975)), b


def tables(cdir, out, valB=False):
    cdir, out = Path(cdir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(cdir / "curves.npz")
    info = json.loads((cdir / "entries.json").read_text())
    qm = pd.read_parquet(cdir / "queries.parquet")
    pool = json.loads((cdir / "pool.json").read_text())["pool"]
    by = {l: z["es"][i] for i, l in enumerate(info["labels"])}
    seeds = {l: x for l, x in by.items() if re.search(r" s\d+$", l)}
    ES = seed_avg(by)
    ES[FHS] = np.load(cdir / "fhs.npz")["es"]
    rnd, orc = z["rnd"], z["orc"]
    ES["Random"] = rnd
    gap = rnd - orc
    scale = np.maximum(qm.rv.to_numpy(), info["floor"])[:, None, None]
    Q = qm.Q.to_numpy()
    day = qm.session_date.to_numpy()
    mask = split_ab(qm)[1] if valB else np.ones(len(qm), bool)
    tag = "val-B" if valB else pool

    def nes(x):
        return (rnd - x) / gap

    def ses(x):
        return (rnd - x) / scale

    names = list(ES)
    rows, ci_rows, cur = [], [], []
    for v, view in enumerate(VIEWS):
        refs = [r for r in (POOL, VOB[view], FLAT) if r in ES]
        for n in names:
            x = ES[n]
            r = {"pool": tag, "view": view, "method": n, "tuned_for_view": n in TUNED[view],
                 "queries": int(mask.sum()), "nES10": nes(x)[mask, v, 9].mean(),
                 "nES10_median": float(np.median(nes(x)[mask, v, 9])),
                 "nES10_ratio_sums": (rnd[mask, v, 9] - x[mask, v, 9]).sum() / gap[mask, v, 9].sum(),
                 "sES10": ses(x)[mask, v, 9].mean()}
            for q in (1, 4):
                m = mask & (Q == q)
                r[f"nES10_Q{q}"] = nes(x)[m, v, 9].mean()
                r[f"sES10_Q{q}"] = ses(x)[m, v, 9].mean()
                r[f"nES10_ratio_Q{q}"] = (rnd[m, v, 9] - x[m, v, 9]).sum() / gap[m, v, 9].sum()
            rows.append(r)
            cur.append({"pool": tag, "view": view, "method": n,
                        **{f"k{k}": nes(x)[mask, v, k - 1].mean() for k in range(1, K + 1)},
                        **{f"sES_k{k}": ses(x)[mask, v, k - 1].mean() for k in range(1, K + 1)}})
            if n == "Random":
                continue
            for ref in refs:
                if ref == n:
                    continue
                for sub, m in (("all", mask), ("Q4", mask & (Q == 4))):
                    for sc, f in (("nES", nes), ("sES", ses)):
                        mu, lo, hi, _ = boot(f(x)[m, v, 9] - f(ES[ref])[m, v, 9], day[m])
                        ci_rows.append({"pool": tag, "view": view, "method": n, "ref": ref, "subset": sub,
                                        "score": sc, "diff": mu, "lo": lo, "hi": hi})
    summ = pd.DataFrame(rows)
    ci = pd.DataFrame(ci_rows)
    summ.to_csv(out / "p3_summary.csv", index=False)
    ci.to_csv(out / "p3_ci.csv", index=False)
    pd.DataFrame(cur).to_csv(out / "p3_curve.csv", index=False)
    # per seed (raw and resc) for the learned entries
    srows = []
    for l, x in seeds.items():
        for v, view in enumerate(VIEWS):
            srows.append({"pool": tag, "view": view, "entry": l, "nES10": nes(x)[mask, v, 9].mean(),
                          "nES10_ratio_sums": (rnd[mask, v, 9] - x[mask, v, 9]).sum() / gap[mask, v, 9].sum(),
                          "sES10": ses(x)[mask, v, 9].mean()})
    pd.DataFrame(srows).to_csv(out / "p3_seeds.csv", index=False)
    tests = {}
    if pool != "val2":
        tests = run_tests(ES, seeds, nes, ses, mask, day, Q)
        (out / "p3_tests.json").write_text(json.dumps(tests, indent=1))
    write_md(out, tag, summ, ci, pd.DataFrame(cur), tests)
    print((out / "p3_tables.md").read_text())


def run_tests(ES, seeds, nes, ses, mask, day, Q):
    """T1-T3 (raw, k = 10, one-sided, Holm) and T4 (rescaled, descriptive)."""
    def one(a, b, margin, sc, v=0, m=None):
        m = mask if m is None else m
        f = nes if sc == "nES" else ses
        mu, lo, hi, bs = boot(f(a)[m, v, 9] - f(b)[m, v, 9], day[m])
        return {"diff": mu, "lo95": lo, "hi95": hi, "lo_one_sided_95": float(np.quantile(bs, .05)),
                "margin": margin, "p_one_sided": float(np.mean(bs <= margin))}

    T = {"T1": {"claim": "F1 - Pool-herd > 0", "parts": {sc: one(ES[F1], ES[POOL], 0.0, sc) for sc in ("nES", "sES")}},
         "T2": {"claim": "F2 - F1 > -0.010 nES and > -0.015 sES",
                "parts": {"nES": one(ES[F2], ES[F1], -0.010, "nES"), "sES": one(ES[F2], ES[F1], -0.015, "sES")}},
         "T3": {"claim": "Pool-herd - Flat > 0 and F1 - Flat > 0",
                "parts": {f"{a} - Flat {sc}": one(ES[x], ES[FLAT], 0.0, sc)
                          for a, x in (("Pool-herd", POOL), ("F1", F1)) for sc in ("nES", "sES")}}}
    for t in T.values():
        t["p"] = max(p["p_one_sided"] for p in t["parts"].values())   # intersection-union: every part must pass
    order = sorted(T, key=lambda k: T[k]["p"])
    still = True
    for i, k in enumerate(order):
        thr = 0.05 / (len(order) - i)
        T[k]["holm_threshold"] = thr
        still = still and T[k]["p"] <= thr
        T[k]["pass"] = bool(still)
    # secondary / descriptive
    T["T2_per_seed"] = {f"s{s}": {sc: one(seeds[f"{F2} s{s}"], ES[F1], mg, sc) for sc, mg in (("nES", -0.010), ("sES", -0.015))}
                        for s in range(3)}
    T["T2_superiority_secondary"] = {sc: one(ES[F2], ES[F1], 0.0, sc) for sc in ("nES", "sES")}
    T["T3_at_k1_descriptive"] = {}
    for a, x in (("Pool-herd", POOL), ("F1", F1)):
        mu, lo, hi, _ = boot(nes(ES[x])[mask, 0, 0] - nes(ES[FLAT])[mask, 0, 0], day[mask])
        T["T3_at_k1_descriptive"][f"{a} - Flat nES@1"] = {"diff": mu, "lo95": lo, "hi95": hi}
    T["T4_resc_minus_PoolHerd"] = {}
    for n in ES:
        if n in (POOL, "Random"):
            continue
        r = {}
        for sc in ("nES", "sES"):
            o = one(ES[n], ES[POOL], 0.0, sc, v=1)
            r[sc] = {k: o[k] for k in ("diff", "lo95", "hi95")}
        r["beats_by_more_than_0.01_nES"] = bool(r["nES"]["lo95"] > 0.01)
        T["T4_resc_minus_PoolHerd"][n] = r
    return T


def write_md(out, tag, summ, ci, cur, tests):
    def c(view, n, ref, sub="all", sc="nES"):
        r = ci[(ci.view == view) & (ci.method == n) & (ci.ref == ref) & (ci.subset == sub) & (ci.score == sc)]
        if not len(r):
            return "–"
        r = r.iloc[0]
        return f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"

    md = [f"Pool: {tag}, {int(summ.queries.iloc[0])} queries. CIs: paired cluster bootstrap over session dates, "
          f"10,000 resamples, rng 9651.\n"]
    for view in VIEWS:
        s = summ[summ.view == view].sort_values("nES10", ascending=False)
        md.append(f"\n### {view} view, k = 10 (* = val-A-tuned entry for this view)\n")
        md.append("| Method | nES@10 | ratio of sums | sES@10 | Q1 nES | Q4 nES | Q4 sES | vs Pool-herd nES | vs Pool-herd sES "
                  f"| vs VOB ({VOB[view]}) nES | vs VOB sES | vs Flat nES | vs Flat sES | Q4 vs Pool-herd nES | Q4 vs Pool-herd sES "
                  "| Q4 vs Flat nES |")
        md.append("|---" * 16 + "|")
        for r in s.itertuples():
            nm = r.method + (" *" if r.tuned_for_view else "")
            md.append(f"| {nm} | {r.nES10:.3f} | {r.nES10_ratio_sums:.3f} | {r.sES10:.3f} | {r.nES10_Q1:.3f} | "
                      f"{r.nES10_Q4:.3f} | {r.sES10_Q4:.3f} | {c(view, r.method, POOL)} | {c(view, r.method, POOL, sc='sES')} | "
                      f"{c(view, r.method, VOB[view])} | {c(view, r.method, VOB[view], sc='sES')} | {c(view, r.method, FLAT)} | "
                      f"{c(view, r.method, FLAT, sc='sES')} | {c(view, r.method, POOL, 'Q4')} | "
                      f"{c(view, r.method, POOL, 'Q4', 'sES')} | {c(view, r.method, FLAT, 'Q4')} |")
    keep = [POOL, F1, F2, FLAT, FHS, "Random", "Calm prior", "PredVol-match", "BM25", "r4_symctx_orglv [original] +herd200",
            "r9_es_raw [original] +wsnat", "PredVol-match +herd400"]
    md.append("\n### k curve, mean nES@k\n")
    md.append("| view | Method | " + " | ".join(f"k={k}" for k in range(1, K + 1)) + " |")
    md.append("|---" * (K + 2) + "|")
    for r in cur.itertuples():
        if r.method in keep:
            md.append(f"| {r.view} | {r.method} | " + " | ".join(f"{getattr(r, f'k{k}'):.3f}" for k in range(1, K + 1)) + " |")
    if tests:
        md.append("\n### Pre-registered tests (raw, k = 10, one-sided, Holm over T1-T3)\n")
        md.append("| Test | part | diff | 95% CI | one-sided 95% lower | margin | p | Holm thr | pass |")
        md.append("|---" * 9 + "|")
        for t in ("T1", "T2", "T3"):
            for k, p in tests[t]["parts"].items():
                md.append(f"| {t} | {k} | {p['diff']:+.4f} | [{p['lo95']:+.4f}, {p['hi95']:+.4f}] | {p['lo_one_sided_95']:+.4f} | "
                          f"{p['margin']:+.3f} | {p['p_one_sided']:.4f} | {tests[t]['holm_threshold']:.4f} | "
                          f"{'PASS' if tests[t]['pass'] else 'fail'} |")
        md.append("\nT2 per seed (F2 seed - F1): " + "; ".join(
            f"{s}: nES {v['nES']['diff']:+.4f} [{v['nES']['lo95']:+.4f}, {v['nES']['hi95']:+.4f}], sES {v['sES']['diff']:+.4f} "
            f"[{v['sES']['lo95']:+.4f}, {v['sES']['hi95']:+.4f}]" for s, v in tests["T2_per_seed"].items()))
        sp = tests["T2_superiority_secondary"]
        md.append(f"\nT2 superiority (secondary): nES {sp['nES']['diff']:+.4f} [{sp['nES']['lo95']:+.4f}, {sp['nES']['hi95']:+.4f}], "
                  f"sES {sp['sES']['diff']:+.4f} [{sp['sES']['lo95']:+.4f}, {sp['sES']['hi95']:+.4f}]")
        md.append("\nT3 at k = 1 (descriptive): " + "; ".join(
            f"{k} {v['diff']:+.4f} [{v['lo95']:+.4f}, {v['hi95']:+.4f}]" for k, v in tests["T3_at_k1_descriptive"].items()))
        t4 = tests["T4_resc_minus_PoolHerd"]
        md.append("\n### T4 (rescaled view, every row minus Pool-herd; descriptive)\n")
        md.append("| Method | nES diff [CI] | sES diff [CI] | beats by > 0.01 nES |")
        md.append("|---" * 4 + "|")
        for n, r in sorted(t4.items(), key=lambda kv: -kv[1]["nES"]["diff"]):
            md.append(f"| {n} | {r['nES']['diff']:+.3f} [{r['nES']['lo95']:+.3f}, {r['nES']['hi95']:+.3f}] | "
                      f"{r['sES']['diff']:+.3f} [{r['sES']['lo95']:+.3f}, {r['sES']['hi95']:+.3f}] | "
                      f"{'yes' if r['beats_by_more_than_0.01_nES'] else 'no'} |")
    (out / "p3_tables.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["curves", "check", "tables"])
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--pool", choices=["val", "val2", "test", "estest"], default="val")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--nq", type=int)
    ap.add_argument("--valB", action="store_true")
    x = ap.parse_args()
    if x.mode == "curves":
        curves(x.a, x.pool, x.procs, x.nq)
    elif x.mode == "check":
        check(x.a, x.b)
    else:
        tables(x.a, x.b, x.valB)
