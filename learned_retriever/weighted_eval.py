"""Round 6 (E27): do retrieved futures carry shape information? Score-weighted, rescaled retrieval laws.

--part score --x X   For each seed of X: the whole pool of 500 candidates (= the top-500), each future rescaled by
             sigma_q / sigma_c (predvol, beta 1), weights w ∝ exp(score / (T sd_q)), sd_q = the sd of the query's 500
             scores, T in {0.5, 1, 2, inf} (inf = equal weights; then every X gives the same law). Spread factor s
             around the weighted mean, s in law_common.S_GRID. Mixture with the E25 law bar ('es all' cell) at its
             A-tuned scale, M = 500 draws (rng 770), share lambda in {0, .25, .5, .75}:
               ES = (1-l) a_R + l a_G - [(1-l)^2 sp_R + l (1-l) E||R - G|| + l^2 sp_G], the same per horizon for CRPS.
             X = FHS: 500 random train futures (rng 710, as E25), rescaled the same way, T = inf only.
--part tables  pre-registered selection: tune s on E11-A by plain ES all (seed mean per query) for every
             (X, T, lambda); keep configs whose A-Q4 plain ES skill is not below the matched FHS (same lambda and s);
             pick the best on A by plain ES all. Report it on E11-B against the law bar (the 'es all' cell for all,
             'es Q4' for Q4; CRPS against the CRPS cells) and against the matched FHS, iid and clustered CIs,
             per-seed differences.

python weighted_eval.py <si650_root> <pool_processed_dir> <baselines_dir> <volfc_dir> <e25_dir> <out> --part score --x ...
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_common import (E11, H, S_GRID, bar_perquery, clim_scores, law_spread, parse_cfg, step_rms_paths,  # noqa: E402
                        unit_law, wquant_sorted)
from retrieval_metrics import paired_boot, paired_boot_cluster  # noqa: E402

TS = [0.5, 1.0, 2.0, np.inf]
LAMS = [0.0, 0.25, 0.5, 0.75]

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("pool_dir")
ap.add_argument("baselines_dir")
ap.add_argument("volfc_dir")
ap.add_argument("e25_dir")
ap.add_argument("out")
ap.add_argument("--part", choices=["score", "tables"], required=True)
ap.add_argument("--x")
ap.add_argument("--runs-dirs", nargs="*", default=[])
ap.add_argument("--max-queries", type=int, default=0)
ap.add_argument("--seeds", nargs="*", type=int, help="score: only these seeds of X (default all); output gets a _s<seeds> suffix")
cli = ap.parse_args()
t0 = time.time()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


E = E11(cli.si650_root, cli.pool_dir, cli.volfc_dir, cli.max_queries)
nq, yQ = E.nq, E.yQ
e25 = Path(cli.e25_dir).expanduser()
bar = json.loads((e25 / "bar_law.json").read_text())


def cross_abs(R, wr, Gs, Gcum):
    """mean over h of sum_i w_i mean_j |R_ih - G_jh|; Gs (n, M, H) sorted along M, Gcum its cumulative sums."""
    n, N, _ = R.shape
    M = Gs.shape[1]
    tot = np.zeros(n)
    off = 10.0 * np.arange(n)[:, None]
    for h in range(H):
        g = Gs[:, :, h] + off
        r = R[:, :, h] + off
        k = np.searchsorted(g.ravel(), r.ravel()).reshape(n, N) - (np.arange(n) * M)[:, None]
        k = np.clip(k, 0, M)
        cs = np.concatenate([np.zeros((n, 1)), Gcum[:, :, h]], 1)
        below = np.take_along_axis(cs, k, 1)
        total = cs[:, -1:]
        rr = R[:, :, h]
        s = rr * k - below + (total - below) - rr * (M - k)
        tot += (wr * s).sum(1) / M
    return tot / H


def cross_norm(R, wr, G, chunk=100):
    """sum_i w_i mean_j ||R_i - G_j||."""
    n = len(R)
    out_ = np.empty(n)
    for s0 in range(0, n, chunk):
        Ri, Gi = R[s0:s0 + chunk], G[s0:s0 + chunk]
        D2 = (Ri ** 2).sum(-1)[:, :, None] + (Gi ** 2).sum(-1)[:, None, :] - 2 * np.matmul(Ri, Gi.transpose(0, 2, 1))
        out_[s0:s0 + chunk] = (wr[s0:s0 + chunk] * np.sqrt(np.clip(D2, 0, None)).mean(2)).sum(1)
    return out_


if cli.part == "score":
    sig = E.sig("predvol")
    # the Gaussian (bar) component at its A-tuned scale
    cfg_b, s_b = bar["es all"]["config"], bar["es all"]["s"]
    dist, model, shape = parse_cfg(cfg_b)
    tod = None
    if shape == "tod":
        from param_shape import TodShape  # noqa: E402
        tod = TodShape(cli.si650_root)(E.Q)
    G = unit_law(E, dist, shape, M=500, seed=770, tod=tod).astype(np.float64) * (s_b * E.sig(model)[E.Q])[:, None, None]
    spG, cspG = law_spread(G)
    aG = np.linalg.norm(G - yQ[:, None], axis=-1).mean(1)
    caG = np.abs(G - yQ[:, None]).mean(1).mean(1)
    Gs = np.sort(G, 1)
    Gcum = np.cumsum(Gs, 1)
    srG = step_rms_paths(G).mean(1)
    g12 = G[:, :, -1]
    log(f"bar component {cfg_b} s {s_b}: done")
    ystep_lr = np.log(step_rms_paths(yQ) + 1e-7)
    if cli.x == "FHS":
        rows_by_seed = {0: E.fhs_rows(500)}
        mats = {0: None}
        Ts = [np.inf]
    else:
        mats = E.score_matrix(cli.x, cli.runs_dirs, baselines_dir=cli.baselines_dir)
        if cli.seeds:
            mats = {sd: mats[sd] for sd in cli.seeds}
        rows_by_seed = {sd: E.C for sd in mats}
        Ts = TS
    res = {"query_id": E.qids, "s_grid": S_GRID}
    for sd, Rrows in rows_by_seed.items():
        X = E.y[Rrows] * (sig[E.Q][:, None] / sig[Rrows])[..., None]
        for T in Ts:
            if np.isinf(T):
                w = np.full(X.shape[:2], 1.0 / X.shape[1])
            else:
                sc = mats[sd]
                z = (sc - sc.max(1, keepdims=True)) / (T * sc.std(1, keepdims=True) + 1e-12)
                w = np.exp(z)
                w /= w.sum(1, keepdims=True)
            m = (w[:, :, None] * X).sum(1, keepdims=True)
            D = X - m
            spR, cspR = law_spread(X, w)
            acc = {(lam, met): np.empty((len(S_GRID), nq), np.float32) for lam in LAMS for met in ("es", "crps", "cov80", "lrr")}
            for j, s in enumerate(S_GRID):
                R = m + s * D
                aR = (w * np.linalg.norm(R - yQ[:, None], axis=-1)).sum(1)
                caR = (w[:, :, None] * np.abs(R - yQ[:, None])).sum(1).mean(1)
                srR = (w * step_rms_paths(R)).sum(1)
                dRG = cross_norm(R, w, G)
                cRG = cross_abs(R, w, Gs, Gcum)
                both = np.concatenate([R[:, :, -1], g12], 1)
                o = np.argsort(both, 1)
                bs = np.take_along_axis(both, o, 1)
                for lam in LAMS:
                    es = (1 - lam) * aR + lam * aG - ((1 - lam) ** 2 * s * spR + lam * (1 - lam) * dRG + lam ** 2 * spG)
                    cr = (1 - lam) * caR + lam * caG - ((1 - lam) ** 2 * s * cspR + lam * (1 - lam) * cRG + lam ** 2 * cspG)
                    ww = np.concatenate([(1 - lam) * w, np.full(g12.shape, lam / g12.shape[1])], 1)
                    ws = np.take_along_axis(ww, o, 1)
                    lo, hi = wquant_sorted(bs, ws, 0.1), wquant_sorted(bs, ws, 0.9)
                    acc[(lam, "es")][j] = es
                    acc[(lam, "crps")][j] = cr
                    acc[(lam, "cov80")][j] = (yQ[:, -1] >= lo) & (yQ[:, -1] <= hi)
                    acc[(lam, "lrr")][j] = np.log((1 - lam) * srR + lam * srG + 1e-7) - ystep_lr
            for (lam, met), v in acc.items():
                res[f"{cli.x}|s{sd}|T{T:g}|l{lam:g}|{met}"] = v
            log(f"  seed {sd} T {T:g} done")
    tag = cli.x.replace(" ", "_").replace("[", "").replace("]", "")
    if cli.seeds:
        tag += "_s" + "".join(str(v) for v in cli.seeds)
    np.savez_compressed(out / f"e27_{tag}.npz", **res)
    log(f"wrote {out / f'e27_{tag}.npz'}")
else:
    clim = dict(zip(("es", "crps"), clim_scores(E)))
    A, B, q4 = E.isA, ~E.isA, E.q4
    cfgs = {}
    for f in sorted(out.glob("e27_*.npz")):
        z = np.load(f, allow_pickle=True)
        assert (z["query_id"] == E.qids).all()
        for key in z.files:
            if key in ("query_id", "s_grid"):
                continue
            mm = re.match(r"^(.*)\|s(\d+)\|(T[^|]+\|l[^|]+)\|(\w+)$", key)
            cfg = f"{mm.group(1)}|{mm.group(3)}"
            cfgs.setdefault(cfg, {}).setdefault(mm.group(4), {})[int(mm.group(2))] = z[key].astype(np.float64)
    sk = lambda v, met, msk: 1 - v[msk].mean() / clim[met][msk].mean()
    avg = {c: {met: np.mean(list(d_.values()), 0) for met, d_ in v.items()} for c, v in cfgs.items()}
    rows, jbest = [], {}
    for c, v in avg.items():
        j = int(np.argmin(v["es"][:, A].mean(1)))
        jbest[c] = j
        x, tl = c.split("|", 1)
        lam = float(tl.split("|l")[1])
        fhs = f"FHS|Tinf|l{lam:g}"
        r = {"config": c, "X": x, "T": tl.split("|")[0][1:], "lambda": lam, "s": float(S_GRID[j]), "n_seeds": len(cfgs[c]["es"])}
        for sub, msk in (("A", A), ("A Q4", A & q4), ("B", B), ("B Q4", B & q4)):
            r[f"es {sub}"] = sk(v["es"][j], "es", msk)
            r[f"crps {sub}"] = sk(v["crps"][j], "crps", msk)
            if fhs in avg:
                r[f"matched FHS es {sub}"] = sk(avg[fhs]["es"][j], "es", msk)
        for sub, msk in (("B", B), ("B Q4", B & q4)):
            r[f"cov80 {sub}"] = float(v["cov80"][j][msk].mean())
            r[f"lrr {sub}"] = float(v["lrr"][j][msk].mean())
            if len(cfgs[c]["es"]) > 1:
                r[f"es seed sd {sub}"] = float(np.std([sk(a[j], "es", msk) for a in cfgs[c]["es"].values()]))
        rows.append(r)
    df = pd.DataFrame(rows)
    df["q4_ok"] = df["es A Q4"] >= df["matched FHS es A Q4"]
    df.to_csv(out / "e27_summary.csv", index=False)
    elig = df[(df.X != "FHS") & df.q4_ok]
    sel = elig.loc[elig["es A"].idxmax()]
    selc = sel.config
    fhs_c = f"FHS|Tinf|l{sel['lambda']:g}"
    j = jbest[selc]
    barq = {cell: bar_perquery(e25, cell) for cell in ("es all", "es Q4", "crps all", "crps Q4")}
    cis = []
    for vs in ("bar", "matched FHS"):
        for met in ("es", "crps"):
            for sub, msk, cell in (("B", B, f"{met} all"), ("B Q4", B & q4, f"{met} Q4")):
                ref = barq[cell][met] if vs == "bar" else avg[fhs_c][met][j]
                dd = (ref - avg[selc][met][j])[msk] / clim[met][msk].mean()
                m_, lo, hi = paired_boot(dd, 2000)
                _, clo, chi = paired_boot_cluster(dd, E.day[msk], 2000)
                ps = [float((ref - a[j])[msk].mean() / clim[met][msk].mean()) for a in cfgs[selc][met].values()]
                cis.append({"vs": vs if vs != "bar" else f"bar ({barq[cell]['config']})", "metric": met, "subset": sub,
                            "diff": m_, "lo": lo, "hi": hi, "cl_lo": clo, "cl_hi": chi, "seed_diffs": ps,
                            "pass": bool(lo > 0 and clo > 0 and min(ps) > 0)})
    ci = pd.DataFrame(cis)
    ci.to_csv(out / "e27_ci.csv", index=False)
    met_all = all(ci[(ci.metric == "es")]["pass"])
    (out / "e27_pick.json").write_text(json.dumps({"selected": selc, "s": float(S_GRID[j]), "matched_fhs": fhs_c,
                                                   "criterion_met": bool(met_all)}, indent=1))
    f4 = lambda v: "" if pd.isna(v) else f"{v:+.4f}"
    md = [f"# E27: weighted, rescaled retrieval laws (top-500 = the whole pool, beta 1, predvol); mixture with "
          f"the law bar {bar['es all']['config']}\n",
          f"Selected (pre-registered rule): **{selc}**, s {S_GRID[j]:.2f}; criterion (ES all and Q4, both CIs > 0, all "
          f"seeds > 0, vs the bar and the matched FHS): **{'MET' if met_all else 'NOT MET'}**\n",
          "| config | s | ES A | ES A Q4 | matched FHS ES A Q4 | ES B | ES B Q4 | CRPS B | CRPS B Q4 | cov80 B Q4 | lrr B Q4 | seed sd B |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    best = df.loc[df.groupby(["X", "lambda"])["es A"].idxmax()].sort_values(["X", "lambda"])
    for _, r in best.iterrows():
        md.append(f"| {r.config} | {r.s:.2f} | {f4(r['es A'])} | {f4(r['es A Q4'])} | {f4(r.get('matched FHS es A Q4'))} | "
                  f"{f4(r['es B'])} | {f4(r['es B Q4'])} | {f4(r['crps B'])} | {f4(r['crps B Q4'])} | {r['cov80 B Q4']:.3f} | "
                  f"{f4(r['lrr B Q4'])} | {f4(r.get('es seed sd B'))} |")
    md.append("\n| selected vs | metric | subset | diff | iid CI | clustered CI | seeds | pass |\n|---|---|---|---|---|---|---|---|")
    for _, r in ci.iterrows():
        md.append(f"| {r.vs} | {r.metric} | {r.subset} | {f4(r['diff'])} | [{f4(r.lo)}, {f4(r.hi)}] | [{f4(r.cl_lo)}, "
                  f"{f4(r.cl_hi)}] | {' '.join(f'{v:+.4f}' for v in r.seed_diffs)} | {r['pass']} |")
    (out / "e27_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
