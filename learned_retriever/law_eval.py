"""Round 6 (E25): score each method's whole forecast law on the E11 pool (plain ES / plain CRPS, see law_common.py).

--part param   parametric laws, M = 1,000 draws per query, common random numbers across vol models and shapes:
               gauss; t with df in {3, 4, 6, 10} (unit variance); gauss-mix tau in {0.1, 0.2, 0.3} (each path's
               sigma times exp(tau e - tau^2), e ~ N(0, 1)); x vol model {har, har_tod, histgb, predvol}
               x shape {flat, tod}. The scale c is the spread factor s (around 0). df = inf and tau = 0 are gauss.
               "replica" = the explorer's lawdiag gauss x predvol (500 draws of rng 720, s around the mean).
               Secondary: 10 members herded from the first 200 draws.
--part retr    retrieved (or FHS) laws: the top-N futures, N in {50, 200, 500}, each rescaled by
               (sigma_q / sigma_c)^beta, beta in {0, 0.5, 1} (predvol), s around the member mean, every seed.
               Secondary: 10 members herded from the N (law_common.fast_herd, the same greedy steps as herd_select).
               --e22-frozen also scores the frozen round-5 E22 config (N200 b0.5 l0.5 k1.3) of this X: its
               200-member pool (100 rescaled retrieved + 100 Gaussian draws, exactly as hybrid_eval built it)
               as a law, and its herded 10 members spread by kappa 1.3.
Every metric is stored for every s in law_common.S_GRID (0.70..1.50 step 0.05) so the tables can tune s on E11-A.

python law_eval.py <si650_root> <pool_processed_dir> <baselines_dir> <volfc_dir> <out> --part param --dists gauss t3
python law_eval.py ... --part retr --x "r4_symctx_orglv [original]" --runs-dirs runs/round4
Output: <out>/law_<tag>.npz, keys "<config>|<metric>" -> (len(S_GRID), nq) float32, plus query_id and s_grid.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_common import E11, H, S_GRID, fast_herd, law_spread, law_terms, small_terms  # noqa: E402
from retrieval_metrics import herd_select  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("pool_dir")
ap.add_argument("baselines_dir")
ap.add_argument("volfc_dir")
ap.add_argument("out")
ap.add_argument("--part", choices=["param", "retr"], required=True)
ap.add_argument("--dists", nargs="+", default=["gauss", "t3", "t4", "t6", "t10", "mix0.1", "mix0.2", "mix0.3"])
ap.add_argument("--models", nargs="+", default=["har", "har_tod", "histgb", "predvol"])
ap.add_argument("--shapes", nargs="+", default=["flat", "tod"])
ap.add_argument("--m", type=int, default=1000)
ap.add_argument("--x", help='retr: "name [labels]", BM25, Vol-match or FHS')
ap.add_argument("--runs-dirs", nargs="*", default=[])
ap.add_argument("--score-file", default="scores_esval.parquet")
ap.add_argument("--ns", nargs="+", type=int, default=[50, 200, 500])
ap.add_argument("--betas", nargs="+", type=float, default=[0.0, 0.5, 1.0])
ap.add_argument("--vol-model", default="predvol", help="retr: the sigma used for rescaling")
ap.add_argument("--e22-frozen", action="store_true")
ap.add_argument("--param-tuning", help="round-5 param_predvol_tuning.json (for --e22-frozen)")
ap.add_argument("--max-queries", type=int, default=0, help="smoke test only")
ap.add_argument("--tag")
ap.add_argument("--extra-vol", help="round 7: parquet with extra ls_<model> columns (e.g. predvol_ol)")
cli = ap.parse_args()
t0 = time.time()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


E = E11(cli.si650_root, cli.pool_dir, cli.volfc_dir, cli.max_queries, extra_vol=cli.extra_vol)
nq, yQ = E.nq, E.yQ
log(f"{nq} queries ({int(E.q4.sum())} Q4, {int(E.isA.sum())} in A)")
res = {"query_id": E.qids, "s_grid": S_GRID}


def put(cfg, d):
    for k, v in d.items():
        res[f"{cfg}|{k}"] = v.astype(np.float32)


if cli.part == "param":
    from param_shape import TodShape  # noqa: E402
    M = cli.m
    shape_w = {"flat": np.ones((nq, H))}
    if "tod" in cli.shapes:
        shape_w["tod"] = TodShape(cli.si650_root)(E.Q)
    # common random numbers: one standard normal block for every law, vol model and shape
    Z0 = np.random.default_rng(760).standard_normal((nq, M, H)).astype(np.float32)
    for dist in cli.dists:
        if dist == "replica":
            # the explorer's lawdiag.py gauss x predvol row: 500 draws, rng 720, flat, s around the sample mean
            G = np.cumsum(np.random.default_rng(720).standard_normal((nq, 500, H)) * E.sig("predvol")[E.Q][:, None, None], -1)
            put("replica gauss x predvol (lawdiag)", law_terms(G, yQ, S_GRID, center="mean"))
            del G
            log("replica done")
            continue
        if dist == "gauss":
            base = Z0
        elif dist.startswith("t"):
            df = int(dist[1:])
            V = np.random.default_rng(761 + df).chisquare(df, (nq, M, H)).astype(np.float32)
            base = Z0 * np.sqrt((df - 2) / V)
            del V
        else:
            tau = float(dist[3:])
            e = np.random.default_rng(762).standard_normal((nq, M, 1)).astype(np.float32)
            base = Z0 * np.exp(tau * e - tau ** 2)
        for shape in cli.shapes:
            U = np.cumsum(base * shape_w[shape][:, None, :].astype(np.float32), -1)
            spread = law_spread(U)
            # herding is scale invariant, so one selection serves every vol model
            U10 = np.take_along_axis(U[:, :200], herd_select(U[:, :200], 10)[..., None], 1).astype(np.float64)
            log(f"{dist} {shape}: spread and herding done")
            for model in cli.models:
                sq = E.sig(model)[E.Q]
                cfg = f"{dist} x {model} ({shape})"
                put(cfg, law_terms(U, yQ, S_GRID, center="zero", mult=sq, spread=spread))
                put(cfg, small_terms(U10 * sq[:, None, None], yQ, S_GRID, center="zero"))
                log(f"  {cfg}")
            del U, U10
        if base is not Z0:
            del base
    tag = cli.tag or "param_" + "_".join(cli.dists)
else:
    sig = E.sig(cli.vol_model)
    NMAX = max(cli.ns)
    if cli.x == "FHS":
        rows_by_seed = {0: E.fhs_rows(NMAX)}
    else:
        mats = E.score_matrix(cli.x, cli.runs_dirs, cli.score_file, cli.baselines_dir)
        rows_by_seed = {sd: E.topn_rows(m, NMAX) for sd, m in mats.items()}
    log(f"X = {cli.x}: seeds {sorted(rows_by_seed)}")
    for sd, R in rows_by_seed.items():
        for beta in cli.betas:
            Xr = E.y[R] * ((sig[E.Q][:, None] / sig[R]) ** beta)[..., None]
            for N in cli.ns:
                cfg = f"{cli.x}|s{sd}|N{N}|b{beta:g}"
                X = Xr[:, :N]
                put(cfg, law_terms(X, yQ, S_GRID, center="mean"))
                X10 = np.take_along_axis(X, fast_herd(X, 10)[..., None], 1)
                put(cfg, small_terms(X10, yQ, S_GRID, center="mean"))
            log(f"  seed {sd} beta {beta:g} done")
        if cli.e22_frozen:
            # rebuild hybrid_eval's pool for N200 b0.5 l0.5 (its Gaussian block had NMAX = 200 draws)
            tun = json.loads(Path(cli.param_tuning).expanduser().read_text())
            c_g = tun["gauss x predvol (flat)"]["c"]
            G = np.cumsum(np.random.default_rng(720).standard_normal((nq, 200, H)) * (c_g * sig[E.Q][:, None, None]), -1)
            Xr = E.y[R[:, :200]] * ((sig[E.Q][:, None] / sig[R[:, :200]]) ** 0.5)[..., None]
            pool = np.concatenate([Xr[:, :100], G[:, :100]], 1)
            cfg = f"E22frozen {cli.x}|s{sd}"
            put(cfg, law_terms(pool, yQ, S_GRID, center="mean"))
            M10 = np.take_along_axis(pool, fast_herd(pool, 10)[..., None], 1)
            put(cfg, small_terms(M10, yQ, S_GRID, center="mean"))
            log(f"  seed {sd} E22 frozen config done")
    tag = cli.tag or "retr_" + cli.x.replace(" ", "_").replace("[", "").replace("]", "")
np.savez_compressed(out / f"law_{tag}.npz", **res)
log(f"wrote {out / f'law_{tag}.npz'} ({len(res) - 2} arrays)")
