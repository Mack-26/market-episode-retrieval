"""Round 6 (E26): does retrieval carry scale information the vol models miss?

Target: t = log(rms of the 12 future 5-min steps + 1e-7) of the E11 queries (the volfc target).
  S0 (control)  OLS of t on [1, ls_predvol, ls_histgb, ls_har_tod] of the query
  S1            S0 + log median step rms of the top-50 retrieved futures (raw, the pool's tie rule), one model per
                retriever X and per seed
Both are fitted on the E11-A queries and scored on E11-B: QLIKE (level factor exp(2 p) times the A mean of
rms^2 / exp(2 p), as vol_baselines does with train), MSE of log vol and Spearman IC, overall and Q4. Then the Gaussian law
(law_eval's draws: rng 760, M = 1,000, flat) with per-step sd = c exp(p), c tuned on A by plain ES all, scored like
E25 against Clim-1000. Paired CIs on B (iid and clustered by session date, 2,000 resamples): S1 - S0 and S0 / S1
against the E25 law bar (bar_law.json, the ES cells).

python stack_eval.py <si650_root> <pool_processed_dir> <baselines_dir> <volfc_dir> <e25_dir> <out> --runs-dirs ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_common import E11, S_GRID, clim_scores, law_spread, law_terms, parse_cfg, step_rms_paths, unit_law  # noqa: E402
from retrieval_metrics import paired_boot, paired_boot_cluster  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("pool_dir")
ap.add_argument("baselines_dir")
ap.add_argument("volfc_dir")
ap.add_argument("e25_dir")
ap.add_argument("out")
ap.add_argument("--runs-dirs", nargs="*", default=[])
ap.add_argument("--xs", nargs="+", default=["r4_symctx_orglv [original]", "r5_lv_vf [original]", "BM25"])
cli = ap.parse_args()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)
E = E11(cli.si650_root, cli.pool_dir, cli.volfc_dir)
A, B, q4 = E.isA, ~E.isA, E.q4
fsr = step_rms_paths(E.yQ)
t = np.log(fsr + 1e-7)
base_cols = ["predvol", "histgb", "har_tod"]
F0 = np.stack([np.ones(E.nq)] + [E.ls[c][E.Q] for c in base_cols], 1)

arms = {"S0": F0}
for x in cli.xs:
    mats = E.score_matrix(x, cli.runs_dirs, baselines_dir=cli.baselines_dir)
    for sd, m in sorted(mats.items()):
        R = E.topn_rows(m, 50)
        f = np.log(np.median(step_rms_paths(E.y[R]), 1) + 1e-7)
        arms[f"S1 {x} s{sd}"] = np.concatenate([F0, f[:, None]], 1)
print(list(arms), flush=True)

clim = dict(zip(("es", "crps"), clim_scores(E)))
U = unit_law(E, "gauss", "flat")
spread = law_spread(U)
print("unit law spread done", flush=True)

pred, law, coefs, rows = {}, {}, {}, []
s2 = np.maximum(fsr, 1e-6) ** 2
for name, F in arms.items():
    w = np.linalg.lstsq(F[A], t[A], rcond=None)[0]
    p = F @ w
    kq = float(np.mean((fsr ** 2 / np.exp(2 * p))[A]))
    h = kq * np.exp(2 * p)
    ql = s2 / h - np.log(s2 / h) - 1
    r = law_terms(U, E.yQ, S_GRID, center="zero", mult=np.exp(p), spread=spread)
    j = int(np.argmin(r["es"][:, A].mean(1)))
    pred[name] = {"qlike": ql, "mse": (p - t) ** 2, "p": p}
    law[name] = {"es": r["es"][j].astype(np.float64), "crps": r["crps"][j].astype(np.float64)}
    coefs[name] = w.tolist()
    row = {"arm": name, "c": float(S_GRID[j]), "coef": np.round(w, 4).tolist()}
    for sub, msk in (("B", B), ("B Q4", B & q4)):
        row[f"qlike {sub}"] = float(ql[msk].mean())
        row[f"mse_log {sub}"] = float(((p - t) ** 2)[msk].mean())
        row[f"ic {sub}"] = float(spearmanr(p[msk], fsr[msk]).correlation)
        for met in ("es", "crps"):
            row[f"{met} skill {sub}"] = 1 - law[name][met][msk].mean() / clim[met][msk].mean()
    rows.append(row)
    print(name, row, flush=True)
tab = pd.DataFrame(rows)
tab.to_csv(out / "e26_summary.csv", index=False)

# the law bar from E25 (ES cells), per query at its A-tuned s
bar = json.loads((Path(cli.e25_dir).expanduser() / "bar_law.json").read_text())
summ = pd.read_csv(Path(cli.e25_dir).expanduser() / "e25_summary.csv").set_index("config")
bar_q = {}
for cell in ("es all", "es Q4"):
    cfg = bar[cell]["config"]
    dist = parse_cfg(cfg)[0]
    z = np.load(Path(cli.e25_dir).expanduser() / f"law_param_{dist}.npz", allow_pickle=True)
    j = int(np.argmin(np.abs(S_GRID - summ.loc[cfg, "s"])))
    bar_q[cell] = {"es": z[f"{cfg}|es"][j].astype(np.float64), "crps": z[f"{cfg}|crps"][j].astype(np.float64)}


def ci(d, msk):
    m_, lo, hi = paired_boot(d[msk], 2000)
    _, clo, chi = paired_boot_cluster(d[msk], E.day[msk], 2000)
    return m_, lo, hi, clo, chi


cis = []
for name in arms:
    if name == "S0":
        continue
    for sub, msk in (("B", B), ("B Q4", B & q4)):
        # QLIKE / MSE: S1 - S0 (negative = S1 better); law ES / CRPS skill: positive = S1 better
        for met in ("qlike", "mse"):
            cis.append(("S1 - S0", name, met, sub) + ci(pred[name][met] - pred["S0"][met], msk))
        for met in ("es", "crps"):
            cis.append(("S1 vs S0", name, f"law {met} skill", sub) +
                       ci((law["S0"][met] - law[name][met]) / clim[met][msk].mean(), msk))
for name in arms:
    for sub, msk, cell in (("B", B, "es all"), ("B Q4", B & q4, "es Q4")):
        cis.append((f"vs bar ({bar[cell]['config']})", name, "law es skill", sub) +
                   ci((bar_q[cell]["es"] - law[name]["es"]) / clim["es"][msk].mean(), msk))
ci_df = pd.DataFrame(cis, columns=["comparison", "arm", "metric", "subset", "diff", "lo", "hi", "cl_lo", "cl_hi"])
ci_df.to_csv(out / "e26_ci.csv", index=False)
(out / "e26_coefs.json").write_text(json.dumps(coefs, indent=1))
np.savez_compressed(out / "e26_perquery.npz", query_id=E.qids,
                    **{f"{k}|{m}": v[m] for k, v in pred.items() for m in ("qlike", "mse", "p")},
                    **{f"{k}|law_{m}": v[m] for k, v in law.items() for m in ("es", "crps")})
f4 = lambda v: f"{v:+.4f}"
md = ["# E26: stacking log sigma (fitted on E11-A, scored on E11-B)\n",
      "| arm | c | QLIKE B | QLIKE B Q4 | MSE log B | IC B | IC B Q4 | law ES B | law ES B Q4 | law CRPS B | law CRPS B Q4 |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in tab.iterrows():
    md.append(f"| {r.arm} | {r.c:.2f} | {r['qlike B']:.4f} | {r['qlike B Q4']:.4f} | {r['mse_log B']:.4f} | {r['ic B']:.4f} | "
              f"{r['ic B Q4']:.4f} | {f4(r['es skill B'])} | {f4(r['es skill B Q4'])} | {f4(r['crps skill B'])} | {f4(r['crps skill B Q4'])} |")
md.append("\n| comparison | arm | metric | subset | diff | iid CI | clustered CI |\n|---|---|---|---|---|---|---|")
for _, r in ci_df.iterrows():
    md.append(f"| {r.comparison} | {r.arm} | {r.metric} | {r.subset} | {r['diff']:+.5f} | [{r.lo:+.5f}, {r.hi:+.5f}] | "
              f"[{r.cl_lo:+.5f}, {r.cl_hi:+.5f}] |")
(out / "e26_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
