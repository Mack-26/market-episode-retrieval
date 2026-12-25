"""Round 6 (E25): tables, the law bar and paired CIs from law_eval.py outputs.

Every config gets one spread factor s, tuned on E11-A by mean plain ES over all A queries (learned X: the per-query
mean of the seeds), and is reported on E11-B, overall and Q4. The secondary 10-member product gets its own s,
tuned the same way on its own plain ES. Skill = 1 - mean score / mean score of Clim-1000.
bar_law.json: for each cell (plain ES / plain CRPS x all / Q4) the parametric law (dist x vol model x shape, at its
A-tuned s) that is best on A in that cell, with its B numbers. Written by this script before E26/E27 read it.
CIs: paired, 2,000 resamples, iid over B queries and clustered by session date; d = (ref - method) / mean Clim-1000
score of the subset, so positive = the method is better.

python e25_tables.py <si650_root> <pool_processed_dir> <volfc_dir> <e25_dir>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_common import E11, S_GRID, clim_scores  # noqa: E402
from retrieval_metrics import paired_boot, paired_boot_cluster  # noqa: E402

si650, pool, volfc, d = sys.argv[1:5]
d = Path(d).expanduser()
E = E11(si650, pool, volfc)
clim = dict(zip(("es", "crps"), clim_scores(E)))
A, B, q4 = E.isA, ~E.isA, E.q4
SUBS = {"A": A, "B": B, "B Q4": B & q4, "A Q4": A & q4}
print("Clim-1000 mean plain ES B / B Q4:", clim["es"][B].mean(), clim["es"][B & q4].mean(), flush=True)

# ---- collect per-query arrays: cfg -> metric -> list over seeds of (S, nq)
cfgs = {}
for f in sorted(d.glob("law_*.npz")):
    z = np.load(f, allow_pickle=True)
    assert (z["query_id"] == E.qids).all(), f
    assert np.allclose(z["s_grid"], S_GRID)
    for key in z.files:
        if key in ("query_id", "s_grid"):
            continue
        *head, met = key.split("|")
        head = "|".join(head)
        m = re.match(r"^(.*)\|s(\d+)(\|N\d+\|b[\d.]+)?$", head)
        if m:
            cfg, seed = m.group(1) + (m.group(3) or ""), int(m.group(2))
        else:
            cfg, seed = head, 0
        cfgs.setdefault(cfg, {}).setdefault(met, {})[seed] = z[key].astype(np.float64)
print(len(cfgs), "configs", flush=True)


def family(cfg):
    if cfg.startswith("E22frozen"):
        return "E22frozen"
    if "|N" in cfg:
        return cfg.split("|")[0]
    return "replica" if cfg.startswith("replica") else "param"


def sk(score, met, mask):
    return 1 - score[mask].mean() / clim[met][mask].mean()


rows, tuned = [], {}
for cfg, mets in cfgs.items():
    seeds = sorted(mets["es"])
    avg = {met: np.mean([mets[met][s] for s in seeds], 0) for met in mets}
    j = int(np.argmin(avg["es"][:, A].mean(1)))
    jh = int(np.argmin(avg["es_h10"][:, A].mean(1))) if "es_h10" in avg else None
    tuned[cfg] = (j, jh, seeds)
    r = {"config": cfg, "family": family(cfg), "n_seeds": len(seeds), "s": float(S_GRID[j])}
    for sub, msk in SUBS.items():
        r[f"es {sub}"] = sk(avg["es"][j], "es", msk)
        r[f"crps {sub}"] = sk(avg["crps"][j], "crps", msk)
    for sub in ("B", "B Q4"):
        msk = SUBS[sub]
        r[f"cov80 {sub}"] = float(avg["cov80"][j][msk].mean())
        r[f"lrr {sub}"] = float(avg["lrr"][j][msk].mean())
        r[f"es seed sd {sub}"] = float(np.std([sk(mets["es"][s][j], "es", msk) for s in seeds])) if len(seeds) > 1 else np.nan
        if jh is not None:
            r[f"es_h10 {sub}"] = sk(avg["es_h10"][jh], "es", msk)
            r[f"crps_h10 {sub}"] = sk(avg["crps_h10"][jh], "crps", msk)
    r["s_h10"] = float(S_GRID[jh]) if jh is not None else np.nan
    m = re.match(r"^(.*)\|N(\d+)\|b([\d.]+)$", cfg)
    if m:
        r["N"], r["beta"] = int(m.group(2)), float(m.group(3))
    elif r["family"] == "param":
        dist, rest = cfg.split(" x ")
        r["dist"], r["vol_model"], r["shape"] = dist, rest.split(" (")[0], rest.split(" (")[1].rstrip(")")
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(d / "e25_summary.csv", index=False)


def per_query(cfg, met="es", seed=None, j=None):
    jj, _, seeds = tuned[cfg]
    jj = jj if j is None else j
    if seed is None:
        return np.mean([cfgs[cfg][met][s][jj] for s in seeds], 0)
    return cfgs[cfg][met][seed][jj]


# ---- the law bar (parametric only), chosen on A per cell
par = df[df.family == "param"]
bar = {}
for met in ("es", "crps"):
    for sub in ("all", "Q4"):
        a_col = f"{met} A" if sub == "all" else f"{met} A Q4"
        b_col = f"{met} B" if sub == "all" else f"{met} B Q4"
        best = par.loc[par[a_col].idxmax()]
        bar[f"{met} {sub}"] = {"config": best.config, "s": best.s, "A": float(best[a_col]), "B": float(best[b_col]),
                               "B_all_cells": {c: float(best[c]) for c in ("es B", "es B Q4", "crps B", "crps B Q4")}}
bar["rule"] = ("best parametric law per cell on E11-A (each law at its A-tuned s by plain ES all), plain scores of the "
               "full law (M = 1,000) against Clim-1000; reported on E11-B")
(d / "bar_law.json").write_text(json.dumps(bar, indent=1))
print(json.dumps(bar, indent=1), flush=True)
BAR = {"all": bar["es all"]["config"], "Q4": bar["es Q4"]["config"]}
BARC = {"all": bar["crps all"]["config"], "Q4": bar["crps Q4"]["config"]}


def ci_rows(meth, ref, label):
    out = []
    for met in ("es", "crps"):
        for sub, msk in (("B", B), ("B Q4", B & q4)):
            if isinstance(ref, dict):
                # the bar: the cell's own winner (ES or CRPS, all or Q4)
                rf = (BAR if met == "es" else BARC)["all" if sub == "B" else "Q4"]
            else:
                rf = ref
            dd = (per_query(rf, met) - per_query(meth, met))[msk] / clim[met][msk].mean()
            m_, lo, hi = paired_boot(dd, 2000)
            _, clo, chi = paired_boot_cluster(dd, E.day[msk], 2000)
            seeds = tuned[meth][2]
            ps = [float(((per_query(rf, met) - per_query(meth, met, s))[msk]).mean() / clim[met][msk].mean())
                  for s in seeds] if len(seeds) > 1 else []
            out.append({"method": meth, "vs": label if isinstance(ref, dict) else rf, "vs_config": rf, "metric": met,
                        "subset": sub, "diff": m_, "lo": lo, "hi": hi, "cl_lo": clo, "cl_hi": chi,
                        "seed_diffs": ps, "seeds_same_side": bool(ps and (min(ps) > 0 or max(ps) < 0))})
    return out


# best config per retrieval family, by plain ES on A (all queries)
best_of = {}
for fam in df.family.unique():
    if fam in ("param", "replica", "E22frozen"):
        continue
    sub = df[df.family == fam]
    best_of[fam] = sub.loc[sub["es A"].idxmax()].config
best_of["param"] = BAR["all"]
cis = []
for fam, cfg in best_of.items():
    if fam != "param":
        cis += ci_rows(cfg, BAR, "bar_law")
        N_b = re.search(r"\|N\d+\|b[\d.]+$", cfg).group(0)
        if fam != "FHS" and f"FHS{N_b}" in tuned:
            cis += ci_rows(cfg, f"FHS{N_b}", "FHS")
# the explorer's comparisons, under the full protocol
for a_, b_ in [("r4_symctx_orglv [original]|N200|b1", "gauss x predvol (flat)"),
               ("r4_symctx_orglv [original]|N200|b0", "gauss x predvol (flat)"),
               ("r4_symctx_orglv [original]|N200|b1", "FHS|N200|b1"),
               ("r4_symctx_orglv [original]|N500|b1", "FHS|N500|b1"),
               ("r4_symctx_orglv [original]|N200|b1", "BM25|N200|b1"),
               ("r5_lv_vf [original]|N200|b1", "r4_symctx_orglv [original]|N200|b1"),
               ("r5_lv_vf [original]|N200|b1", "FHS|N200|b1"),
               ("gauss x predvol (flat)", BAR["all"]),
               ("E22frozen r3_symctx_slow [scalefree]", BAR["all"])]:
    if a_ in tuned and b_ in tuned:
        cis += ci_rows(a_, b_, b_)
ci = pd.DataFrame(cis)
ci.to_csv(d / "e25_ci.csv", index=False)

# ---- markdown
f4 = lambda v: "" if pd.isna(v) else f"{v:+.4f}"
md = ["# E25: whole-law scores on E11 (plain ES / plain CRPS skill vs Clim-1000; s tuned on A by plain ES all; "
      "reported on B)\n"]
lawdiag = Path(d).parent / "explorer_diag/lawdiag.csv"
md.append("## Reproduction of the explorer's lawdiag.csv\n")
rep = []
if "replica gauss x predvol (lawdiag)" in tuned:
    j1 = int(np.argmin(np.abs(S_GRID - 1.0)))
    for sub in ("B", "B Q4"):
        rep.append(("gauss x predvol law M500 (replica, s 1.0)", sub,
                    sk(per_query("replica gauss x predvol (lawdiag)", j=j1), "es", SUBS[sub])))
pk = "r4_symctx_orglv [original]|N200|b1"
if pk in tuned:
    j9 = int(np.argmin(np.abs(S_GRID - 0.9)))
    for sub in ("B", "B Q4"):
        rep.append(("pick b1 N200 (s 0.9)", sub, sk(per_query(pk, j=j9), "es", SUBS[sub])))
ld = pd.read_csv(lawdiag) if lawdiag.exists() else None
md.append("| row | subset | ours | lawdiag | diff |\n|---|---|---|---|---|")
for name, sub, v in rep:
    ref = np.nan
    if ld is not None:
        key = "gauss x predvol law M500" if name.startswith("gauss") else "pick b1 N200"
        sel = ld[(ld.method == key) & (ld.subset == sub) & ld.tuned.astype(str).eq("True")]
        if name.startswith("pick"):
            sel = ld[(ld.method == key) & (ld.subset == sub) & (ld.s == 0.9)]
        ref = float(sel.es_skill.iloc[0]) if len(sel) else np.nan
    md.append(f"| {name} | {sub} | {v:+.4f} | {ref:+.4f} | {v - ref:+.4f} |")
md.append("\n## Law bar (bar_law.json)\n")
md.append("| cell | config | s | A | B |\n|---|---|---|---|---|")
for c in ("es all", "es Q4", "crps all", "crps Q4"):
    md.append(f"| {c} | {bar[c]['config']} | {bar[c]['s']:.2f} | {bar[c]['A']:+.4f} | {bar[c]['B']:+.4f} |")
cols = ["s", "es B", "es B Q4", "crps B", "crps B Q4", "cov80 B", "cov80 B Q4", "lrr B Q4", "es seed sd B",
        "es_h10 B", "es_h10 B Q4", "s_h10"]
hdr = "| config | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1)
md.append("\n## Parametric laws: best 12 by A (ES all), and each vol model's best\n")
md.append(hdr)
top = pd.concat([par.sort_values("es A", ascending=False).head(12),
                 par.loc[par.groupby("vol_model")["es A"].idxmax()]]).drop_duplicates("config")
fmt = lambda r, c: (f"{r[c]:.2f}" if c in ("s", "s_h10") else f"{r[c]:.3f}" if c.startswith("cov80") else f4(r[c]))
for _, r in top.iterrows():
    md.append(f"| {r.config} | " + " | ".join(fmt(r, c) for c in cols) + " |")
md.append("\n## Retrieval laws (seed-averaged per query; FHS = random train futures)\n")
md.append(hdr)
ret = df[df.family.isin(list(best_of) + ["E22frozen", "replica"]) & (df.family != "param")]
for _, r in ret.sort_values(["family", "N", "beta"]).iterrows():
    star = " **(best on A)**" if best_of.get(r.family) == r.config else ""
    md.append(f"| {r.config}{star} | " + " | ".join(fmt(r, c) for c in cols) + " |")
md.append("\n## Paired differences on B (positive = method better; iid | clustered CI; per-seed)\n")
md.append("| method | vs | metric | subset | diff | iid CI | clustered CI | seeds | same side |\n|---|---|---|---|---|---|---|---|---|")
for _, r in ci.iterrows():
    sd = " ".join(f"{v:+.4f}" for v in r.seed_diffs) if r.seed_diffs else ""
    md.append(f"| {r.method} | {r.vs} ({r.vs_config}) | {r.metric} | {r.subset} | {f4(r['diff'])} | [{f4(r.lo)}, {f4(r.hi)}] | "
              f"[{f4(r.cl_lo)}, {f4(r.cl_hi)}] | {sd} | {r.seeds_same_side if sd else ''} |")
if "E22frozen r3_symctx_slow [scalefree]" in tuned:
    md.append("\n## Frozen round-5 E22 config (r3_symctx_slow [scalefree] N200 b0.5 l0.5 k1.3), no claim attached\n")
    cfg = "E22frozen r3_symctx_slow [scalefree]"
    j13 = int(np.argmin(np.abs(S_GRID - 1.3)))
    j1 = int(np.argmin(np.abs(S_GRID - 1.0)))
    md.append("| product | s | ES B | ES B Q4 | CRPS B | CRPS B Q4 |\n|---|---|---|---|---|---|")
    for lab_, met_es, met_cr, jj in [("200-member pool as a law", "es", "crps", j1),
                                     ("200-member pool as a law", "es", "crps", j13),
                                     ("200-member pool as a law (A-tuned s)", "es", "crps", tuned[cfg][0]),
                                     ("herded 10 (frozen kappa 1.3)", "es_h10", "crps_h10", j13),
                                     ("herded 10 (A-tuned s)", "es_h10", "crps_h10", tuned[cfg][1])]:
        e_ = per_query(cfg, met_es, j=jj)
        c_ = per_query(cfg, met_cr, j=jj)
        md.append(f"| {lab_} | {S_GRID[jj]:.2f} | {f4(sk(e_, 'es', B))} | {f4(sk(e_, 'es', B & q4))} | "
                  f"{f4(sk(c_, 'crps', B))} | {f4(sk(c_, 'crps', B & q4))} |")
(d / "e25_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
