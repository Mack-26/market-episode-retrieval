"""Round 5 (E22 / E23): tables, selection and CIs for the retrieval x volatility hybrids on the E11 pool.

Reads <hyb_dir>/hybrid_*.npz (hybrid_eval.py), the bar (param_tables.py: bar.json and the param_*.npz arrays) and the
Climatology per-query metrics from forecast_eval (<fe_dir>/forecast_esval_per_query.csv.gz).
Skill vs the plain Climatology. Learned X: per-query metrics are averaged over seeds before skills and CIs; the
per-seed skills give the "all seeds on one side" check.
Selection (pre-registered in the round-5 plan): among the hybrids (lambda < 1; lambda = 1 is the pure Gaussian),
the highest fair ES Q4 skill whose overall fair ES skill is at least the bar's (point estimates).
Success: beats the bar (fair ES all and Q4, each against the bar configuration for that cell) and the matched FHS
control (same N, beta, lambda, kappa) with iid and day-clustered CI > 0, all seeds on the same side, and CRPS
not significantly worse than the CRPS bar.

python e22_tables.py <si650_root> <hyb_dir> <param_dir> <fe_dir> <out_dir> [--only X ...] [--name e22]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_metrics import paired_boot, paired_boot_cluster  # noqa: E402

ap = argparse.ArgumentParser()
for a in ("si650_root", "hyb_dir", "param_dir", "fe_dir", "out_dir"):
    ap.add_argument(a)
ap.add_argument("--only", nargs="*", help="X names to select among (default: every X except FHS)")
ap.add_argument("--name", default="e22")
ap.add_argument("--bar", help="bar.json from param_tables.py (default <param_dir>/bar.json)")
ap.add_argument("--ref", help="also test the selected config against this X at the same config (E23: the phase-1 pick)")
cli = ap.parse_args()
si650, hdir, pdir, fdir, out = (Path(getattr(cli, a)).expanduser() for a in ("si650_root", "hyb_dir", "param_dir",
                                                                                "fe_dir", "out_dir"))
out.mkdir(parents=True, exist_ok=True)
ep = pd.read_parquet(si650 / "data/processed/episodes/q12_h12/episodes.parquet",
                     columns=["episode_id", "session_date"]).set_index("episode_id")
clim = pd.read_csv(fdir / "forecast_esval_per_query.csv.gz")
clim = clim[clim.method == "Climatology"].set_index("query_id").sort_index()
qids = clim.index.to_numpy()
q4 = clim.q4.astype(bool).to_numpy()
day = ep.loc[qids, "session_date"].astype(str).to_numpy()
SUBS = {"all": np.ones(len(qids), bool), "Q4": q4}
MET = ("es", "es_fair", "crps")
cm = {m: {s: float(clim[m][k].mean()) for s, k in SUBS.items()} for m in MET}

# hybrids: X -> config -> seed -> metric -> per-query array
H = {}
for f in sorted(hdir.glob("hybrid_*.npz")):
    z = np.load(f, allow_pickle=True)
    assert (z["query_id"] == qids).all(), f.name
    for key in z.files:
        if key == "query_id":
            continue
        x, sd, N, b, l, k, met = key.split("|")
        # keys look like N50|b0.5|l0.25|k1: keep N as is, drop the one-letter prefix of the others
        H.setdefault(x, {}).setdefault((N, b[1:], l[1:], k[1:]), {}).setdefault(sd, {})[met] = z[key].astype(np.float64)
bar = json.loads(Path(cli.bar or pdir / "bar.json").expanduser().read_text())["bar_10_members"]
par = {}
for f in sorted(pdir.glob("param_*.npz")):
    z = np.load(f, allow_pickle=True)
    for key in z.files:
        if key != "query_id":
            cfg, nn_, met = key.split("|")
            par.setdefault((cfg, nn_), {})[met] = z[key].astype(np.float64)


def bar_arr(cell):
    v = bar[cell]
    return par[(v["method"], v["N"])]


def skill(v, met, sub):
    return 1 - float(v[SUBS[sub]].mean()) / cm[met][sub]


def mean_seeds(d, met):
    return np.mean([d[s][met] for s in d], 0)


rows = []
for x, cfgs in H.items():
    for (N, b, l, k), d in cfgs.items():
        r = {"X": x, "N": N, "beta": b, "lam": l, "kappa": k, "n_seeds": len(d)}
        for met in MET:
            mv = mean_seeds(d, met)
            for sub in SUBS:
                r[f"{met}_skill_{sub}"] = skill(mv, met, sub)
                r[f"{met}_seeds_{sub}"] = " ".join(f"{skill(d[s][met], met, sub):+.4f}" for s in sorted(d))
        r["cov80_Q4"] = float(mean_seeds(d, "cov80")[q4].mean())
        r["log_rms_ratio_Q4"] = float(mean_seeds(d, "log_rms_ratio")[q4].mean())
        rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv(out / f"{cli.name}_all.csv", index=False)

bar_all = bar["es_fair_all"]["skill"]
pool_x = cli.only if cli.only else [x for x in H if x != "FHS"]
hyb = tab[tab.X.isin(pool_x) & (tab.lam.astype(float) < 1)]
ok = hyb[hyb.es_fair_skill_all >= bar_all]
sel_pool = ok if len(ok) else hyb
sel = sel_pool.loc[sel_pool.es_fair_skill_Q4.idxmax()]
passed_constraint = bool(len(ok))


def ci(a, b, met, sub):
    m_ = SUBS[sub]
    dd = a[m_] - b[m_]
    c = cm[met][sub]
    mm, lo, hi = paired_boot(dd, n_boot=2000)
    _, clo, chi = paired_boot_cluster(dd, day[m_], n_boot=2000)
    return -mm / c, -hi / c, -lo / c, -chi / c, -clo / c


def tests(row):
    key = (row.N, row.beta, row.lam, row.kappa)
    d = H[row.X][key]
    res = []
    fhs = H.get("FHS", {}).get(key)
    refd = H.get(cli.ref, {}).get(key) if cli.ref and row.X != cli.ref else None
    cells = [("es_fair", "all", "bar"), ("es_fair", "Q4", "bar"), ("es_fair", "all", "FHS"),
             ("es_fair", "Q4", "FHS"), ("crps", "all", "bar"), ("crps", "Q4", "bar"),
             ("es", "all", "bar"), ("es", "Q4", "bar")]
    if refd is not None:
        cells += [("es_fair", "all", "ref"), ("es_fair", "Q4", "ref"), ("crps", "all", "ref"), ("crps", "Q4", "ref")]
    for met, sub, against in cells:
        if against == "ref":
            # paired per query on seed means; seed_d compares each seed with the ref's seed mean
            b = mean_seeds(refd, met)
            bname = f"{cli.ref} N{row.N[1:]} b{row.beta} l{row.lam} k{row.kappa}"
            bsk = [skill(b, met, sub)]
        elif against == "bar":
            b = bar_arr(f"{met}_{sub}")[met]
            bname = f"{bar[f'{met}_{sub}']['method']} {bar[f'{met}_{sub}']['N']}"
            bsk = [skill(b, met, sub)]
        else:
            if fhs is None:
                continue
            b = mean_seeds(fhs, met)
            bname = f"FHS N{row.N[1:]} b{row.beta} l{row.lam} k{row.kappa}"
            bsk = [skill(b, met, sub)]
        s, lo, hi, clo, chi = ci(mean_seeds(d, met), b, met, sub)
        sd = [skill(d[k_][met], met, sub) - bsk[0] for k_ in sorted(d)]
        res.append({"X": row.X, "config": f"N{row.N[1:]} b{row.beta} l{row.lam} k{row.kappa}", "vs": bname,
                    "against": against,
                    "metric": met, "subset": sub, "d_skill": s, "ci_low": lo, "ci_high": hi, "cl_ci_low": clo,
                    "cl_ci_high": chi, "seed_d": " ".join(f"{v:+.4f}" for v in sd),
                    "same_side": bool(all(v > 0 for v in sd) or all(v < 0 for v in sd))})
    return res


T = pd.DataFrame(tests(sel))
# per-X best by the same rule, for the record
best_x = []
for x in H:
    hx = tab[(tab.X == x) & (tab.lam.astype(float) < 1)]
    if not len(hx):
        continue
    okx = hx[hx.es_fair_skill_all >= bar_all]
    best_x.append((okx if len(okx) else hx).loc[(okx if len(okx) else hx).es_fair_skill_Q4.idxmax()])
best_x = pd.DataFrame(best_x)
extra_T = pd.concat([pd.DataFrame(tests(r)) for _, r in best_x.iterrows() if r.X != sel.X], ignore_index=True) \
    if len(best_x) > 1 else pd.DataFrame()
T_all = pd.concat([T, extra_T], ignore_index=True)
T_all.to_csv(out / f"{cli.name}_ci.csv", index=False)


def verdict(Tx):
    Tx = Tx[Tx.against != "ref"]
    need = Tx[(Tx.metric == "es_fair")]
    win = bool(((need.ci_low > 0) & (need.cl_ci_low > 0) & need.same_side).all()) and len(need) == 4
    crps_ok = bool((Tx[Tx.metric == "crps"].ci_high > 0).all())
    return win and crps_ok


f4 = lambda v: f"{v:+.4f}"
md = [f"# {cli.name}: retrieval x volatility hybrids on E11 (8,000 val queries, {int(q4.sum())} in Q4)\n",
      f"Bar (10 members): " + "; ".join(f"{k_} {v['method']} {v['N']} {v['skill']:+.4f}" for k_, v in bar.items()) + "\n",
      "## Best configuration per X (rule: max fair ES Q4 with fair ES all >= bar; lambda < 1)\n",
      "| X | config | seeds | fair ES all | fair Q4 | CRPS all | CRPS Q4 | plain all | plain Q4 | Q4 cov80 | Q4 log rms | fair Q4 per seed |",
      "|---" * 12 + "|"]
for _, r in best_x.sort_values("es_fair_skill_Q4", ascending=False).iterrows():
    md.append(f"| {r.X} | N{r.N[1:]} b{r.beta} l{r.lam} k{r.kappa} | {r.n_seeds} | {f4(r.es_fair_skill_all)} | "
              f"{f4(r.es_fair_skill_Q4)} | {f4(r.crps_skill_all)} | {f4(r.crps_skill_Q4)} | {f4(r.es_skill_all)} | "
              f"{f4(r.es_skill_Q4)} | {r.cov80_Q4:.3f} | {r.log_rms_ratio_Q4:+.3f} | {r.es_fair_seeds_Q4} |")
md.append(f"\nSelected: **{sel.X} N{sel.N[1:]} b{sel.beta} l{sel.lam} k{sel.kappa}** "
          f"(constraint fair ES all >= bar {'met' if passed_constraint else 'NOT met by any hybrid; best Q4 shown'}).\n")
md.append("## CIs (skill units, + = hybrid better): iid | day-clustered; seed_d = per-seed skill minus the comparator\n")
md.append("| X | config | vs | metric | subset | diff | iid CI | clustered CI | seeds | same side |")
md.append("|---" * 10 + "|")
for _, r in T_all.iterrows():
    md.append(f"| {r.X} | {r.config} | {r.vs} | {r.metric} | {r.subset} | {f4(r.d_skill)} | [{f4(r.ci_low)}, {f4(r.ci_high)}] | "
              f"[{f4(r.cl_ci_low)}, {f4(r.cl_ci_high)}] | {r.seed_d} | {r.same_side} |")
v = verdict(T)
md.append(f"\nVerdict for the selected hybrid: {'MET' if v else 'NOT MET'} (fair ES all and Q4 vs bar and matched FHS, "
          "CI > 0 iid and clustered, seeds same side; CRPS not significantly worse).")
(out / f"{cli.name}_tables.md").write_text("\n".join(md) + "\n")
(out / f"{cli.name}_pick.json").write_text(json.dumps({
    "X": sel.X, "N": sel.N, "beta": sel.beta, "lam": sel.lam, "kappa": sel.kappa, "constraint_met": passed_constraint,
    "verdict_met": v, "fair_skill_all": float(sel.es_fair_skill_all), "fair_skill_Q4": float(sel.es_fair_skill_Q4)},
    indent=1))
print("\n".join(md))
