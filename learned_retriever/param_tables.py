"""Round 5 (E20): tables for the parametric baselines next to the retrievers on the E11 pool, and the frozen bar.

Reads param_eval outputs (<param_dir>/param_*.npz) and forecast_eval outputs for the retrievers on all of E11
(<fe_dir>/forecast_esval[_all_h<N>]_per_query.csv.gz and _seeds.csv, N in 10/50/100/200).
Skill is always against the plain Climatology (10 fixed train futures, rng 650): plain ES vs its es, fair ES vs
its es_fair, CRPS vs its crps; the full-law es_full / crps_full are put against the Climatology's es_fair / crps.
The bar = the best parametric 10-member configuration (any N) per primary metric: fair ES and CRPS, all and Q4.
Paired CIs (2,000 resamples) in skill units, positive = the first method is better: iid over queries and
clustered by session date.

python param_tables.py <si650_root> <e11_labels.parquet> <param_dir> <fe_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_metrics import paired_boot, paired_boot_cluster  # noqa: E402

si650, e11, pdir, fdir, out = (Path(a).expanduser() for a in sys.argv[1:6])
out.mkdir(parents=True, exist_ok=True)
ep_dir = si650 / "data/processed/episodes/q12_h12"
ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "session_date"]).set_index("episode_id")
NS = [10, 50, 100, 200]
PICK = "r4_symctx_orglv [original]"
RETR = ["BM25", "Vol-match", "PredVol-match", "TS-RAG (price)", "Cross-RAG", "Random", PICK, "r4_symctx_lv [original]",
        "r1_symctx [original]", "r3_symctx_slow [scalefree]"]
MET = {"es": "plain ES", "es_fair": "fair ES", "crps": "CRPS"}

# retrievers: per-query metrics per N
fe = {}
seeds = {}
for N in NS:
    t = "esval" if N == 10 else f"esval_all_h{N}"
    p = pd.read_csv(fdir / f"forecast_{t}_per_query.csv.gz")
    fe[N] = {m: g.set_index("query_id").sort_index() for m, g in p.groupby("method")}
    seeds[N] = pd.read_csv(fdir / f"forecast_{t}_seeds.csv").set_index(["method", "subset", "metric"])
clim = fe[10]["Climatology"]
qids = clim.index.to_numpy()
q4 = clim.q4.astype(bool).to_numpy()
day = ep.loc[qids, "session_date"].astype(str).to_numpy()
perm = np.random.default_rng(655).permutation(len(qids))
inA = np.zeros(len(qids), bool)
inA[perm[:len(qids) // 2]] = True
SUBS = {"all": np.ones(len(qids), bool), "Q4": q4, "A": inA, "A Q4": inA & q4}
cm = {met: {s: float(clim[met][m].mean()) for s, m in SUBS.items()} for met in MET}

# parametric: per-query arrays
par = {}
tuning = {}
for f in sorted(pdir.glob("param_*.npz")):
    z = np.load(f, allow_pickle=True)
    assert (z["query_id"] == qids).all(), f"{f.name}: query order differs from forecast_eval"
    for key in z.files:
        if key == "query_id":
            continue
        cfg, nn_, met = key.split("|")
        par.setdefault((cfg, nn_), {})[met] = z[key].astype(np.float64)
    tj = f.with_name(f.stem + "_tuning.json")
    if tj.exists():
        tuning.update(json.loads(tj.read_text()))


def skill(v, met, sub):
    return 1 - float(v[SUBS[sub]].mean()) / cm[met][sub]


rows = []
for (cfg, nn_), d in par.items():
    r = {"method": cfg, "N": nn_, "kind": "parametric"}
    if nn_ == "full":
        for sub in SUBS:
            r[f"es_fair_skill_{sub}"] = skill(d["es_full"], "es_fair", sub)
            r[f"crps_skill_{sub}"] = skill(d["crps_full"], "crps", sub)
            r[f"cov80_{sub}"] = float(d["cov80_full"][SUBS[sub]].mean())
            r[f"log_rms_ratio_{sub}"] = float(d["log_rms_ratio_full"][SUBS[sub]].mean())
    else:
        for sub in SUBS:
            for met in MET:
                r[f"{met}_skill_{sub}"] = skill(d[met], met, sub)
            r[f"cov80_{sub}"] = float(d["cov80"][SUBS[sub]].mean())
            r[f"log_rms_ratio_{sub}"] = float(d["log_rms_ratio"][SUBS[sub]].mean())
    rows.append(r)
for N in NS:
    for m in RETR + ["Climatology"]:
        if m not in fe[N]:
            continue
        d = fe[N][m]
        r = {"method": m, "N": f"N{N}", "kind": "retriever"}
        for sub in SUBS:
            for met in MET:
                r[f"{met}_skill_{sub}"] = skill(d[met].to_numpy(), met, sub)
            r[f"cov80_{sub}"] = float(d["cov80"].to_numpy()[SUBS[sub]].mean())
            r[f"log_rms_ratio_{sub}"] = float(d["log_rms_ratio"].to_numpy()[SUBS[sub]].mean())
        rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv(out / "e20_summary.csv", index=False)

# the bar: best 10-member parametric configuration per primary metric (E11, all 8,000 queries)
p10 = tab[(tab.kind == "parametric") & (tab.N != "full") & ~tab.method.str.startswith("replica")]
bar = {}
for met in ("es_fair", "crps", "es"):
    for sub in ("all", "Q4"):
        i = p10[f"{met}_skill_{sub}"].idxmax()
        bar[f"{met}_{sub}"] = {"method": p10.loc[i, "method"], "N": p10.loc[i, "N"], "skill": float(p10.loc[i, f"{met}_skill_{sub}"])}
pf = tab[(tab.kind == "parametric") & (tab.N == "full")]
best_full = {f"{met}_{sub}": {"method": pf.loc[pf[f"{met}_skill_{sub}"].idxmax(), "method"],
                              "skill": float(pf[f"{met}_skill_{sub}"].max())}
             for met in ("es_fair", "crps") for sub in ("all", "Q4")}


def per_query(name, nn_):
    if name in fe.get(int(nn_[1:]) if nn_ != "full" else 0, {}):
        return {met: fe[int(nn_[1:])][name][met].to_numpy() for met in MET}
    return par[(name, nn_)]


def best_n(m, met, sub):
    """N in NS with the best skill of retriever m for one metric and subset."""
    sk = {N: skill(fe[N][m][met].to_numpy(), met, sub) for N in NS if m in fe[N]}
    return max(sk, key=sk.get)


def ci(a, b, met, sub):
    msk = SUBS[sub]
    dd = a[met][msk] - b[met][msk]
    c = cm[met][sub]
    m, lo, hi = paired_boot(dd, n_boot=2000)
    _, clo, chi = paired_boot_cluster(dd, day[msk], n_boot=2000)
    return -m / c, -hi / c, -lo / c, -chi / c, -clo / c


def seed_side(par_d, met, sub, N):
    """Per-seed skill of the pick minus the parametric skill: all three on one side?"""
    r = seeds[N].loc[(PICK, "all" if sub == "all" else "Q4", met)]
    ps = skill(par_d[met], met, sub)
    ds = [float(r[f"skill_s{j}"]) - ps for j in range(int(r.n_seeds))]
    return " ".join(f"{x:+.4f}" for x in ds)


comp = []
cands = {(v["method"], v["N"]) for k, v in bar.items()}
for extra in [("gauss x har (flat)", "N50"), ("gauss x histgb (flat)", "N50"), ("gauss x predvol (flat)", "N50"),
              ("fhs x predvol (flat)", "N50"), ("replica gauss x har (c 1.1, flat)", "N50")]:
    if extra in par:
        cands.add(extra)
for cfg, nn_ in sorted(cands):
    a = par[(cfg, nn_)]
    for met in MET:
        for sub in ("all", "Q4"):
            base_list = [(PICK, 50, "same budget N=50")]
            base_list += [(b, best_n(b, met, sub), "own best N") for b in ("Vol-match", "BM25")]
            for b, N, why in base_list:
                bd = {m_: fe[N][b][m_].to_numpy() for m_ in MET}
                s, lo, hi, clo, chi = ci(a, bd, met, sub)
                comp.append({"param": cfg, "param_N": nn_, "vs": b, "vs_N": N, "why": why, "metric": met, "subset": sub,
                             "d_skill": s, "ci_low": lo, "ci_high": hi, "cl_ci_low": clo, "cl_ci_high": chi,
                             "pick_seed_minus_param": seed_side(a, met, sub, N) if b == PICK else ""})
comp = pd.DataFrame(comp)
comp.to_csv(out / "e20_ci.csv", index=False)

# reference: pick vs Vol-match on E11 with clustering (round-4 comparison, all queries)
ref = []
for N_v in (50, 100, 200):
    for met in MET:
        for sub in ("all", "Q4"):
            a = {m_: fe[50][PICK][m_].to_numpy() for m_ in MET}
            b = {m_: fe[N_v]["Vol-match"][m_].to_numpy() for m_ in MET}
            s, lo, hi, clo, chi = ci(a, b, met, sub)
            ref.append({"vs": f"Vol-match N={N_v}", "metric": met, "subset": sub, "d_skill": s, "ci_low": lo,
                        "ci_high": hi, "cl_ci_low": clo, "cl_ci_high": chi, "iid_halfwidth": (hi - lo) / 2,
                        "cl_halfwidth": (chi - clo) / 2})
pd.DataFrame(ref).to_csv(out / "e21_pick_vs_volmatch_clustered.csv", index=False)
(out / "bar.json").write_text(json.dumps({"bar_10_members": bar, "best_full_law": best_full,
                                          "tuning": {k: {kk: vv for kk, vv in v.items() if "curve" not in kk}
                                                     for k, v in tuning.items()}}, indent=1))

# markdown
f4 = lambda v: f"{v:+.4f}"
md = ["# E20: parametric path forecasts vs retrievers, E11 pool (8,000 val queries, %d in Q4)\n" % q4.sum(),
      "Skill vs the plain Climatology. 10 members herded from N draws (N=10: raw draws); 'full' = the whole law "
      "(M=1,000; fair ES / CRPS columns hold es_full / crps_full).\n",
      "| Method | N | plain ES all | plain Q4 | fair ES all | fair Q4 | CRPS all | CRPS Q4 | Q4 cov80 | Q4 log rms ratio | A plain | A fair | A Q4 fair |",
      "|---" * 13 + "|"]
show = tab.copy()
show["key"] = show.method + show.N
for _, r in show.sort_values(["kind", "method", "N"]).iterrows():
    g = lambda c: f4(r[c]) if c in r and pd.notna(r[c]) else "–"
    md.append(f"| {r.method} | {r.N} | {g('es_skill_all')} | {g('es_skill_Q4')} | {g('es_fair_skill_all')} | "
              f"{g('es_fair_skill_Q4')} | {g('crps_skill_all')} | {g('crps_skill_Q4')} | {r.cov80_Q4:.3f} | "
              f"{r.log_rms_ratio_Q4:+.3f} | {g('es_skill_A')} | {g('es_fair_skill_A')} | {g('es_fair_skill_A Q4')} |")
md.append("\n## The bar (best 10-member parametric configuration per metric, E11 all)\n")
for k_, v in bar.items():
    md.append(f"- {k_}: **{v['method']} {v['N']}**, skill {v['skill']:+.4f}")
md.append("\nBest full law: " + "; ".join(f"{k_} {v['method']} {v['skill']:+.4f}" for k_, v in best_full.items()))
md.append("\n## Paired CIs, parametric minus retriever (skill units, + = parametric better): iid | day-clustered\n")
md.append("| Parametric | vs | metric | subset | diff | iid CI | clustered CI | pick seeds minus param |")
md.append("|---" * 8 + "|")
for _, r in comp.iterrows():
    md.append(f"| {r.param} {r.param_N} | {r.vs} N={r.vs_N} ({r.why}) | {MET[r.metric]} | {r.subset} | {f4(r.d_skill)} | "
              f"[{f4(r.ci_low)}, {f4(r.ci_high)}] | [{f4(r.cl_ci_low)}, {f4(r.cl_ci_high)}] | {r.pick_seed_minus_param} |")
(out / "e20_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md[-len(comp) - 12:]))
print(json.dumps(bar, indent=1))
