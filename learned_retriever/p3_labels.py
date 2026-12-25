"""Phase-3 final: the nine phase-3 label sets on the train / val (/ test) pools, the grade-shift diagnosis, and
nDCG@10 of the frozen rows under each label set, with the frozen blind / baseline / aware picks.

Same definitions as e35_labels.py and e38_labels.py (which stay as they were):
  original, scalefree           stored grades (fixed train thresholds)
  L-pq, L-pq-sf, L-mg9          per-query rank grades (5 / 15 / 35 %)
  L-dec                         h12 class, 5 bp
  L-tail                        tail queries only, train p90 of |h12|
  L-mgPH, L-mgPV                marginal to S9 = first 9 Pool-herd / PredVol-kernel-wherd (tau 0.5) picks
Blind-GBM: HistGB on the train pools only (random_state 0, same features); refitting on the same train rows gives the
same model, which the val run checks against e38's numbers. Picks: the frozen val-A picks (phase3_frozen.json).

  python p3_labels.py --split val  <curves_dir> <out>    val check: reproduces e35 / e38 labels and e38_blind (val-B)
  python p3_labels.py --split test <curves_dir> <out>    test pass: labels on train + val + test, numbers on test
"""
import argparse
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
from phase3_final import AWARE, learned_cols, seed_avg, split_ab, boot  # noqa: E402
from setlevel import KEY, P, R, herd, load_base  # noqa: E402
from setlevel_r9 import vol_dists, wherd  # noqa: E402

LSETS = ["original", "scalefree", "L-pq", "L-pq-sf", "L-dec", "L-tail", "L-mg9", "L-mgPH", "L-mgPV"]
PRIMARY = ["original", "scalefree", "L-pq", "L-mg9", "L-mgPH"]
NEW = ["L-mgPH", "L-mgPV"]
DEC_BP = 0.0005
PV_TAU = 0.5
BLIND = ["Calm prior", "Flat-future prior", "Hub-shape prior", "Central prior", "Outlier prior", "Blind-GBM",
         "Pool-herd (query-blind)"]
# frozen picks (phase3_frozen.json label_sets.picks_fixed_on_val_A), with the full method names
PICKS = {"original": ("Central prior", "PredVol-match", "r2_resid_lam [original]"),
         "scalefree": ("Hub-shape prior", "TS-RAG (price)", "r2_resid_sm [scalefree]"),
         "L-pq": ("Central prior", "PredVol-match", "r2_resid_lam [original]"),
         "L-pq-sf": ("Hub-shape prior", "Cross-RAG", "r2_resid_sm [scalefree]"),
         "L-dec": ("Hub-shape prior", "PredVol-match", "r1_fa [scalefree]"),
         "L-tail": ("Blind-GBM", "PredVol-match", "r1_fa [scalefree]"),
         "L-mg9": ("Hub-shape prior", "PredVol-match", "r1_fa_noctx [original]"),
         "L-mgPH": ("Hub-shape prior", "PredVol-match", "r1_fa [original]"),
         "L-mgPV": ("Blind-GBM", "BM25", "r1_fa [scalefree]")}


def main(split, cdir, out):
    t0 = time.time()
    cdir, out = Path(cdir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val"] + (["test"] if split == "test" else [])
    d = load_base(split)
    ep, row, Y, rv, train = d["ep"], d["row"], d["Y"], d["rv"], d["train"]
    rms = np.sqrt((Y ** 2).mean(1))
    U = np.where(rms[:, None] > 0, Y / np.where(rms > 0, rms, 1)[:, None], 0.0)
    ubar = U[train].mean(0)
    h12 = Y[:, -1]
    p90 = float(np.quantile(np.abs(h12[train]), 0.90))

    orig = pd.read_parquet(P / "labels/q12_h12/labels.parquet")
    orig = orig[orig.query_split.isin(splits)].reset_index(drop=True)
    sf = pd.read_parquet(P / "labels/q12_h12_scalefree/labels.parquet", columns=KEY + ["distance", "grade"])
    orig = orig.merge(sf.rename(columns={"distance": "dist_sf", "grade": "grade_sf"}), on=KEY, how="left", validate="1:1")
    assert orig.dist_sf.notna().all()
    orig["qr"] = row[orig.query_id].to_numpy()
    orig["cr"] = row[orig.candidate_id].to_numpy()
    qr, cr = orig.qr.to_numpy(), orig.cr.to_numpy()
    sp = orig.query_split.to_numpy()
    groups = list(orig.groupby("query_id", sort=False).indices.values())
    assert all(len(ix) == 500 for ix in groups)

    kdist = vol_dists(d, qr, cr)["PredVol kernel"]
    meand, dy = np.empty(len(orig)), np.empty(len(orig))
    mdS = {n: np.empty(len(orig)) for n in NEW}
    inS = {n: np.zeros(len(orig), bool) for n in NEW}
    gain = {n: np.empty(len(orig)) for n in NEW}
    for ix in groups:
        X = Y[cr[ix]]
        D = np.linalg.norm(X[:, None] - X[None], axis=-1)
        dq = np.linalg.norm(X - Y[qr[ix[0]]], axis=1)
        meand[ix] = D.sum(1) / (len(ix) - 1)
        dy[ix] = dq
        w = np.exp(-kdist[ix] / PV_TAU)
        for n, s9 in (("L-mgPH", herd(D, np.arange(len(ix)))[:9]), ("L-mgPV", wherd(D, w / w.sum())[:9])):
            m = D[:, s9].mean(1)
            mdS[n][ix] = m
            gain[n][ix] = 0.9 * m - dq
            inS[n][ix[s9]] = True
    print(f"pool geometry {time.time() - t0:.0f}s", flush=True)

    def pq_grade(v, higher_better=False):
        g = np.zeros(len(v), np.int8)
        for ix in groups:
            x = -v[ix] if higher_better else v[ix]
            r = np.empty(len(ix), np.int64)
            r[np.argsort(x, kind="stable")] = np.arange(len(ix))
            n = len(ix)
            g[ix] = np.select([r < 0.05 * n, r < 0.15 * n, r < 0.35 * n], [3, 2, 1], 0)
        return g

    def grade_excl(v, excl):
        g = np.zeros(len(v), np.int8)
        for ix in groups:
            x = np.where(excl[ix], -np.inf, v[ix])
            r = np.empty(len(ix), np.int64)
            r[np.argsort(-x, kind="stable")] = np.arange(len(ix))
            g[ix] = np.select([r < 25, r < 75, r < 175], [3, 2, 1], 0)
            g[ix[excl[ix]]] = 0
        return g

    dec = lambda x: np.where(x > DEC_BP, 1, np.where(x < -DEC_BP, -1, 0))
    L = {"original": orig.grade.to_numpy(np.int8), "scalefree": orig.grade_sf.to_numpy(np.int8),
         "L-pq": pq_grade(orig.distance.to_numpy(np.float64)), "L-pq-sf": pq_grade(orig.dist_sf.to_numpy(np.float64)),
         "L-mg9": pq_grade(0.9 * meand - dy, higher_better=True)}
    cq, cc = dec(h12[qr]), dec(h12[cr])
    L["L-dec"] = np.where((cq == cc) & (cq != 0), 2, np.where((cq == 0) & (cc == 0), 1, 0)).astype(np.int8)
    ctail = np.abs(h12[cr]) >= p90
    L["L-tail"] = np.where(ctail & (np.sign(h12[qr]) == np.sign(h12[cr])), 2, np.where(ctail, 1, 0)).astype(np.int8)
    for n in NEW:
        L[n] = grade_excl(gain[n], inS[n])
    use = {n: np.ones(len(orig), bool) for n in LSETS}
    use["L-tail"] = np.abs(h12[qr]) >= p90

    # the train / val part must equal the round-8/9 label files exactly
    chk = {"p90_abs_h12_train": p90}
    for n in LSETS[2:]:
        f = R / ("round9/e38" if n in NEW else "round8/e35") / f"labels_{n}.parquet"
        old = pd.read_parquet(f, columns=KEY + ["grade"])
        m = orig[KEY].merge(old, on=KEY, how="left", validate="1:1").grade
        tv = np.isin(sp, ["train", "val"])
        ok = m.notna().to_numpy()
        chk[f"{n}_matches_stored_trainval"] = bool((ok[tv] == use[n][tv]).all()
                                                    and (m.to_numpy()[tv & ok] == L[n][tv & ok]).all())
    print(json.dumps(chk), flush=True)
    assert all(v for k, v in chk.items() if k.endswith("_trainval")), "labels do not reproduce the stored train/val files"
    if split == "test":
        te = sp == "test"
        for n in LSETS[2:]:
            orig.loc[te & use[n], KEY].assign(grade=L[n][te & use[n]]).to_parquet(out / f"labels_test_{n}.parquet", index=False)

    # ---------- grade shares and the shift diagnosis ----------
    edges = d["edges"]
    qQ = np.searchsorted(edges, rv[qr], side="right") + 1
    sess = pd.to_datetime(ep.session_date.astype(str)).to_numpy()
    cyear = pd.DatetimeIndex(sess[cr]).year.to_numpy()
    sh = []
    for n in LSETS:
        for s in splits:
            m = use[n] & (sp == s)
            g = L[n][m]
            r = {"labels": n, "split": s, "queries": int(pd.unique(orig.query_id[m]).size),
                 **{f"g{k}": float((g == k).mean()) for k in (0, 1, 2, 3)}, "g2plus": float((g >= 2).mean())}
            # g>=2 share after reweighting the queries to the train query-vol quartile mix
            mt = use[n] & (sp == "train")
            wt = np.array([np.mean(qQ[mt] == q) for q in (1, 2, 3, 4)])
            per = np.array([np.mean(L[n][m & (qQ == q)] >= 2) if (m & (qQ == q)).any() else np.nan for q in (1, 2, 3, 4)])
            r["g2plus_reweighted_to_train_qmix"] = float(np.nansum(per * wt) / wt[~np.isnan(per)].sum())
            for q in (1, 4):
                r[f"g2plus_Q{q}"] = float(per[q - 1])
            sh.append(r)
    sh = pd.DataFrame(sh)
    sh.to_csv(out / "p3_grade_shares.csv", index=False)
    diag = []
    for s in splits:
        m = sp == s
        diag.append({"split": s, "queries": int(pd.unique(orig.query_id[m]).size),
                     "median_query_rv": float(np.median(rv[qr[m]][::500])),
                     "median_candidate_future_rms": float(np.median(rms[cr[m]])),
                     "median_candidate_rv": float(np.median(rv[cr[m]])),
                     **{f"cand_{y}": float(np.mean(cyear[m] == y)) for y in range(2022, 2027)},
                     **{f"query_Q{q}": float(np.mean(qQ[m][::500] == q)) for q in (1, 2, 3, 4)}})
    diag = pd.DataFrame(diag)
    diag.to_csv(out / "p3_shift_diag.csv", index=False)
    print(sh.round(4).to_string(), "\n", diag.round(5).to_string(), flush=True)

    # ---------- Blind-GBM, train pools only ----------
    feat = np.stack([rms[cr], rv[cr], h12[cr], np.abs(h12[cr]), U[cr] @ ubar, meand], 1)
    tr = sp == "train"
    blind = {}
    for n in LSETS:
        F = np.concatenate([feat, mdS[n][:, None]], 1) if n in NEW else feat
        m_tr = use[n] & tr
        blind[n] = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(F[m_tr], L[n][m_tr]).predict(F)
    print(f"gbm {time.time() - t0:.0f}s", flush=True)

    # ---------- picks on the split's pool ----------
    sm = sp == split
    v = orig[sm].reset_index(drop=True)
    vi = np.flatnonzero(sm)
    lab = d["lab"]
    assert (lab.query_id.to_numpy() == v.query_id.to_numpy()).all() and (lab.candidate_id.to_numpy() == v.candidate_id.to_numpy()).all()
    GI = np.stack(list(v.groupby("query_id", sort=False).indices.values()))
    qm = pd.read_parquet(cdir / "queries.parquet")
    GI = GI[: len(qm)]           # a smoke run covers only the first queries
    assert (qm.query_id.to_numpy() == v.query_id.to_numpy()[GI[:, 0]]).all()
    z = np.load(cdir / "curves.npz")
    info = json.loads((cdir / "entries.json").read_text())
    picks = {l: z["sel"][i, :, 0, :].astype(np.int64) for i, l in enumerate(info["labels"])}
    extra = {"Central prior": -meand[vi], "Outlier prior": meand[vi]}
    for n in NEW:
        extra[f"Outlier-from-S9[{n}]"] = mdS[n][vi]
    for n in LSETS:
        extra[f"Blind-GBM[{n}]"] = blind[n][vi]
    for name, s in learned_cols(lab, AWARE, split).items():
        extra[name] = s
    for k, s in extra.items():
        picks[k] = np.argsort(-s[GI], axis=1, kind="stable")[:, :10]

    # raw nES@10 per query of every curve entry (seed-averaged), for Kendall tau
    ES = seed_avg({l: z["es"][i] for i, l in enumerate(info["labels"])})
    rnd, orc = z["rnd"], z["orc"]
    nes10 = {n: ((rnd - x) / (rnd - orc))[:, 0, 9] for n, x in ES.items()}

    if split == "val":
        inA, inB = split_ab(qm)
        mask = inB
    else:
        mask = np.ones(len(qm), bool)
    day, Q = qm.session_date.to_numpy(), qm.Q.to_numpy()
    disc = 1 / np.log2(np.arange(2, 12))
    rows, ci_rows, srows = [], [], []
    for n in LSETS:
        g = L[n][vi][GI].astype(np.float64)
        gn = 2 ** g - 1
        ideal = (np.sort(gn, 1)[:, ::-1][:, :10] * disc).sum(1)
        ND = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for lab_, s in picks.items():
                ND[lab_] = (np.take_along_axis(gn, s, 1) * disc).sum(1) / ideal
            ND["Random"] = gn.mean(1) * disc.sum() / ideal
        nd = seed_avg(ND)
        nd["Blind-GBM"] = nd[f"Blind-GBM[{n}]"]
        if n in NEW:
            nd["Outlier-from-S9"] = nd[f"Outlier-from-S9[{n}]"]
        for k in [k for k in nd if k.startswith(("Blind-GBM[", "Outlier-from-S9["))]:
            nd.pop(k)
        qu = use[n][vi][GI[:, 0]]
        mk = mask & qu
        bb, qb, ab = PICKS[n]
        for m in nd:
            rows.append({"labels": n, "method": m, "queries": int(mk.sum()), "ndcg10": np.nanmean(nd[m][mk]),
                         "ndcg10_Q4": np.nanmean(nd[m][mk & (Q == 4)]),
                         "role": "blind pick" if m == bb else "baseline pick" if m == qb else "aware pick" if m == ab else ""})
            for ref, rname in ((bb, "blind pick"), (qb, "baseline pick")):
                if m == ref or m == "Random":
                    continue
                for sub, mm in (("all", mk), ("Q4", mk & (Q == 4))):
                    if mm.sum() < 5:
                        continue
                    mu, lo, hi, _ = boot(nd[m][mm] - nd[ref][mm], day[mm])
                    ci_rows.append({"labels": n, "method": m, "ref": f"{rname}: {ref}", "subset": sub,
                                    "diff": mu, "lo": lo, "hi": hi})
        mu, lo, hi, _ = boot(nd[qb][mk] - nd[bb][mk], day[mk])
        mu2, lo2, hi2, _ = boot(nd[ab][mk] - nd[bb][mk], day[mk])
        ms = [m for m in nes10 if m in nd]
        a = np.array([np.nanmean(nd[m][mk]) for m in ms])
        b = np.array([nes10[m][mask].mean() for m in ms])
        plain = [i for i, m in enumerate(ms) if "+" not in m and m != "Pool-herd (query-blind)"]
        ta, tp = kendalltau(a, b), kendalltau(a[plain], b[plain])
        srows.append({"labels": n, "primary": n in PRIMARY, "queries": int(mk.sum()), "random": np.nanmean(nd["Random"][mk]),
                      "blind_pick": bb, "blind": np.nanmean(nd[bb][mk]),
                      "blind_all": {m: round(float(np.nanmean(nd[m][mk])), 4) for m in BLIND + (["Outlier-from-S9"] if n in NEW else [])},
                      "baseline_pick": qb, "baseline": np.nanmean(nd[qb][mk]), "baseline_minus_blind": mu, "lo": lo, "hi": hi,
                      "sound": bool(lo > 0), "aware_pick": ab, "aware": np.nanmean(nd[ab][mk]), "aware_minus_blind": mu2,
                      "aware_lo": lo2, "aware_hi": hi2,
                      "blind_wins": "yes" if hi2 < 0 else ("tie" if lo2 <= 0 else "no"),
                      "tau_n": len(ms), "tau_all": ta.correlation, "tau_plain": tp.correlation, "tau_n_plain": len(plain)})
    nd_tab = pd.DataFrame(rows)
    nd_tab.to_csv(out / "p3_ndcg.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(out / "p3_ndcg_ci.csv", index=False)
    summ = pd.DataFrame(srows)
    summ.to_csv(out / "p3_label_summary.csv", index=False)
    if split == "val":
        # reproduce e38_blind.csv (val-B; e38 used 2,000 resamples, so only the point values are compared)
        old = pd.read_csv(R / "round9/e38/e38_blind.csv")
        dif = []
        for r in summ.itertuples():
            o = old[old.labels == r.labels].iloc[0]
            ob = eval(o.blind_ranks_B)   # a dict written by e38 (our own file)
            dif += [abs(r.random - o.random_B), abs(r.blind - o.blind_B), abs(r.baseline - o.baseline_B),
                    abs(r.aware - o.aware_B)] + [abs(r.blind_all[k] - ob[k]) for k in ob]
            assert o.blind_best_on_A == r.blind_pick and o.baseline_best_on_A == r.baseline_pick and o.aware_best_on_A == r.aware_pick
        chk["e38_blind_valB_max_abs_diff"] = float(max(dif))
        print("e38 reproduction, max abs diff", max(dif), flush=True)
    (out / "p3_label_checks.json").write_text(json.dumps(chk, indent=1))
    write_md(out, split, sh, diag, summ, nd_tab, pd.DataFrame(ci_rows))
    print(f"total {time.time() - t0:.0f}s")


def write_md(out, split, sh, diag, summ, nd, ci):
    tag = "val-B" if split == "val" else "test"
    md = [f"### Grade shares by split (shift diagnosis)\n",
          "| Labels | split | queries | g0 | g1 | g2 | g3 | g>=2 | g>=2 reweighted to train query-vol mix | g>=2 Q1 | g>=2 Q4 |",
          "|---" * 11 + "|"]
    for r in sh.itertuples():
        md.append(f"| {r.labels} | {r.split} | {r.queries} | {r.g0:.3f} | {r.g1:.3f} | {r.g2:.3f} | {r.g3:.3f} | {r.g2plus:.3f} | "
                  f"{r.g2plus_reweighted_to_train_qmix:.3f} | {r.g2plus_Q1:.3f} | {r.g2plus_Q4:.3f} |")
    md.append("\n| split | median query rv | median cand. future rms | median cand. rv | cand. 2022 / 2023 / 2024 / 2025 / 2026 | query Q1..Q4 |")
    md.append("|---" * 6 + "|")
    for r in diag.itertuples():
        md.append(f"| {r.split} | {r.median_query_rv:.5f} | {r.median_candidate_future_rms:.5f} | {r.median_candidate_rv:.5f} | "
                  f"{r.cand_2022:.2f} / {r.cand_2023:.2f} / {r.cand_2024:.2f} / {r.cand_2025:.2f} / {r.cand_2026:.2f} | "
                  f"{r.query_Q1:.2f} / {r.query_Q2:.2f} / {r.query_Q3:.2f} / {r.query_Q4:.2f} |")
    md.append(f"\n### Label-set summary ({tag}; picks frozen on val-A; CIs: 10,000 date-cluster resamples, rng 9651)\n")
    md.append("| Labels | queries | Random | blind pick | blind | baseline pick | baseline | baseline - blind | sound | aware pick | aware "
              "| aware - blind | query-blind ranker wins? | tau vs raw nES@10 (all / plain) |")
    md.append("|---" * 14 + "|")
    for r in summ.itertuples():
        md.append(f"| {r.labels}{' (primary)' if r.primary else ''} | {r.queries} | {r.random:.3f} | {r.blind_pick} | {r.blind:.3f} | "
                  f"{r.baseline_pick} | {r.baseline:.3f} | {r.baseline_minus_blind:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | "
                  f"{'yes' if r.sound else 'no'} | {r.aware_pick} | {r.aware:.3f} | {r.aware_minus_blind:+.3f} "
                  f"[{r.aware_lo:+.3f}, {r.aware_hi:+.3f}] | {r.blind_wins} | {r.tau_all:.3f} / {r.tau_plain:.3f} |")
    md.append("\nBlind rankers: " + "; ".join(f"{r.labels}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.blind_all.items())
                                             for r in summ.itertuples()))
    key = ["Random", "Pool-herd (query-blind)", "Calm prior", "Flat-future prior", "Hub-shape prior", "Central prior",
           "Blind-GBM", "BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match", "PredVol kernel +wk0.5",
           "r2_es_obs [original] +wsnat", "r4_symctx_orglv [original]", "r4_symctx_orglv [original] +herd200",
           "r2_resid_lam [original]", "r2_resid_sm [scalefree]", "r1_fa [original]", "r1_fa [scalefree]", "r1_fa_noctx [original]",
           "r9_es_raw [original]", "r1_prior [original]"]
    LS = list(summ.labels)
    pv = nd.pivot(index="method", columns="labels", values="ndcg10")[LS]
    pv4 = nd.pivot(index="method", columns="labels", values="ndcg10_Q4")[LS]
    for title, t in (("all queries", pv), ("Q4 queries", pv4)):
        md.append(f"\n### nDCG@10 ({tag}, {title}; selected rows, full table p3_ndcg.csv)\n")
        md.append("| Method | " + " | ".join(LS) + " |")
        md.append("|---" * (len(LS) + 1) + "|")
        for m in key:
            if m in t.index:
                md.append(f"| {m} | " + " | ".join(f"{t.loc[m, c]:.3f}" for c in LS) + " |")
    (out / "p3_label_tables.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("curves")
    ap.add_argument("out")
    a = ap.parse_args()
    main(a.split, a.curves, a.out)
