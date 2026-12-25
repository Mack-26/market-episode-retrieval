"""Round 6 (E24): the pre-registered direction experiment. Target: sign(y_h12) (fut_cum_ret_h12), zeros dropped.

Regimes (thresholds from train rows only):
  R0 all
  R1 |win_ret| >= train 90th percentile (a large move in the observed hour)
  R2 min_to_close <= 60 at obs_end (the last hour)
  R3 |spy_ret| >= train 90th percentile (a market-wide move)
--part m1   HistGB classifier (sklearn, logistic loss) on the 60 scaled obs features + the 18 context features +
            the three regime flags. Fit on train sessions before 2024-10-01 (the last session before it dropped),
            the number of iterations picked by train-dev (2024-10-01..12-31) log loss. Scored on every val episode
            (and on the E11 queries, for the comparison with M2).
--part m2   the r6_sign retriever (train.py --aux-labels sign --aux-only --sel-metric hit), seeds 0/1/2, on the E11
            queries only (there is no candidate pool for all val episodes): prediction = sign of the mean h12 of the
            top-50 futures, probability = share of the top-50 with h12 > 0. The seed-mean hit is the per-query
            mean of the three hit indicators.
Test: hit rate > 0.5 with the lower end of a session-date-clustered bootstrap CI at 1 - 0.05/8 = 99.375% (two-sided,
10,000 resamples) above 0.5. AUC and Brier are reported; the rules -sign(win_ret) in R1 and sign(spy_ret) in R3, and
the share of up moves (the always-up rule), are references only.

python direction_eval.py <si650_root> <pool_processed_dir> <volfc_dir> <out> --part m1|m2 [--runs-dirs ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEV_START = "2024-10-01"
LEVEL = 1 - 0.05 / 8
N_BOOT = 10000

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("pool_dir")
ap.add_argument("volfc_dir")
ap.add_argument("out")
ap.add_argument("--part", choices=["m1", "m2"], required=True)
ap.add_argument("--runs-dirs", nargs="*", default=[])
ap.add_argument("--x", default="r6_sign [original]")
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--max-iter", type=int, default=1000)
ap.add_argument("--smoke", action="store_true", help="small fit only")
cli = ap.parse_args()
t0 = time.time()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)
ep_dir = Path(cli.si650_root).expanduser() / "data/processed/episodes/q12_h12"


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split", "session_date"]).sort_values("row")
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
n = len(ep)
split = ep.split.to_numpy()
train = split == "train"
sess = ep.session_date.astype(str).to_numpy()
y12 = pd.read_parquet(ep_dir / "targets.parquet", columns=["episode_id", "fut_cum_ret_h12"])
assert (y12.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
y12 = y12.fut_cum_ret_h12.to_numpy(np.float64)
ctx = pd.read_parquet(ep_dir / "context_features.parquet").sort_values("row")
assert (ctx.row.to_numpy() == np.arange(n)).all()
thr = {"R1_abs_win_ret_p90": float(np.nanquantile(np.abs(ctx.win_ret.to_numpy()[train]), 0.9)),
       "R3_abs_spy_ret_p90": float(np.nanquantile(np.abs(ctx.spy_ret.to_numpy()[train]), 0.9)),
       "R2_min_to_close_max": 60}
reg = {"R0": np.ones(n, bool),
       "R1": np.abs(np.nan_to_num(ctx.win_ret.to_numpy())) >= thr["R1_abs_win_ret_p90"],
       "R2": ctx.min_to_close.to_numpy() <= 60,
       "R3": np.abs(np.nan_to_num(ctx.spy_ret.to_numpy())) >= thr["R3_abs_spy_ret_p90"]}
up = (y12 > 0).astype(float)
nz = y12 != 0
log("thresholds (train rows):", thr)


def cl_ci(hit, day, level=LEVEL, nb=N_BOOT, seed=650):
    codes, _ = pd.factorize(day)
    G = codes.max() + 1
    s = np.bincount(codes, weights=hit, minlength=G)
    c = np.bincount(codes, minlength=G).astype(float)
    r = np.random.default_rng(seed)
    b = np.empty(nb)
    for i in range(0, nb, 1000):
        idx = r.integers(0, G, (min(1000, nb - i), G))
        b[i:i + len(idx)] = s[idx].sum(1) / c[idx].sum(1)
    a = (1 - level) / 2
    return float(np.quantile(b, a)), float(np.quantile(b, 1 - a)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def report(name, rows, pred_sign, prob, score):
    """rows: episode rows; pred_sign in {-1, 0, 1} (0 = half a hit); prob = P(up); score = any ranking of up-ness."""
    out_rows = []
    for rg, m in reg.items():
        k = m[rows] & nz[rows]
        r_, ps = rows[k], pred_sign[k]
        act = np.sign(y12[r_])
        hit = np.where(ps == 0, 0.5, (ps == act).astype(float))
        lo, hi, lo95, hi95 = cl_ci(hit, sess[r_])
        row = {"model": name, "regime": rg, "n": int(k.sum()), "n_days": int(len(np.unique(sess[r_]))),
               "hit": float(hit.mean()), "ci_lo_99375": lo, "ci_hi_99375": hi, "ci_lo_95": lo95, "ci_hi_95": hi95,
               "pass": bool(hit.mean() > 0.5 and lo > 0.5), "share_up": float(up[r_].mean()),
               "auc": float(roc_auc_score(up[r_], score[k])) if prob is not None else np.nan,
               "brier": float(np.mean((prob[k] - up[r_]) ** 2)) if prob is not None else np.nan}
        if rg == "R1":
            ref = -np.sign(np.nan_to_num(ctx.win_ret.to_numpy()[r_]))
            row["ref_rule_hit"] = float(np.where(ref == 0, 0.5, ref == act).mean())
        if rg == "R3":
            ref = np.sign(np.nan_to_num(ctx.spy_ret.to_numpy()[r_]))
            row["ref_rule_hit"] = float(np.where(ref == 0, 0.5, ref == act).mean())
        out_rows.append(row)
    return out_rows


# the E11 queries (sorted ids), for both parts
lab = pd.read_parquet(Path(cli.pool_dir).expanduser() / "labels/q12_h12/labels.parquet", columns=["query_id", "candidate_id"])
lab = lab.sort_values("query_id", kind="stable").reset_index(drop=True)
k = int(lab.groupby("query_id").size().iloc[0])
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
E11Q = row_of[lab.query_id.to_numpy()[::k]].to_numpy()

if cli.part == "m1":
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xs = np.load(ep_dir / "features_scaled.npy").reshape(n, -1).astype(np.float32)
    Xs = np.clip(np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0), -10, 10)
    Cx = ctx.drop(columns=["row"]).to_numpy(np.float32)
    F = np.concatenate([Xs, Cx, np.stack([reg["R1"], reg["R2"], reg["R3"]], 1).astype(np.float32)], 1)
    del Xs, Cx
    before = train & (sess < DEV_START)
    emb = sess[before].max()
    fit = before & (sess != emb) & nz
    tdev = train & (sess >= DEV_START) & nz
    if cli.smoke:
        fit = fit & (np.random.default_rng(0).random(n) < 0.05)
    log(f"fit rows {fit.sum():,} (embargo {emb} dropped), train-dev rows {tdev.sum():,}, features {F.shape[1]}")
    clf = HistGradientBoostingClassifier(learning_rate=cli.lr, max_iter=50 if cli.smoke else cli.max_iter,
                                         max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                                         early_stopping=False, random_state=650)
    clf.fit(F[fit], up[fit])
    ll = []
    yt = up[tdev]
    for p in clf.staged_predict_proba(F[tdev]):
        q = np.clip(p[:, 1], 1e-7, 1 - 1e-7)
        ll.append(float(-np.mean(yt * np.log(q) + (1 - yt) * np.log(1 - q))))
    best = int(np.argmin(ll)) + 1
    base = float(-np.mean(yt * np.log(up[fit].mean()) + (1 - yt) * np.log(1 - up[fit].mean())))
    log(f"best iterations {best} (train-dev log loss {ll[best - 1]:.5f}; constant {base:.5f}; first {ll[0]:.5f})")
    clf2 = HistGradientBoostingClassifier(learning_rate=cli.lr, max_iter=best, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0, early_stopping=False,
                                          random_state=650)
    clf2.fit(F[fit], up[fit])
    vrows = np.flatnonzero(split == "val")
    pv = clf2.predict_proba(F[vrows])[:, 1]
    P = np.full(n, np.nan)
    P[vrows] = pv
    rows = report("M1 HistGB (all val)", vrows, np.sign(pv - 0.5), pv, pv)
    rows += report("M1 HistGB (E11 queries)", E11Q, np.sign(P[E11Q] - 0.5), P[E11Q], P[E11Q])
    # the always-up rule, for reference
    rows += report("ref always up (all val)", vrows, np.ones(len(vrows)), None, np.ones(len(vrows)))
    pd.DataFrame(rows).to_csv(out / "e24_m1.csv", index=False)
    (out / "e24_m1.json").write_text(json.dumps({"thresholds": thr, "best_iter": best, "devlogloss": ll,
                                                 "const_logloss": base, "n_val": int(len(vrows)),
                                                 "n_val_nonzero": int(nz[vrows].sum())}, indent=1))
    np.save(out / "e24_m1_pval.npy", pv.astype(np.float32))
    print(pd.DataFrame(rows).round(4).to_string())
else:
    from law_common import E11
    E = E11(cli.si650_root, cli.pool_dir, cli.volfc_dir)
    assert (E.Q == E11Q).all()
    mats = E.score_matrix(cli.x, cli.runs_dirs)
    hits, rows, preds = [], [], {}
    for sd, m in sorted(mats.items()):
        R = E.topn_rows(m, 50)
        mu = E.y[R][:, :, -1].mean(1)
        pr = (E.y[R][:, :, -1] > 0).mean(1)
        preds[sd] = (np.sign(mu), pr, mu)
        rows += report(f"M2 {cli.x} seed {sd} (E11)", E.Q, np.sign(mu), pr, mu)
    # seed mean: per-query mean of the three hit indicators (the 1/2 rule for zero predictions inside report)
    act = np.sign(y12[E.Q])
    hm = np.mean([np.where(p[0] == 0, 0.5, p[0] == act) for p in preds.values()], 0)
    pm = np.mean([p[1] for p in preds.values()], 0)
    mm = np.mean([p[2] for p in preds.values()], 0)
    for rg, msk in reg.items():
        kk = msk[E.Q] & nz[E.Q]
        lo, hi, lo95, hi95 = cl_ci(hm[kk], sess[E.Q][kk])
        per_seed = [r["hit"] for r in rows if r["regime"] == rg]
        rows.append({"model": f"M2 {cli.x} seed mean (E11)", "regime": rg, "n": int(kk.sum()),
                     "n_days": int(len(np.unique(sess[E.Q][kk]))), "hit": float(hm[kk].mean()),
                     "ci_lo_99375": lo, "ci_hi_99375": hi, "ci_lo_95": lo95, "ci_hi_95": hi95,
                     "pass": bool(hm[kk].mean() > 0.5 and lo > 0.5 and min(per_seed) > 0.5),
                     "share_up": float(up[E.Q][kk].mean()), "auc": float(roc_auc_score(up[E.Q][kk], mm[kk])),
                     "brier": float(np.mean((pm[kk] - up[E.Q][kk]) ** 2)), "seed_hits": per_seed})
    rows += report("ref always up (E11)", E.Q, np.ones(E.nq), None, np.ones(E.nq))
    pd.DataFrame(rows).to_csv(out / "e24_m2.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["seed_hits"], errors="ignore").round(4).to_string())
log("done")
