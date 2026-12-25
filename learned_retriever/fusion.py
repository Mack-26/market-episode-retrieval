"""E10 (round 2): fuse the nDCG-optimal learned prior with a query-dependent retriever, val only.

For each query and run, a score becomes its percentile within the 500-candidate pool (average rank / 500).
Fused score, seed by seed:  s_f = (1 - lam) * pct(r1_prior_<labels>_s<seed>) + lam * pct(X_s<seed>)
  X in {r2_es_obs, r2_es (both trained on original, used for either label set), r1_asymobs_<labels>},
  lam in {0, .1, .2, .3, .5, .7, 1}; the prior is the one trained on the label set being scored.
Metrics per seed, then averaged over the 3 seeds per query (scores are never averaged across seeds):
  nDCG@10 under that label set (all, Q4), paired CIs (mean +- 1.96 SE over queries, seed-averaged values)
  against r1_prior (= lam 0 of the same fusion, so the same tie-breaks), BM25, TS-RAG and Cross-RAG;
  ES skill, CRPS skill, cov80 (vs Climatology, see retrieval_metrics.py), hit_rate and vol_ic (mean variant),
  and a paired bootstrap CI on the Q4 ES difference against r1_prior, Vol-match and PredVol-match.
Tie-breaks: one generator per query, default_rng(650 + position in the sorted val pool), as in forecast_eval.py.
Pre-registered pick: per X, the largest lam whose overall nDCG CI against r1_prior includes 0 or is above it
on both label sets.

python fusion.py <si650_root> <baseline_results_dir> <round1_dir> <round2_dir> [--out DIR]
writes <out>/fusion.md and fusion.json (out defaults to round2_dir)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import (climatology_rows, cross_rag_vectors, ensemble_scores, paired_boot,
                               predvol_prediction)

K = 10
SEED = 650
SEEDS = (0, 1, 2)
LAMS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
XS = ("r2_es_obs", "r2_es", "r1_asymobs")
EXTRA_XS = ("r2_es_obs_top10", "r2_es_top10")  # developer's soft top-10 ES variants, fused too when present
LABEL_DIRS = {"original": "q12_h12", "scalefree": "q12_h12_scalefree"}

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("baseline_results_dir")
ap.add_argument("round1_dir")
ap.add_argument("round2_dir")
ap.add_argument("--out")
cli = ap.parse_args()
si650, base_dir, r1, r2 = (Path(a).expanduser() for a in
                           (cli.si650_root, cli.baseline_results_dir, cli.round1_dir, cli.round2_dir))
out_dir = Path(cli.out).expanduser() if cli.out else r2
proc = si650 / "data/processed"
ep_dir = proc / "episodes" / "q12_h12"

ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split"]).sort_values("row")
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
train = (ep.split == "train").to_numpy()
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
del tgt
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
rv = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))
q_edges = np.quantile(rv[train], [0.25, 0.5, 0.75])
step_rms = np.sqrt((np.diff(np.concatenate([np.zeros((len(y), 1)), y], 1), axis=1) ** 2).mean(1))
rms = np.sqrt((y ** 2).mean(1))

# val pools, sorted by query id; the two label sets hold the same pairs
pools = {}
for L, d in LABEL_DIRS.items():
    lab = pd.read_parquet(proc / "labels" / d / "labels.parquet", columns=["query_id", "candidate_id", "query_split", "grade"])
    pools[L] = lab[lab.query_split == "val"].sort_values(["query_id", "candidate_id"], kind="stable").reset_index(drop=True)
assert (pools["original"][["query_id", "candidate_id"]].to_numpy() ==
        pools["scalefree"][["query_id", "candidate_id"]].to_numpy()).all(), "label sets differ in their val pairs"
pairs = pools["original"][["query_id", "candidate_id"]]
k = int(pairs.groupby("query_id").size().iloc[0])
nq = len(pairs) // k
qids = pairs.query_id.to_numpy()[::k]
Q = row_of[qids].to_numpy()
C = row_of[pairs.candidate_id].to_numpy().reshape(nq, k)
G = {L: p.grade.to_numpy().reshape(nq, k) for L, p in pools.items()}
q4 = rv[Q] >= q_edges[2]

tie = np.stack([np.random.default_rng(SEED + qi).permutation(k) for qi in range(nq)])


def as_matrix(df, col="score"):
    m = pairs.merge(df, on=["query_id", "candidate_id"], how="left", validate="1:1")
    assert m[col].notna().all()
    return m[col].to_numpy().reshape(nq, k)


def load_run(folder):
    return as_matrix(pd.read_parquet(folder / "scores.parquet"))


def pct(S):
    return pd.DataFrame(S).rank(axis=1, method="average").to_numpy() / k


def top_k(S):
    return np.lexsort((tie, -S), axis=-1)[:, :K]


DISC = 1 / np.log2(np.arange(2, K + 2))


def ndcg(pick, L):
    g = np.take_along_axis(G[L], pick, 1)
    ideal = (2.0 ** -np.sort(-G[L], 1)[:, :K] - 1) @ DISC
    return np.where(ideal > 0, ((2.0 ** g - 1) @ DISC) / np.where(ideal > 0, ideal, 1), np.nan)


def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def evaluate_pick(pick, L):
    """Per-query metrics and the two aggregate ones (hit_rate, vol_ic) for one ranking."""
    top = np.take_along_axis(C, pick, 1)
    d = ensemble_scores(y[top], y[Q])
    path, vol = y[top].mean(1), step_rms[top].mean(1)
    agg = {}
    for sub, m in (("all", np.ones(nq, bool)), ("Q4", q4)):
        agg[f"hit_rate_{sub}"] = float(np.mean(np.sign(path[m][:, -1]) == np.sign(y[Q][m][:, -1])))
        agg[f"vol_ic_{sub}"] = spearman(vol[m], step_rms[Q][m])
    return {"ndcg": ndcg(pick, L), **d}, agg


def ci_norm(d):
    d = d[~np.isnan(d)]
    se = d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean()), float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]


# fixed baselines
base = pd.read_parquet(base_dir / "scores_tsrag.parquet").merge(
    pd.read_parquet(base_dir / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1")
W_cr = cross_rag_vectors(ret[:, :, 0])
pred_lr, log_rms = predvol_prediction(ep_dir, train, rv, rms)
lrv = np.log(rv + 1e-12)
BASE = {"BM25": as_matrix(base, "BM25"), "TS-RAG (price)": as_matrix(base, "TS-RAG (price)"),
        "Cross-RAG": (W_cr[Q][:, None, :] * W_cr[C]).sum(-1),
        "Vol-match": -np.abs(lrv[Q][:, None] - lrv[C]),
        "PredVol-match": -np.abs(log_rms[C] - pred_lr[Q][:, None])}
del W_cr
clim = ensemble_scores(np.tile(y[climatology_rows(train, K)][None], (nq, 1, 1)), y[Q])
clim_mean = {(met, sub): float(clim[met][m].mean()) for met in ("es", "crps")
             for sub, m in (("all", np.ones(nq, bool)), ("Q4", q4))}

result = {"n_queries": int(nq), "n_q4": int(q4.sum()), "lams": list(LAMS), "baselines": {}, "fusion": {}}
md = [f"# E10 fusion: r1_prior fused with a query-dependent retriever, val ({nq} queries, {int(q4.sum())} in Q4)\n",
      "s_f = (1-lam) pct(r1_prior on the scored label set) + lam pct(X), fused seed by seed, metrics averaged over "
      "seeds. CIs: nDCG mean +- 1.96 SE over queries; ES bootstrap (1,000, rng 650), in skill units "
      "(positive = lower ES than the comparison).\n"]


def summarise(per_q, agg):
    out = {}
    for sub, m in (("all", np.ones(nq, bool)), ("Q4", q4)):
        out[f"ndcg_{sub}"] = float(np.nanmean(per_q["ndcg"][m]))
        for met in ("es", "crps"):
            out[f"{met}_skill_{sub}"] = 1 - float(per_q[met][m].mean()) / clim_mean[(met, sub)]
        out[f"cov80_{sub}"] = float(per_q["cov80"][m].mean())
        out[f"hit_rate_{sub}"] = agg[f"hit_rate_{sub}"]
        out[f"vol_ic_{sub}"] = agg[f"vol_ic_{sub}"]
    return out


def es_ci(a, b, sub):
    m = q4 if sub == "Q4" else np.ones(nq, bool)
    d, lo, hi = paired_boot(a["es"][m] - b["es"][m])
    cm = clim_mean[("es", sub)]
    return [-d / cm, -hi / cm, -lo / cm]


for L in LABEL_DIRS:
    bper = {}
    for b, S in BASE.items():
        per_q, agg = evaluate_pick(top_k(S), L)
        bper[b] = per_q
        result["baselines"][f"{b} | {L}"] = summarise(per_q, agg)
    prior = [pct(load_run(r1 / f"r1_prior_{L}_s{s}")) for s in SEEDS]
    md.append(f"\n## Labels: {L}\n")
    md.append("| X | lam | nDCG | Q4 nDCG | vs r1_prior | Q4 vs r1_prior | vs BM25 | Q4 vs BM25 | vs TS-RAG | Q4 vs TS-RAG "
              "| vs Cross-RAG | Q4 vs Cross-RAG | ES skill | Q4 ES skill | Q4 CRPS skill | Q4 cov80 | Q4 hit | Q4 vol_ic "
              "| Q4 ES vs r1_prior | Q4 ES vs Vol-match | Q4 ES vs PredVol-match |")
    md.append("|---" * 21 + "|")
    prior_per_q = None
    for X in XS + tuple(x for x in EXTRA_XS if (r2 / f"{x}_original_s0").exists()):
        xs = [pct(load_run((r1 / f"{X}_{L}_s{s}") if X.startswith("r1_") else (r2 / f"{X}_original_s{s}")))
              for s in SEEDS]
        for lam in LAMS:
            seeds_pq, seeds_agg = [], []
            for p, x in zip(prior, xs):
                pq_, ag_ = evaluate_pick(top_k((1 - lam) * p + lam * x), L)
                seeds_pq.append(pq_)
                seeds_agg.append(ag_)
            per_q = {m: np.mean([s[m] for s in seeds_pq], axis=0) for m in seeds_pq[0]}
            agg = {m: float(np.mean([s[m] for s in seeds_agg])) for m in seeds_agg[0]}
            if lam == 0.0 and prior_per_q is None:
                prior_per_q = per_q
            r = summarise(per_q, agg)
            for sub, m in (("all", np.ones(nq, bool)), ("Q4", q4)):
                r[f"ndcg_vs_r1_prior_{sub}"] = ci_norm(per_q["ndcg"][m] - prior_per_q["ndcg"][m])
                for b in ("BM25", "TS-RAG (price)", "Cross-RAG"):
                    r[f"ndcg_vs_{b}_{sub}"] = ci_norm(per_q["ndcg"][m] - bper[b]["ndcg"][m])
            r["q4_es_vs_r1_prior"] = es_ci(per_q, prior_per_q, "Q4")
            r["q4_es_vs_Vol-match"] = es_ci(per_q, bper["Vol-match"], "Q4")
            r["q4_es_vs_PredVol-match"] = es_ci(per_q, bper["PredVol-match"], "Q4")
            r["es_vs_r1_prior"] = es_ci(per_q, prior_per_q, "all")
            result["fusion"][f"{X} | {L} | {lam}"] = r
            f = lambda c: f"{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]"
            md.append(f"| {X} | {lam} | {r['ndcg_all']:.4f} | {r['ndcg_Q4']:.4f} | {f(r['ndcg_vs_r1_prior_all'])} | "
                      f"{f(r['ndcg_vs_r1_prior_Q4'])} | {f(r['ndcg_vs_BM25_all'])} | {f(r['ndcg_vs_BM25_Q4'])} | "
                      f"{f(r['ndcg_vs_TS-RAG (price)_all'])} | {f(r['ndcg_vs_TS-RAG (price)_Q4'])} | "
                      f"{f(r['ndcg_vs_Cross-RAG_all'])} | {f(r['ndcg_vs_Cross-RAG_Q4'])} | {r['es_skill_all']:+.4f} | "
                      f"{r['es_skill_Q4']:+.4f} | {r['crps_skill_Q4']:+.4f} | {r['cov80_Q4']:.3f} | "
                      f"{r['hit_rate_Q4']:.3f} | {r['vol_ic_Q4']:.3f} | {f(r['q4_es_vs_r1_prior'])} | "
                      f"{f(r['q4_es_vs_Vol-match'])} | {f(r['q4_es_vs_PredVol-match'])} |")

md.append("\n## Baselines (same tie-breaks)\n")
md.append("| Method | labels | nDCG | Q4 nDCG | ES skill | Q4 ES skill | Q4 CRPS skill | Q4 cov80 | Q4 hit | Q4 vol_ic |")
md.append("|---" * 10 + "|")
for key, r in result["baselines"].items():
    b, L = key.split(" | ")
    md.append(f"| {b} | {L} | {r['ndcg_all']:.4f} | {r['ndcg_Q4']:.4f} | {r['es_skill_all']:+.4f} | {r['es_skill_Q4']:+.4f} | "
              f"{r['crps_skill_Q4']:+.4f} | {r['cov80_Q4']:.3f} | {r['hit_rate_Q4']:.3f} | {r['vol_ic_Q4']:.3f} |")

# pre-registered pick: largest lam with the nDCG CI vs r1_prior reaching 0 or above on both label sets
md.append("\n## Pre-registered pick\n")
picks = {}
for X in XS + tuple(x for x in EXTRA_XS if (r2 / f"{x}_original_s0").exists()):
    ok = [lam for lam in LAMS if all(result["fusion"][f"{X} | {L} | {lam}"]["ndcg_vs_r1_prior_all"][2] >= 0
                                     for L in LABEL_DIRS)]
    picks[X] = max(ok) if ok else None
    md.append(f"- {X}: lam = {picks[X]}")
result["pick"] = picks
(out_dir / "fusion.json").write_text(json.dumps(result, indent=1))
(out_dir / "fusion.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
