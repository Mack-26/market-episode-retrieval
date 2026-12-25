"""Retrieval as a forecast on val: what the futures of each query's top-10 retrieved episodes say about its next hour.

Point-forecast part, same logic as ~/TS-RAG-repo/retrieval_forecast.py (copied, not imported, so that file
stays untouched), restricted to the val queries:
  mean        plain average of the top-10 candidates' future cumulative-return paths
  vol-scaled  each candidate path first multiplied by rv_query / rv_candidate, then averaged
  mse_skill   1 - MSE(forecast) / MSE(zero path) on the 12-step path
  ic          Spearman correlation of forecast vs actual final-step return
  hit_rate    share of queries where the forecast's final-step sign matches the actual sign
  vol_ic      Spearman correlation of the forecast vol (mean RMS of the candidates' future step returns,
              vol-scaled in the vol-scaled variant) vs the query's actual future vol

Distributional part (round 2): the top-10 raw futures are an equal-weight ensemble for the query's path y.
  es, crps, cov80 as defined in retrieval_metrics.py; skill = 1 - mean(metric) / mean(metric of Climatology),
  where Climatology is the same 10 random train futures for every query (rng 650). Lower es/crps is better.
  Paired bootstrap CIs (1,000 resamples over queries, rng 650) on the per-query ES difference against BM25,
  Vol-match, PredVol-match, TS-RAG and Cross-RAG, written in skill units (positive = better than the baseline).

Tie-breaks and Random use one generator per query, default_rng(650 + position of the query in the sorted val
pool file), so they do not depend on which queries or methods are scored. A learned model's point-forecast
numbers are the mean over its seeds (each seed ranked on its own); its distributional numbers average the
per-query metric over seeds first.

Round 3:
  cov80 is read against 0.663, the coverage of a calibrated 10-member ensemble with linear-interpolated
  10%/90% quantiles (0.8 was wrong); cov_minmax (y_h12 inside [min, max] of the members) against 0.818.
  rves = ES / max(rv_q, 0.0019576) per query (train 10th pct of rv), a secondary skill.
  Each learned model also gets its ES skill per seed and the seed sd, and per-seed skill differences against
  every CI baseline (a claim needs all seeds on the same side).
  --pool esval scores the independent 8,000-query val ES pool (runs/round3/es_pool_val, no labels): the
  pairs come from <pool_dir>/labels/q12_h12/labels.parquet, the BM25 / TS-RAG scores from
  <baseline_results_dir> (TS-RAG optional), and each run's scores from scores_esval.parquet. No oracles.
  --extra-bases NAME ... adds more CI baselines, e.g. "r1_symctx [original]".

Round 4:
  --herd N       every method (baselines, priors, Random and runs) takes its top-N by score (same per-query
                 tie-break) and keeps the 10 members picked by energy-distance herding (retrieval_metrics.herd_select).
                 N = 10 (default) is the plain top-10.
  --subset A|B|all  the E11 split: ids = sorted unique query ids of the pool, perm = default_rng(655).permutation,
                 A = ids[perm[:half]], B = the rest. Tie-breaks keep the position of the query in the full pool.
  --only-models "NAME [labels]" ...  keep only these learned models (baselines are always scored).
  es_fair (spread over 2K(K-1)) is reported next to es, with skill, per-seed skill and paired CIs; CRPS gets
  paired CIs too; log_rms_ratio = mean log(member step rms / actual step rms) per subset (0 = right scale).
  Outputs get a _<subset>_h<N> suffix unless subset is all and N is 10.

Round 5:
  --cluster      also a session-date-clustered paired bootstrap (retrieval_metrics.paired_boot_cluster) next to
                 the iid one: columns d_*_cl_ci_low / d_*_cl_ci_high in _ci.csv.
  --n-boot B     bootstrap resamples (default 1000, as before; phase 2 uses 2000).
  Every row also gets <met>_skill_plainclim = skill against the plain Climatology. For the mean rows it equals
  <met>_skill; for the vol-scaled rows <met>_skill stays what it was (against the vol-scaled Climatology).

Final round: --split test scores the official test pools (pool official) or the test ES pool (pool esval, rng
653/654, run scores from scores_estest.parquet). Outputs are then tagged test_all_h<N> / estest_all_h<N>.

python forecast_eval.py <si650_root> <baseline_results_dir> <runs_dir> [<runs_dir> ...] [--out DIR]
    [--pool official|esval --pool-dir DIR] [--extra-bases NAME ...]
writes <out>/forecast_<pool>.md, .csv, _ci.csv, _seeds.csv, _per_query.csv.gz (pool val or esval;
out defaults to the first runs_dir)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import (COV80_TARGET, COVMM_TARGET, climatology_rows, cross_rag_vectors, ensemble_scores,
                               herd_select, log_rms_ratio, paired_boot, paired_boot_cluster, predvol_prediction)

K = 10
N_RANDOM = 20
SEED = 650
EXP_NAMES = {"all": "LR-all", "volq": "LR-volatile-queries", "volonly": "LR-volatile-only"}
CI_BASES = ["BM25", "Vol-match", "PredVol-match", "TS-RAG (price)", "Cross-RAG"]

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("baseline_results_dir")
ap.add_argument("runs_dir", nargs="+")
ap.add_argument("--out")
ap.add_argument("--pool", choices=["official", "esval"], default="official")
ap.add_argument("--pool-dir", help="esval: the processed dir of the ES pool")
ap.add_argument("--extra-bases", nargs="*", default=[], help="more methods to compute paired ES CIs against")
ap.add_argument("--herd", type=int, default=K, help="herd the 10 members out of the top-N (10 = plain top-10)")
ap.add_argument("--subset", choices=["A", "B", "all"], default="all", help="E11 split half")
ap.add_argument("--split-seed", type=int, default=655)
ap.add_argument("--only-models", nargs="*", help='learned models to keep, as "name [labels]"')
ap.add_argument("--split", choices=["val", "test"], default="val", help="test only in the final round")
ap.add_argument("--cluster", action="store_true", help="add session-date-clustered bootstrap CIs")
ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
ap.add_argument("--rv-floor", type=float, default=0.0019576, help="floor on rv_q for the rv-scaled ES")
cli = ap.parse_args()
ESVAL = cli.pool == "esval"
SPLIT = cli.split
TAG = ("esval" if ESVAL else "val") if SPLIT == "val" else ("estest" if ESVAL else "test")
if cli.subset != "all" or cli.herd != K or SPLIT == "test":
    TAG += f"_{cli.subset}_h{cli.herd}"
assert SPLIT == "val" or cli.subset == "all", "the A/B halves are a val-only device"
NH = max(K, cli.herd)
SCORE_FILE = ("scores_esval.parquet" if SPLIT == "val" else "scores_estest.parquet") if ESVAL else "scores.parquet"
si650, base_dir = (Path(a).expanduser() for a in (cli.si650_root, cli.baseline_results_dir))
runs_dirs = [Path(a).expanduser() for a in cli.runs_dir]
out_dir = Path(cli.out).expanduser() if cli.out else runs_dirs[0]
out_dir.mkdir(parents=True, exist_ok=True)
proc = si650 / "data/processed"
ep_dir = proc / "episodes" / "q12_h12"

ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split", "session_date"]).sort_values("row")
assert (ep.row.to_numpy() == np.arange(len(ep))).all()
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
del tgt
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
rv = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))
train = (ep.split == "train").to_numpy()
q_edges = np.quantile(rv[train], [0.25, 0.5, 0.75])
step_rms = np.sqrt((np.diff(np.concatenate([np.zeros((len(y), 1)), y], 1), axis=1) ** 2).mean(1))
rms = np.sqrt((y ** 2).mean(1))
U = np.where(rms[:, None] > 0, y / np.where(rms > 0, rms, 1)[:, None], 0.0)
ubar = U[train].mean(0)

if ESVAL:
    # the independent val ES pool: pairs only, no labels
    lab = pd.read_parquet(Path(cli.pool_dir).expanduser() / "labels/q12_h12/labels.parquet",
                          columns=["query_id", "candidate_id", "query_split"])
    assert (lab.query_split == SPLIT).all()
    lab = lab.drop(columns="query_split")
else:
    # val pools (original labels; the scale-free set has the same pairs) with their distances for the oracles
    lab = pd.read_parquet(proc / "labels/q12_h12/labels.parquet",
                          columns=["query_id", "candidate_id", "query_split", "distance"])
    lab = lab[lab.query_split == SPLIT].drop(columns="query_split")
    sf = pd.read_parquet(proc / "labels/q12_h12_scalefree/labels.parquet",
                         columns=["query_id", "candidate_id", "query_split", "distance"])
    sf = sf[sf.query_split == SPLIT].drop(columns="query_split").rename(columns={"distance": "shape_distance"})
    n_pairs = len(lab)
    lab = lab.merge(sf, on=["query_id", "candidate_id"], validate="1:1")
    assert len(lab) == n_pairs == len(sf), "the two label sets do not hold the same val pairs"
    del sf
lab = lab.sort_values("query_id", kind="stable").reset_index(drop=True)
k = lab.groupby("query_id").size()
assert (k == k.iloc[0]).all()
k = int(k.iloc[0])
# position of each query in the full sorted pool: it seeds the per-query tie-break, whatever the subset
all_ids = lab.query_id.to_numpy()[::k]
qpos = pd.Series(np.arange(len(all_ids)), index=all_ids)
if cli.subset != "all":
    perm = np.random.default_rng(cli.split_seed).permutation(len(all_ids))
    half = all_ids[perm[:len(all_ids) // 2]] if cli.subset == "A" else all_ids[perm[len(all_ids) // 2:]]
    lab = lab[lab.query_id.isin(half)].reset_index(drop=True)
nq = len(lab) // k
qids = lab.query_id.to_numpy()[::k]
assert len(qids) == lab.query_id.nunique()
Q = row_of[qids].to_numpy()
C = row_of[lab.candidate_id].to_numpy().reshape(nq, k)
q4 = rv[Q] >= q_edges[2]
assert (ep.split.to_numpy()[Q] == SPLIT).all()

base = pd.read_parquet(base_dir / "scores_bm25.parquet")
if (base_dir / "scores_tsrag.parquet").exists():
    base = base.merge(pd.read_parquet(base_dir / "scores_tsrag.parquet"), on=["query_id", "candidate_id"], validate="1:1")
base = lab[["query_id", "candidate_id"]].merge(base, on=["query_id", "candidate_id"], how="left", validate="1:1")
assert base.BM25.notna().all(), "BM25 scores missing for some pairs"
lrv = np.log(rv + 1e-12)
W_cr = cross_rag_vectors(ret[:, :, 0])
pred_lr, log_rms = predvol_prediction(ep_dir, train, rv, rms)
S = {"BM25": base["BM25"].to_numpy().reshape(nq, k),
     "Vol-match": -np.abs(lrv[Q][:, None] - lrv[C]),
     "Cross-RAG": (W_cr[Q][:, None, :] * W_cr[C]).sum(-1),
     "PredVol-match": -np.abs(log_rms[C] - pred_lr[Q][:, None]),
     "Calm prior": -rv[C],
     "Flat-future prior": -rms[C],
     "Hub-shape prior": U[C] @ ubar}
if "TS-RAG (price)" in base:
    assert base["TS-RAG (price)"].notna().all()
    S = {"TS-RAG (price)": base["TS-RAG (price)"].to_numpy().reshape(nq, k), **S}
if not ESVAL:
    S["Oracle (original)"] = -lab.distance.to_numpy().reshape(nq, k)
    S["Oracle (scale-free)"] = -lab.shape_distance.to_numpy().reshape(nq, k)
fixed = list(S)
del W_cr
val_rows = np.flatnonzero((ep.split == "val").to_numpy())
print(f"PredVol ridge: corr of predicted and actual log future rms on val {np.corrcoef(pred_lr[val_rows], log_rms[val_rows])[0, 1]:.4f}",
      flush=True)

runs = {}  # model name -> list of score matrices, one per seed
for p in [p for d in runs_dirs for p in sorted(d.iterdir())]:
    if not (p / SCORE_FILE).exists() or not (p / "run.json").exists():
        continue
    meta = json.loads((p / "run.json").read_text())
    name = meta.get("name") or meta["args"]["exp"]
    labels = meta.get("labels") or meta["args"]["labels"]
    if cli.only_models is not None and f"{EXP_NAMES.get(name, name)} [{labels}]" not in cli.only_models:
        continue
    s = pd.read_parquet(p / SCORE_FILE)
    s = lab[["query_id", "candidate_id"]].merge(s, on=["query_id", "candidate_id"], how="left", validate="1:1")
    assert s.score.notna().all(), f"{p.name} has no {TAG} scores for some pairs"
    runs.setdefault(f"{EXP_NAMES.get(name, name)} [{labels}]", []).append(s.score.to_numpy().reshape(nq, k))
print(f"herd N = {cli.herd}, subset {cli.subset}", flush=True)
print(f"pool {TAG}: {nq} val queries ({int(q4.sum())} in Q4); {sum(len(v) for v in runs.values())} runs in {len(runs)} models",
      flush=True)

# one generator per query: tie-break order first, then the Random draws
tie = np.empty((nq, k), dtype=np.int64)
rand = np.empty((N_RANDOM, nq, NH), dtype=np.int64)
for qi, pos in enumerate(qpos[qids].to_numpy()):
    r = np.random.default_rng(SEED + int(pos))
    tie[qi] = r.permutation(k)
    for j in range(N_RANDOM):
        rand[j, qi] = r.permutation(k)[:NH]


def herd_top(top_n):
    """top_n: (nq, N) candidate positions in score order -> the (nq, K) kept ones (all of them if N = K)."""
    if top_n.shape[1] <= K:
        return top_n[:, :K]
    sel = herd_select(y[np.take_along_axis(C, top_n, 1)], K)
    return np.take_along_axis(top_n, sel, 1)


def top_k(score):
    return herd_top(np.lexsort((tie, -score), axis=-1)[:, :NH])


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def point_scores(top):
    """top: (nq, K) episode rows -> point-forecast metrics per variant, overall and Q4."""
    scale = rv[Q][:, None] / np.maximum(rv[top], 1e-12)
    res = {}
    for variant, (path, vol) in {"mean": (y[top].mean(1), step_rms[top].mean(1)),
                                 "vol-scaled": ((y[top] * scale[..., None]).mean(1), (step_rms[top] * scale).mean(1))}.items():
        for subset, m in (("all", np.ones(nq, bool)), ("Q4", q4)):
            t = y[Q][m]
            res[(variant, subset)] = {
                "mse_skill": 1 - np.mean((path[m] - t) ** 2) / np.mean(t ** 2),
                "ic": spearman(path[m][:, -1], t[:, -1]),
                "hit_rate": float(np.mean(np.sign(path[m][:, -1]) == np.sign(t[:, -1]))),
                "vol_ic": spearman(vol[m], step_rms[Q][m])}
    return res


def dist_scores(top):
    """top: (nq, K) episode rows -> per-query es, crps, cov80 on the raw futures, and on the vol-scaled ones."""
    out = ensemble_scores(y[top], y[Q])
    out["rves"] = out["es"] / np.maximum(rv[Q], cli.rv_floor)
    out["log_rms_ratio"] = log_rms_ratio(y[top], y[Q])
    scale = rv[Q][:, None] / np.maximum(rv[top], 1e-12)
    vs = ensemble_scores(y[top] * scale[..., None], y[Q])
    vs["log_rms_ratio"] = log_rms_ratio(y[top] * scale[..., None], y[Q])
    out.update({f"vs_{m}": v for m, v in vs.items()})
    return out


def mean_of(results):
    return {key: pd.DataFrame([r[key] for r in results]).mean().to_dict() for key in results[0]}


def mean_dist(results):
    return {m: np.mean([r[m] for r in results], axis=0) for m in results[0]}


clim_top = np.tile(climatology_rows(train, K), (nq, 1))
point, dist = {}, {}
rand_top = [np.take_along_axis(C, herd_top(p), 1) for p in rand]
point["Random"] = mean_of([point_scores(t) for t in rand_top])
dist["Random"] = mean_dist([dist_scores(t) for t in rand_top])
del rand_top
point["Climatology"] = point_scores(clim_top)
dist["Climatology"] = dist_scores(clim_top)
for m in fixed:
    top = np.take_along_axis(C, top_k(S[m]), 1)
    point[m], dist[m] = point_scores(top), dist_scores(top)
SEED_METS = ("es", "es_fair", "crps", "rves")
seed_dist = {}  # model -> per-seed per-query es, es_fair, crps, rves
for m, mats in sorted(runs.items()):
    tops = [np.take_along_axis(C, top_k(s), 1) for s in mats]
    point[m] = mean_of([point_scores(t) for t in tops])
    per_seed = [dist_scores(t) for t in tops]
    dist[m] = mean_dist(per_seed)
    seed_dist[m] = [{x: d[x] for x in SEED_METS} for d in per_seed]
    print(f"  scored {m} ({len(mats)} seeds)", flush=True)

subsets = (("all", np.ones(nq, bool)), ("Q4", q4))
rows = []
for m in point:
    for (variant, subset), r in point[m].items():
        mask = dict(subsets)[subset]
        extra = {}
        pre = "" if variant == "mean" else "vs_"  # raw ensemble, or each member rescaled by rv_q / rv_c
        for met in ("es", "es_fair", "crps") + (("rves",) if variant == "mean" else ()):
            extra[f"{met}"] = float(dist[m][pre + met][mask].mean())
            extra[f"{met}_skill"] = 1 - extra[met] / float(dist["Climatology"][pre + met][mask].mean())
            extra[f"{met}_skill_plainclim"] = 1 - extra[met] / float(dist["Climatology"][met][mask].mean())
        extra["cov80"] = float(dist[m][pre + "cov80"][mask].mean())
        extra["cov80_err"] = abs(extra["cov80"] - COV80_TARGET)
        extra["cov_minmax"] = float(dist[m][pre + "cov_minmax"][mask].mean())
        extra["covmm_err"] = abs(extra["cov_minmax"] - COVMM_TARGET)
        extra["log_rms_ratio"] = float(dist[m][pre + "log_rms_ratio"][mask].mean())
        rows.append({"method": m, "n_seeds": len(runs.get(m, [None])), "variant": variant, "subset": subset, **r, **extra})
df = pd.DataFrame(rows)
df.to_csv(out_dir / f"forecast_{TAG}.csv", index=False)

# per-query distributional metrics, for later paired comparisons (fusion, extra CIs)
pq = []
for m in dist:
    pq.append(pd.DataFrame({"query_id": qids, "q4": q4, "method": m,
                            **{met: dist[m][met] for met in ("es", "es_fair", "crps", "cov80", "cov_minmax", "rves",
                                                             "log_rms_ratio")}}))
pd.concat(pq).to_csv(out_dir / f"forecast_{TAG}_per_query.csv.gz", index=False)

ci_bases = [b for b in CI_BASES + cli.extra_bases if b in dist]
missing = [b for b in CI_BASES + cli.extra_bases if b not in dist]
if missing:
    print(f"CI baselines not available on this pool: {missing}", flush=True)


def seed_skills(m, met, mask):
    """ES skill of each seed of model m (or the single value of a fixed method)."""
    clim = float(dist["Climatology"][met][mask].mean())
    if m in seed_dist:
        return [1 - float(d[met][mask].mean()) / clim for d in seed_dist[m]]
    return [1 - float(dist[m][met][mask].mean()) / clim]


q_day = ep.session_date.astype(str).to_numpy()[Q]
ci_rows = []
for m in dist:
    for b in ci_bases:
        if m == b:
            continue
        for subset, mask in subsets:
            row = {"method": m, "vs": b, "subset": subset}
            for met in SEED_METS:
                clim = float(dist["Climatology"][met][mask].mean())
                diff = dist[m][met][mask] - dist[b][met][mask]
                d, lo, hi = paired_boot(diff, n_boot=cli.n_boot)
                # skill units: positive means lower ES than the baseline
                pre = {"es": "d_es", "rves": "d_rves", "es_fair": "d_esf", "crps": "d_crps"}[met]
                row.update({f"{pre}_skill": -d / clim, f"{pre}_ci_low": -hi / clim, f"{pre}_ci_high": -lo / clim})
                if cli.cluster:
                    _, lo, hi = paired_boot_cluster(diff, q_day[mask], n_boot=cli.n_boot)
                    row.update({f"{pre}_cl_ci_low": -hi / clim, f"{pre}_cl_ci_high": -lo / clim})
            # per-seed differences in skill (against the baseline's seed mean when it is a learned model too)
            for met, sfx in (("es", ""), ("es_fair", "_esf"), ("crps", "_crps")):
                sb = float(np.mean(seed_skills(b, met, mask)))
                ds = [x - sb for x in seed_skills(m, met, mask)]
                key = "seed_d_es_skill" if met == "es" else f"seed_d{sfx}_skill"
                row.update({key: " ".join(f"{x:+.4f}" for x in ds),
                            f"seeds_same_side{sfx}": bool(all(x > 0 for x in ds) or all(x < 0 for x in ds))})
            ci_rows.append(row)
ci = pd.DataFrame(ci_rows)
ci = ci.rename(columns={"d_es_ci_low": "ci_low", "d_es_ci_high": "ci_high"})
ci.to_csv(out_dir / f"forecast_{TAG}_ci.csv", index=False)

seed_rows = []
for m in seed_dist:
    for subset, mask in subsets:
        for met in SEED_METS:
            sk = seed_skills(m, met, mask)
            seed_rows.append({"method": m, "subset": subset, "metric": met, "n_seeds": len(sk),
                              **{f"skill_s{j}": v for j, v in enumerate(sk)},
                              "mean": float(np.mean(sk)), "sd": float(np.std(sk, ddof=1)) if len(sk) > 1 else np.nan})
seeds_df = pd.DataFrame(seed_rows)
seeds_df.to_csv(out_dir / f"forecast_{TAG}_seeds.csv", index=False)

pool_txt = f"independent {SPLIT} ES pool (no labels)" if ESVAL else f"official labelled {SPLIT} pool"
herd_txt = f", members herded from the top-{cli.herd}" if cli.herd > K else ""
md = [f"# Retrieval as forecast, {pool_txt}, subset {cli.subset} ({nq} queries, {int(q4.sum())} in Q4), top-{K}{herd_txt}\n",
      "Learned models: mean over seeds. Zero-path forecast has mse_skill 0. ES / CRPS / rv-scaled ES skill are "
      "against Climatology (10 fixed random train futures). cov80 is the share of queries whose h12 return falls "
      f"in the ensemble's 10-90% band; a calibrated 10-member ensemble with linear-interpolated quantiles covers "
      f"{COV80_TARGET} (not 0.8). cov_minmax uses [min, max] of the members, calibrated target {COVMM_TARGET}.\n"]
md.append("\n## Distributional (raw top-10 futures as an ensemble)\n")
md.append("| Method | ES skill | fair ES skill | rvES skill | CRPS skill | cov80 | cov_mm | Q4 ES skill | Q4 fair ES skill "
          f"| Q4 rvES skill | Q4 CRPS skill | Q4 cov80 | Q4 abs(cov80-{COV80_TARGET}) | Q4 cov_mm | Q4 abs(cov_mm-{COVMM_TARGET}) "
          "| Q4 log rms ratio |")
md.append("|---" * 16 + "|")
dm = df[df.variant == "mean"].set_index(["method", "subset"])
for m in point:
    a, b = dm.loc[(m, "all")], dm.loc[(m, "Q4")]
    md.append(f"| {m} | {a.es_skill:+.4f} | {a.es_fair_skill:+.4f} | {a.rves_skill:+.4f} | {a.crps_skill:+.4f} | {a.cov80:.3f} | "
              f"{a.cov_minmax:.3f} | {b.es_skill:+.4f} | {b.es_fair_skill:+.4f} | {b.rves_skill:+.4f} | {b.crps_skill:+.4f} | "
              f"{b.cov80:.3f} | {b.cov80_err:.3f} | {b.cov_minmax:.3f} | {b.covmm_err:.3f} | {b.log_rms_ratio:+.3f} |")
md.append("\n## ES skill per seed (learned models)\n")
md.append("| Method | all: seeds | all: mean | all: sd | Q4: seeds | Q4: mean | Q4: sd |")
md.append("|---" * 7 + "|")
sdm = seeds_df[seeds_df.metric == "es"].set_index(["method", "subset"])
for m in seed_dist:
    cells = []
    for subset in ("all", "Q4"):
        r = sdm.loc[(m, subset)]
        vals = " ".join(f"{r[f'skill_s{j}']:+.4f}" for j in range(int(r.n_seeds)))
        cells += [vals, f"{r['mean']:+.4f}", f"{r['sd']:.4f}" if r.n_seeds > 1 else "–"]
    md.append(f"| {m} | " + " | ".join(cells) + " |")
md.append("\n## ES difference vs baselines, in skill units (positive = better), paired bootstrap 95% CI\n")
md.append("A * marks a learned model whose 3 seeds all fall on the same side of the baseline.\n")
md.append("| Method | " + " | ".join(f"vs {b} | Q4 vs {b}" for b in ci_bases) + " |")
md.append("|---" * (1 + 2 * len(ci_bases)) + "|")
cim = ci.set_index(["method", "vs", "subset"])
for m in point:
    cells = []
    for b in ci_bases:
        for subset in ("all", "Q4"):
            if (m, b, subset) in cim.index:
                r = cim.loc[(m, b, subset)]
                star = "*" if (m in seed_dist and r.seeds_same_side) else ""
                cells.append(f"{r.d_es_skill:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]{star}")
            else:
                cells.append("–")
    md.append(f"| {m} | " + " | ".join(cells) + " |")
for variant in ("mean", "vol-scaled"):
    md.append(f"\n## Point forecast, {variant}\n")
    md.append("| Method | mse_skill | ic | hit_rate | vol_ic | Q4 mse_skill | Q4 ic | Q4 hit_rate | Q4 vol_ic |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for m, res in point.items():
        a, b = res[(variant, "all")], res[(variant, "Q4")]
        md.append(f"| {m} | " + " | ".join(f"{r[x]:.4f}" for r in (a, b) for x in ("mse_skill", "ic", "hit_rate", "vol_ic")) + " |")
(out_dir / f"forecast_{TAG}.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
