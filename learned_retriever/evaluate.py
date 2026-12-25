"""Score the learned-retriever runs against both label sets, overall and by query volatility quartile.

Metrics, tiebreaks, Random (mean of 50 shuffles) and the volatility quartiles are exactly those of
tsrag_reproduction/evaluate_rankings.py, and the random generator is consumed in the same order, so
Random, BM25, TS-RAG and Vol-match come out identical to the published tables.

Candidate priors (query-independent, added in round 1; fitted parts use train only):
  Calm prior         -rv_c, the candidate's observed realised vol
  Flat-future prior  -rms(y_c), the RMS of the candidate's known 12-step future path
  Hub-shape prior    <ubar, u_c>, u = y / rms(y) (0 if flat), ubar = mean of u over train episodes
Every pool candidate has future_end <= the query's obs_end, so its future is known at decision time.
Round 2 adds Cross-RAG (min-max scaled cumulative observed path, cosine) and PredVol-match (train-fitted
ridge forecast of the query's future size, candidates ranked by how close their known future size is);
both live in retrieval_metrics.py. Several runs folders can be passed, e.g. round1 and round2.
The best prior per label set (Flat-future for original, Hub-shape for scale-free) gets its own
paired-CI columns. --ref NAME adds paired CIs against the run NAME trained on the same label set.

Round 3: every method also gets paired CIs against TS-RAG (price), Cross-RAG and Vol-match (summary.json keys
vs_<base>, and a second table per label set). Runs trained with --labels both appear in both label tables
as "<name> [both]", like every other run.

Round 4: --herd N re-orders every method's list (baselines, priors and runs; not Random): the top-N by score
(same tie-break), the 10 of them picked by energy-distance herding on the candidates' known futures
(retrieval_metrics.herd_select) first, in the order they were picked, then the other N-10 and the rest of the
pool by score. N = 10 (default) leaves the ranking as it was. The random generator is consumed exactly as before.

Each learned model is trained with 3 seeds. Its per-query metric is the mean over its seeds, and the
paired 95% CIs (mean +- 1.96 SE over queries) use that seed-averaged value.

python evaluate.py <si650_root> <baseline_results_dir> <runs_dir> [<runs_dir> ...] [--splits val] [--only NAME ...] [--ref NAME] [--out DIR]
  baseline_results_dir: holds scores_tsrag.parquet and scores_bm25.parquet
  runs_dir: one or more folders, each holding one folder per run with scores.parquet and run.json (name, labels, seed) from train.py
  --splits: val by default. Test is scored only for the final models, once.
  --only: keep runs whose name is in this list (default: every run)
writes <out>/per_query_<labels>.csv, summary.json, summary.md (out defaults to the first runs_dir)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import cross_rag_vectors, herd_select, predvol_prediction

KS = (5, 10, 20)
RELEVANT_GRADE = 2
N_RANDOM = 50
SEED = 650
QUARTILES = ["Q1 (calmest)", "Q2", "Q3", "Q4 (most volatile)"]
EXP_NAMES = {"all": "LR-all", "volq": "LR-volatile-queries", "volonly": "LR-volatile-only"}  # first-round names
PRIORS = ["Calm prior", "Flat-future prior", "Hub-shape prior"]
BASELINES = ["TS-RAG (price)", "BM25", "Vol-match", "Cross-RAG", "PredVol-match"] + PRIORS
BEST_PRIOR = {"original": "Flat-future prior", "scalefree": "Hub-shape prior"}
EXTRA_CI = {"tsrag": "TS-RAG (price)", "crossrag": "Cross-RAG", "volmatch": "Vol-match"}

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("baseline_results_dir")
ap.add_argument("runs_dir", nargs="+")
ap.add_argument("--splits", default="val", help="comma-separated, e.g. val or val,test")
ap.add_argument("--only", nargs="*", help="run names to keep")
ap.add_argument("--out", help="output folder (default: runs_dir)")
ap.add_argument("--herd", type=int, default=10, help="herd the top-10 out of the top-N (10 = no change)")
ap.add_argument("--ref", help="run name to compare every model against (same training labels), e.g. r1_prior")
# round 8: score against other label files instead of the two stored label sets (columns query_id, candidate_id,
# query_split, grade); repeat as NAME=PATH. Without it nothing changes.
ap.add_argument("--label-file", action="append", default=[], help="NAME=PATH of a labels parquet (round 8)")
# also rank with the project-update baselines stored in scores_euclid_cosine.parquet (Euclidean / cosine on
# all features and on returns, Recency). Without it nothing changes.
ap.add_argument("--extra-baselines", action="store_true", help="add Euclidean / cosine / Recency baselines")
cli = ap.parse_args()
if cli.extra_baselines:
    BASELINES = BASELINES + ["Euclidean (ret)", "Euclidean (all)", "Cosine (ret)", "Cosine (all)", "Recency"]
si650, base_dir = (Path(a).expanduser() for a in (cli.si650_root, cli.baseline_results_dir))
runs_dirs = [Path(a).expanduser() for a in cli.runs_dir]
runs_dir = runs_dirs[0]
splits = cli.splits.split(",")
out_dir = Path(cli.out).expanduser() if cli.out else runs_dir
out_dir.mkdir(parents=True, exist_ok=True)
proc = si650 / "data/processed"
ep_dir = proc / "episodes" / "q12_h12"

scores = pd.read_parquet(base_dir / "scores_tsrag.parquet").merge(
    pd.read_parquet(base_dir / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1")
if cli.extra_baselines:
    n0 = len(scores)
    scores = scores.merge(pd.read_parquet(base_dir / "scores_euclid_cosine.parquet"),
                          on=["query_id", "candidate_id"], validate="1:1")
    assert len(scores) == n0, "scores_euclid_cosine.parquet does not cover every pair"
episodes = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split"]).sort_values("row")
assert (episodes.row.to_numpy() == np.arange(len(episodes))).all()
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
rv_all = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))
rv = pd.Series(rv_all[episodes.row.to_numpy()], index=episodes.episode_id)
q_edges = np.quantile(rv[(episodes.split == "train").to_numpy()], [0.25, 0.5, 0.75])
log_rv = np.log(rv + 1e-12)
scores["Vol-match"] = -np.abs(log_rv[scores.query_id].to_numpy() - log_rv[scores.candidate_id].to_numpy())
# candidate priors
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == episodes.episode_id.to_numpy()).all()
Y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
rms = np.sqrt((Y ** 2).mean(1))
U = np.where(rms[:, None] > 0, Y / np.where(rms > 0, rms, 1)[:, None], 0.0)
ubar = U[(episodes.split == "train").to_numpy()].mean(0)
c_row = pd.Series(episodes.row.to_numpy(), index=episodes.episode_id)[scores.candidate_id].to_numpy()
scores["Calm prior"] = -rv_all[c_row]
scores["Flat-future prior"] = -rms[c_row]
scores["Hub-shape prior"] = U[c_row] @ ubar
q_row = pd.Series(episodes.row.to_numpy(), index=episodes.episode_id)[scores.query_id].to_numpy()
W_cr = cross_rag_vectors(ret[:, :, 0])
scores["Cross-RAG"] = (W_cr[q_row] * W_cr[c_row]).sum(1)
del W_cr
pred_lr, log_rms = predvol_prediction(ep_dir, (episodes.split == "train").to_numpy(), rv_all, rms)
scores["PredVol-match"] = -np.abs(log_rms[c_row] - pred_lr[q_row])
scores["_crow"] = c_row
del tgt, U, pred_lr, log_rms
if cli.herd <= 10:
    del Y

runs = []
for p in [p for d in runs_dirs for p in sorted(d.iterdir())]:
    if not (p / "scores.parquet").exists() or not (p / "run.json").exists():
        continue
    meta = json.loads((p / "run.json").read_text())
    name = meta.get("name") or meta["args"]["exp"]
    if cli.only and name not in cli.only:
        continue
    runs.append((p, EXP_NAMES.get(name, name), meta.get("labels") or meta["args"]["labels"],
                 meta.get("seed", meta["args"]["seed"])))
run_cols = []
for p, name, labels, seed in runs:
    col = f"{name} [{labels}] s{seed}"
    s = pd.read_parquet(p / "scores.parquet").rename(columns={"score": col})
    scores = scores.merge(s, on=["query_id", "candidate_id"], how="left", validate="1:1")
    run_cols.append(col)
print(f"{len(runs)} runs: {', '.join(r[0].name for r in runs)}", flush=True)
methods = BASELINES + run_cols


def metrics(order, grade, ideal_dcg, n_rel):
    g = grade[order]
    r = {}
    for k in KS:
        dcg = np.sum((2.0 ** g[:k] - 1) / np.log2(np.arange(2, k + 2)))
        r[f"ndcg@{k}"] = dcg / ideal_dcg[k] if ideal_dcg[k] > 0 else np.nan
        r[f"recall@{k}"] = (g[:k] >= RELEVANT_GRADE).sum() / n_rel if n_rel else np.nan
    return r


def paired(d):
    d = d.dropna()
    return {"diff": d.mean(), "ci_low": d.mean() - 1.96 * d.sem(), "ci_high": d.mean() + 1.96 * d.sem(), "n": len(d)}


def fmt(p):
    return f"{p['diff']:+.4f} [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]"


summary = {"train_rv_quartile_edges": q_edges.tolist(), "runs": [r[0].name for r in runs], "splits": splits, "herd": cli.herd}
md = []
label_sets = {"original": proc / "labels/q12_h12/labels.parquet",
              "scalefree": proc / "labels/q12_h12_scalefree/labels.parquet"}
if cli.label_file:
    label_sets = {a.split("=", 1)[0]: Path(a.split("=", 1)[1]).expanduser() for a in cli.label_file}
for set_name, set_path in label_sets.items():
    labels = pd.read_parquet(set_path)
    labels = labels[labels.query_split.isin(splits)]
    n_pairs = len(labels)
    labels = labels.merge(scores, on=["query_id", "candidate_id"], validate="1:1")
    # both label sets grade the same (query, candidate) pairs, so nothing may drop out here
    assert len(labels) == n_pairs, f"{set_name}: {n_pairs - len(labels)} pairs have no baseline scores"
    rng = np.random.default_rng(SEED)
    rows = []
    for qid, grp in labels.groupby("query_id", sort=False):
        grade = grp.grade.to_numpy()
        ideal = np.sort(grade)[::-1]
        ideal_dcg = {k: np.sum((2.0 ** ideal[:k] - 1) / np.log2(np.arange(2, k + 2))) for k in KS}
        n_rel = int((grade >= RELEVANT_GRADE).sum())
        base = {"query_id": qid, "query_split": grp.query_split.iat[0],
                "vol_quartile": QUARTILES[int(np.searchsorted(q_edges, rv[qid]))]}
        tiebreak = rng.permutation(len(grade))
        if cli.herd > 10:
            Yc = Y[grp["_crow"].to_numpy()]
        for m in methods:
            order = np.lexsort((tiebreak, -grp[m].to_numpy()))
            if cli.herd > 10:
                top = order[:cli.herd]
                sel = herd_select(Yc[top][None], 10)[0]
                rest = np.setdiff1d(np.arange(len(top)), sel, assume_unique=True)  # kept in score order
                order = np.concatenate([top[sel], top[rest], order[cli.herd:]])
            rows.append({**base, "method": m, **metrics(order, grade, ideal_dcg, n_rel)})
        rand = [metrics(rng.permutation(len(grade)), grade, ideal_dcg, n_rel) for _ in range(N_RANDOM)]
        rows.append({**base, "method": "Random", **pd.DataFrame(rand).mean().to_dict()})
    pq = pd.DataFrame(rows)
    # seed average: "LR-all [original] s0..s2" -> "LR-all [original]"
    lr = pq[pq.method.isin(run_cols)].copy()
    lr["model"] = lr.method.str.rsplit(" ", n=1).str[0]
    metric_cols = [c for c in pq.columns if "@" in c]
    seed_spread = lr.groupby(["query_split", "model", "method"])["ndcg@10"].mean().groupby(
        ["query_split", "model"]).agg(["std", "count"])
    lr_mean = lr.groupby(["query_id", "query_split", "vol_quartile", "model"])[metric_cols].mean().reset_index()
    lr_mean = lr_mean.rename(columns={"model": "method"})
    pq_all = pd.concat([pq[~pq.method.isin(run_cols)], lr_mean], ignore_index=True)
    pq.to_csv(out_dir / f"per_query_{set_name}.csv", index=False)
    models = BASELINES + sorted(lr_mean.method.unique())

    out = {}
    md.append(f"\n## Labels: {set_name}\n")
    for split in splits:
        sp = pq_all[pq_all.query_split == split]
        w = sp.pivot(index="query_id", columns="method", values="ndcg@10")
        quart = sp.drop_duplicates("query_id").set_index("query_id").vol_quartile.reindex(w.index)
        q4 = quart == QUARTILES[-1]
        overall = sp.groupby("method")[metric_cols].mean()
        by_q = sp.pivot_table(index="method", columns="vol_quartile", values="ndcg@10", aggfunc="mean")
        res = {}
        for m in models + ["Random"]:
            r = {"overall": overall.loc[m].to_dict(), "ndcg10_by_quartile": by_q.loc[m].to_dict()}
            if m != "Random":
                r["vs_random"] = paired(w[m] - w["Random"])
                r["vs_random_q4"] = paired((w[m] - w["Random"])[q4])
                if m != "BM25":
                    r["vs_bm25"] = paired(w[m] - w["BM25"])
                    r["vs_bm25_q4"] = paired((w[m] - w["BM25"])[q4])
                for key, b in EXTRA_CI.items():
                    if m != b:
                        r[f"vs_{key}"] = paired(w[m] - w[b])
                        r[f"vs_{key}_q4"] = paired((w[m] - w[b])[q4])
                bp = BEST_PRIOR.get(set_name, "Flat-future prior")
                if m != bp:
                    r["vs_best_prior"] = paired(w[m] - w[bp])
                    r["vs_best_prior_q4"] = paired((w[m] - w[bp])[q4])
                if cli.ref and m.endswith("]") and not m.startswith(cli.ref + " ["):
                    ref = f"{cli.ref} [{m.rsplit('[', 1)[1]}"
                    if ref in w:
                        r["vs_ref"] = paired(w[m] - w[ref])
                        r["vs_ref_q4"] = paired((w[m] - w[ref])[q4])
            if (split, m) in seed_spread.index:
                r["seed_std_ndcg10"] = float(seed_spread.loc[(split, m), "std"])
                r["n_seeds"] = int(seed_spread.loc[(split, m), "count"])
            res[m] = r
        out[split] = res
        md.append(f"\n### {split} ({w.shape[0]} queries, {int(q4.sum())} in Q4), nDCG@10\n")
        bp = BEST_PRIOR.get(set_name, "Flat-future prior")
        rc = f" | vs {cli.ref} | Q4 vs {cli.ref}" if cli.ref else ""
        md.append(f"| Method | All | Q1 | Q2 | Q3 | Q4 | vs Random [95% CI] | Q4 vs Random | vs BM25 | Q4 vs BM25 "
                  f"| vs {bp} | Q4 vs {bp}{rc} | seed sd |")
        md.append("|---" * (14 if cli.ref else 12) + "|")
        for m in ["Random"] + models:
            r = res[m]
            qv = " | ".join(f"{r['ndcg10_by_quartile'][q]:.4f}" for q in QUARTILES)
            vr = fmt(r["vs_random"]) if "vs_random" in r else "–"
            vr4 = fmt(r["vs_random_q4"]) if "vs_random_q4" in r else "–"
            vb = fmt(r["vs_bm25"]) if "vs_bm25" in r else "–"
            vb4 = fmt(r["vs_bm25_q4"]) if "vs_bm25_q4" in r else "–"
            sd = f"{r['seed_std_ndcg10']:.4f}" if "seed_std_ndcg10" in r else "–"
            vp = fmt(r["vs_best_prior"]) if "vs_best_prior" in r else "–"
            vp4 = fmt(r["vs_best_prior_q4"]) if "vs_best_prior_q4" in r else "–"
            ref_txt = ""
            if cli.ref:
                ref_txt = " | " + (fmt(r["vs_ref"]) if "vs_ref" in r else "–") + " | " + \
                          (fmt(r["vs_ref_q4"]) if "vs_ref_q4" in r else "–")
            md.append(f"| {m} | {r['overall']['ndcg@10']:.4f} | {qv} | {vr} | {vr4} | {vb} | {vb4} | {vp} | {vp4}{ref_txt} | {sd} |")
        md.append(f"\n#### {split}, {set_name}: nDCG@10 differences vs TS-RAG, Cross-RAG and Vol-match\n")
        md.append("| Method | All | Q4 | " + " | ".join(f"vs {b} | Q4 vs {b}" for b in EXTRA_CI.values()) + " |")
        md.append("|---" * (3 + 2 * len(EXTRA_CI)) + "|")
        for m in models:
            r = res[m]
            cells = []
            for key in EXTRA_CI:
                cells += [fmt(r[f"vs_{key}"]) if f"vs_{key}" in r else "–",
                          fmt(r[f"vs_{key}_q4"]) if f"vs_{key}_q4" in r else "–"]
            md.append(f"| {m} | {r['overall']['ndcg@10']:.4f} | {r['ndcg10_by_quartile'][QUARTILES[-1]]:.4f} | "
                      + " | ".join(cells) + " |")
    summary[set_name] = out

(out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
(out_dir / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
