"""Mixed-duration episode retrieval: queries may retrieve episodes of other durations.

Inputs: SI650 episode sets built from the same bar size for several query lengths Q (horizon = Q
bars each), e.g. 5-min bars with Q = 3, 6, 12, 24 (15, 30, 60, 120 minutes), in
<processed>/episodes/q{Q}_h{Q}.

Labels (written to <out>/labels_mixed.parquet):
  queries     QUERIES_PER_SPLIT per split (train/val/test), equally many per duration
  candidates  CANDIDATES_PER_QUERY per query, equally many per duration, uniform within a
              duration's available pool; availability as in label_config.json:
              candidate.future_end <= query.obs_end, same ticker-session excluded; queries
              need >= 2x the per-duration sample available in every duration (SI650 rule)
  relevance   shape distance (as scalefree_labels.py): each future cumulative-return path is
              resampled to N_POINTS evenly spaced fractions of its own horizon and divided by its
              RMS, d = RMSE(z_q, z_c) = sqrt(2 - 2 cos); grades 3/2/1 from the train-train
              quantiles (label_config grade_quantiles)
Rankers (higher = more similar), scored on the observed window only:
  TS-RAG (price)        TS-RAG's rule (chronos-t5-base EOS embedding, L2) on the native-length
                        observed close path exp(cumsum(ret))
  TS-RAG (price, 12pt)  the same path resampled to 12 points first (explicitly time-free)
  BM25                  8-bin words per feature per bar (bins fit on train episodes of all
                        durations), k1 = 1.2, b = 0.75 (now active: documents differ in length)
  Vol-match             -|log rms(ret_q) - log rms(ret_c)|  (per-bar RMS, so lengths compare)
  Same-duration         diagnostic: candidates of the query's own duration first
  Random                mean of 50 seeded permutations
Metrics as evaluate_rankings.py (nDCG@k with gain 2^grade - 1; Recall@k of grade >= 2), plus
the relevance rate by (query duration, candidate duration) and the share of each ranker's
top 10 that has the query's own duration.

Run (GPU): python mixed_pool.py <processed_dir> <out_dir> --bar 5 --q 3 6 12 24
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import ChronosPipeline

QUERIES_PER_SPLIT = 1000
CANDIDATES_PER_QUERY = 500
N_POINTS = 12
GRADE_QUANTILES = (0.05, 0.15, 0.35)
KS = (5, 10, 20)
RELEVANT_GRADE = 2
N_RANDOM = 50
SEED = 650
N_BINS, K1, B = 8, 1.2, 0.75
EMBED_BATCH = 4096

ap = argparse.ArgumentParser()
ap.add_argument("processed_dir")
ap.add_argument("out_dir")
ap.add_argument("--bar", type=int, required=True, help="minutes per bar (for reporting)")
ap.add_argument("--q", type=int, nargs="+", required=True, help="query lengths in bars")
cli = ap.parse_args()
proc, out = Path(cli.processed_dir), Path(cli.out_dir)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)


def resample(paths: np.ndarray, n: int) -> np.ndarray:
    """Linear interpolation of [N, H] paths (implicit 0 at t = 0) at t = k*H/n, k = 1..n."""
    H = paths.shape[1]
    if H == n:
        return paths
    p = np.concatenate([np.zeros((len(paths), 1)), paths], axis=1)
    t = np.arange(1, n + 1) * H / n
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, H)
    w = t - lo
    return p[:, lo] * (1 - w) + p[:, hi] * w


# ---- episodes of every duration -------------------------------------------------------------
eps, feats_raw, feats_scaled, shapes = [], {}, {}, {}
for Q in cli.q:
    d = proc / "episodes" / f"q{Q:02d}_h{Q:02d}"
    e = pd.read_parquet(d / "episodes.parquet", columns=["episode_id", "ticker", "session_date", "obs_end",
                                                        "future_end", "split", "row"])
    y = pd.read_parquet(d / "targets.parquet").filter(like="fut_cum_ret_h").to_numpy(float)
    z = resample(y, N_POINTS)
    r = np.sqrt((z ** 2).mean(1, keepdims=True))
    shapes[Q] = np.where(r > 0, z / np.where(r > 0, r, 1.0), 0.0).astype(np.float32)  # flat future -> z = 0
    feats_raw[Q] = np.load(d / "features_raw.npy", mmap_mode="r")
    feats_scaled[Q] = np.load(d / "features_scaled.npy", mmap_mode="r")
    eps.append(e[e.split != "embargo"].assign(dur=Q))
    print(f"duration {Q} bars ({Q * cli.bar} min): {len(eps[-1])} episodes", flush=True)
ep = pd.concat(eps, ignore_index=True)
for col in ("obs_end", "future_end"):  # naive UTC datetime64 for fast comparisons
    ep[col] = ep[col].dt.tz_convert("UTC").dt.tz_localize(None)
ep["key"] = ep.ticker.astype(str) + "|" + ep.session_date.astype(str)
dur, row = ep.dur.to_numpy(), ep.row.to_numpy()
obs_end, fut_end, key = ep.obs_end.to_numpy(), ep.future_end.to_numpy(), ep.key.to_numpy()

# ---- labels ---------------------------------------------------------------------------------
per_dur_q = QUERIES_PER_SPLIT // len(cli.q)
per_dur_c = CANDIDATES_PER_QUERY // len(cli.q)
pools = {}
for Q in cli.q:
    idx = np.flatnonzero(dur == Q)
    idx = idx[np.argsort(fut_end[idx], kind="stable")]
    pools[Q] = (fut_end[idx], idx)
pairs = []
for split in ("train", "val", "test"):
    for Q in cli.q:
        cand = np.flatnonzero((dur == Q) & (ep.split.to_numpy() == split))
        avail = np.stack([np.searchsorted(pools[C][0], obs_end[cand], side="right") for C in cli.q], 1)
        ok = cand[(avail >= 2 * per_dur_c).all(1)]
        chosen = np.sort(rng.choice(ok, size=min(per_dur_q, len(ok)), replace=False))
        for q in chosen:
            for C in cli.q:
                fe, idx = pools[C]
                n_av = np.searchsorted(fe, obs_end[q], side="right")
                picked, seen = [], set()
                while len(picked) < per_dur_c:
                    for p in rng.integers(0, n_av, size=2 * per_dur_c):
                        if p in seen or key[idx[p]] == key[q]:
                            continue
                        seen.add(p)
                        picked.append(idx[p])
                        if len(picked) == per_dur_c:
                            break
                pairs.append(np.column_stack([np.full(per_dur_c, q), picked]))
        print(f"{split}: {len(chosen)} queries of duration {Q}", flush=True)
pairs = np.concatenate(pairs)
qi, ci = pairs[:, 0], pairs[:, 1]
assert (fut_end[ci] <= obs_end[qi]).all(), "availability violated"
assert (key[ci] != key[qi]).all(), "same ticker-session candidate"

Z = np.zeros((len(ep), N_POINTS), dtype=np.float32)
for Q in cli.q:
    m = dur == Q
    Z[m] = shapes[Q][row[m]]
dist = np.sqrt(((Z[qi] - Z[ci]) ** 2).mean(1))
split_arr = ep.split.to_numpy()
qs, cs = split_arr[qi], split_arr[ci]
thr = np.quantile(dist[(qs == "train") & (cs == "train")], GRADE_QUANTILES)
grade = np.zeros(len(dist), dtype=np.int8)
for g, t in zip((3, 2, 1), thr):
    grade[(grade == 0) & (dist <= t)] = g
labels = pd.DataFrame({"query_id": ep.episode_id.to_numpy()[qi], "candidate_id": ep.episode_id.to_numpy()[ci],
                       "query_split": qs, "candidate_split": cs, "q_dur": dur[qi], "c_dur": dur[ci],
                       "distance": dist.astype(np.float32), "grade": grade})
labels.to_parquet(out / "labels_mixed.parquet", index=False)
print("grade thresholds", thr.round(4), flush=True)

# ---- rankers (observed window only) ----------------------------------------------------------
lab = np.unique(np.concatenate([qi, ci]))
lab_by_dur = {Q: lab[dur[lab] == Q] for Q in cli.q}
pos = np.full(len(ep), -1)
pos[lab] = np.arange(len(lab))  # compact index: only labelled episodes get embeddings / counts
pq_, pc_ = pos[qi], pos[ci]
ret_by_dur = {Q: np.asarray(feats_raw[Q][np.sort(row[ix]), :, 0], dtype=np.float32)[np.argsort(np.argsort(row[ix]))]
              for Q, ix in lab_by_dur.items()}
scores = pd.DataFrame(index=labels.index)

rms = np.zeros(len(ep))
for Q, ix in lab_by_dur.items():
    rms[ix] = np.sqrt((ret_by_dur[Q] ** 2).mean(1))
scores["Vol-match"] = -np.abs(np.log(rms[qi] + 1e-12) - np.log(rms[ci] + 1e-12))
scores["Same-duration"] = (dur[qi] == dur[ci]).astype(float)

# BM25: words = feature x bin per bar; bins, df and avgdl from train episodes of all durations
n_ch = feats_scaled[cli.q[0]].shape[2]
train_X = {Q: np.asarray(feats_scaled[Q][np.sort(row[(dur == Q) & (split_arr == "train")])]) for Q in cli.q}
edges = [np.quantile(np.concatenate([x[:, :, c].ravel() for x in train_X.values()]),
                     np.linspace(0, 1, N_BINS + 1))[1:-1] for c in range(n_ch)]


def counts(X):
    w = np.stack([c * N_BINS + np.searchsorted(edges[c], X[:, :, c]) for c in range(n_ch)], 2).reshape(len(X), -1)
    C = np.zeros((len(X), n_ch * N_BINS), dtype=np.float32)
    np.add.at(C, (np.repeat(np.arange(len(X)), w.shape[1]), w.ravel()), 1)
    return C


C_train = np.concatenate([counts(x) for x in train_X.values()])
df = (C_train > 0).sum(0)
idf = np.log1p((len(C_train) - df + 0.5) / (df + 0.5))
avgdl = C_train.sum(1).mean()
del C_train, train_X
Cm = np.zeros((len(lab), n_ch * N_BINS), dtype=np.float32)
for Q, ix in lab_by_dur.items():
    Cm[pos[ix]] = counts(np.asarray(feats_scaled[Q][np.sort(row[ix])])[np.argsort(np.argsort(row[ix]))])
Wm = Cm * (K1 + 1) / (Cm + K1 * (1 - B + B * Cm.sum(1, keepdims=True) / avgdl))
scores["BM25"] = np.einsum("ij,ij->i", Wm[pc_], (Cm[pq_] > 0) * idf)
del Cm, Wm

# TS-RAG embeddings: native length (one batch stream per duration) and resampled to 12 points
pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-base", device_map="cuda", torch_dtype=torch.bfloat16)


def embed_into(M, ix, X):
    for s in range(0, len(X), EMBED_BATCH):
        e, _ = pipe.embed(torch.from_numpy(np.ascontiguousarray(X[s:s + EMBED_BATCH])))
        M[pos[ix[s:s + EMBED_BATCH]]] = e[:, -1, :].float().numpy()


for name, transform in (("TS-RAG (price)", lambda r: np.exp(np.cumsum(r, 1))),
                        ("TS-RAG (price, 12pt)", lambda r: np.exp(resample(np.cumsum(r, 1).astype(np.float64), 12)))):
    M = np.zeros((len(lab), 768), dtype=np.float32)
    for Q, ix in lab_by_dur.items():
        embed_into(M, ix, transform(ret_by_dur[Q]).astype(np.float32))
    scores[name] = -np.linalg.norm(M[pq_] - M[pc_], axis=1)
    del M
    print(f"scored {name}", flush=True)
methods = ["TS-RAG (price)", "TS-RAG (price, 12pt)", "BM25", "Vol-match", "Same-duration"]


# ---- evaluation ------------------------------------------------------------------------------
def metrics(order, g_all, idcg, n_rel):
    g = g_all[order]
    r = {}
    for k in KS:
        r[f"ndcg@{k}"] = np.sum((2.0 ** g[:k] - 1) / np.log2(np.arange(2, k + 2))) / idcg[k] if idcg[k] > 0 else np.nan
        r[f"recall@{k}"] = (g[:k] >= RELEVANT_GRADE).sum() / n_rel if n_rel else np.nan
    return r


ev = pd.concat([labels, scores[methods]], axis=1)
ev = ev[ev.query_split.isin(["val", "test"])]
rows = []
for qid, grp in ev.groupby("query_id", sort=False):
    g = grp.grade.to_numpy()
    ideal = np.sort(g)[::-1]
    idcg = {k: np.sum((2.0 ** ideal[:k] - 1) / np.log2(np.arange(2, k + 2))) for k in KS}
    n_rel = int((g >= RELEVANT_GRADE).sum())
    same = grp.c_dur.to_numpy() == grp.q_dur.iat[0]
    base = {"query_id": qid, "query_split": grp.query_split.iat[0], "q_dur": grp.q_dur.iat[0], "n_relevant": n_rel}
    tie = rng.permutation(len(g))
    for m in methods:
        order = np.lexsort((tie, -grp[m].to_numpy()))
        rows.append({**base, "method": m, **metrics(order, g, idcg, n_rel), "top10_same_dur": same[order[:10]].mean()})
    rand = [metrics(rng.permutation(len(g)), g, idcg, n_rel) for _ in range(N_RANDOM)]
    rows.append({**base, "method": "Random", **pd.DataFrame(rand).mean().to_dict(), "top10_same_dur": same.mean()})
pq = pd.DataFrame(rows)
pq.to_csv(out / "per_query_mixed.csv", index=False)

summary = {"bar_minutes": cli.bar, "durations_bars": cli.q, "grade_thresholds": thr.tolist(),
           "n_episodes": {str(k): v for k, v in ep.groupby(["dur", "split"]).size().unstack().to_dict("index").items()}}
for split in ("val", "test"):
    sp = pq[pq.query_split == split]
    overall = sp.groupby("method")[["ndcg@10", "recall@10", "top10_same_dur"]].mean()
    by_dur = sp.pivot_table(index="q_dur", columns="method", values="ndcg@10")
    w = sp.pivot(index="query_id", columns="method", values="ndcg@10")
    vs = {}
    for m in methods:
        d = (w[m] - w.Random).dropna()
        vs[m] = {"diff": d.mean(), "ci_low": d.mean() - 1.96 * d.sem(), "ci_high": d.mean() + 1.96 * d.sem()}
    lab_sp = labels[labels.query_split == split]
    rel_rate = lab_sp.assign(rel=lab_sp.grade >= RELEVANT_GRADE).pivot_table(
        index="q_dur", columns="c_dur", values="rel", aggfunc="mean")
    print(f"\n===== {split}: mixed pool, {cli.bar}-min bars, durations {[q * cli.bar for q in cli.q]} min =====")
    print(overall.round(4).to_string())
    print("\nnDCG@10 by query duration (bars):")
    print(by_dur[["Random"] + methods].round(4).to_string())
    print("\nnDCG@10 minus Random (paired, 95% CI):")
    print(pd.DataFrame(vs).T.round(4).to_string())
    print("\nP(grade >= 2) by query duration (rows) x candidate duration (cols), bars:")
    print(rel_rate.round(4).to_string())
    summary[split] = {"overall": overall.to_dict("index"),
                      "ndcg10_by_query_duration": {str(k): v for k, v in by_dur.to_dict("index").items()},
                      "vs_random": vs,
                      "relevance_rate_qdur_x_cdur": {str(k): {str(c): x for c, x in v.items()}
                                                     for k, v in rel_rate.to_dict("index").items()}}
with open(out / "mixed_summary.json", "w") as f:
    json.dump({"definition": __doc__, **summary}, f, indent=2, default=float)
