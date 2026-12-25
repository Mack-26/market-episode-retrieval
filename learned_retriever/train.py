"""Learned retriever for the SI650 episode-ranking task, trained on future-outcome relevance.

Default model (round 0, --model sym): each episode's observed hour (12 five-minute bars x 5 train-scaled
features, features_scaled.npy) goes through one shared MLP to a 64-d embedding, and a candidate's score
for a query is -||e_q - e_c||^2 times a learned scale.

Round 1 options:
  --ctx          append the 18 decision-time context features (context_features.parquet), z-scored with
                 train-only mean/sd, to the inputs of both query and candidate
  --model asym   separate query tower f and candidate tower g, score = <f(q), g(c)> * scale (+ b(c))
  --bias         a candidate bias head b(c) on the candidate tower's last hidden layer
  --bias-only    score = b(c), no query tower (a learned candidate prior)
  --cand-future  the candidate tower also sees the candidate's own future path (y_c / train sd per horizon,
                 its scale-free shape u_c, standardized log rms). Allowed because every training list and
                 every pool only holds candidates with future_end <= the query's obs_end (asserted below).
                 The query never gets any future input.
  --early-stop dev   pick the epoch on a train-dev split: 2,000 train queries from sessions >= 2024-10-01
                 (seed 650, same for every run) with 500-candidate pools graded on the fly. Training queries
                 then come from sessions before 2024-10-01 minus the last session before it (embargo).
                 Val is still logged per epoch but never used for the choice.
  --write-test   also score the test pools (final round only). By default only the val pools are loaded.

Round 2 options (defaults keep the round-0/1 behaviour):
  --loss es      proper-scoring-rule loss on the raw future paths Y_raw (whatever --labels says): w = softmax
                 of the list scores, loss_q = [sum_i w_i ||y_ci - y_q|| - 1/2 sum_ij w_i w_j ||y_ci - y_cj||]
                 / max(rv_q, es_floor), rv_q the query's observed rv (decision-time). Lists are never skipped.
  --loss lambda  LambdaRank: pairwise logistic loss over pairs with g_i > g_j, each weighted by the |change in
                 DCG@10| from swapping the two under the current (detached) ranking, over IDCG@10.
  --sel-metric es   pick the epoch by the lowest mean rv-scaled energy score of the top-10 on the dev pools.
  --es-floor     floor on rv_q in the ES scaling; default is the train 10th percentile of rv.
  --es-topk K    (added by the developer, not in the round-2 plan) replace the full-list softmax weights by a
                 soft top-K: w_i = sigmoid(s_i - t) / sum, t halfway between the K-th and (K+1)-th score
                 (detached), so the ensemble being trained is about the top-K that gets evaluated. 0 = off.
  --init-prior DIR  load a round-1 bias-only prior (DIR/model.pt), freeze it, and learn a query term on top:
                 score = b(c) + alpha * <f(q), g'(c)>, alpha starts at 0. Needs --ctx --cand-future.

Round 3 options (defaults keep the earlier behaviour):
  --loss ples    Plackett-Luce ES: per list draw M ordered top-K samples from the PL distribution of the scores
                 (Gumbel top-K), reward = energy score of each equal-weight top-K on the raw paths over
                 max(rv_q, es_floor), leave-one-out baseline over the other M-1 samples, REINFORCE on the PL
                 log-probability. This is the expected ES of exactly the kind of top-K that gets evaluated.
                 --pl-samples M (8), --pl-k K (10).
  --labels both  train on the original and the scale-free grades at once: softmax CE on each (lists with a
                 positive gain for that set), dev nDCG = mean of the two. Thresholds from both label_config.json.
  --loss both_ples  the two softmax CE terms plus 1.0 x the ples term (needs --labels both).
  --init-from DIR   start from DIR/model.pt (full state, strict), after checking the architecture flags match.
  --extra-pool FILE after training, also score the pairs in FILE (the round-3 val ES pool) into
                 scores_esval.parquet. Never used for training or selection.
  --score-from DIR  no training: rebuild the model of DIR from its run.json, load DIR/model.pt strictly, check it
                 reproduces DIR/scores.parquet on val, and write DIR/scores_esval.parquet for --extra-pool.
  --final-dir DIR  final round only, with --score-from: load the official val AND test pools, check the rebuilt
                 model reproduces the stored val scores, then write DIR/scores.parquet (val + test pairs) and, with
                 --extra-pool (which may then hold test queries), DIR/scores_estest.parquet. The original run
                 folder is not written to.
  --check-ples   smoke check: at init, the ples reward of the deterministic top-K must equal es_top10.
  --score-name NAME  round 7: the file the --extra-pool scores go to (in the run folder, or in --final-dir). With
                 --score-from the file must not exist yet, so the E11 scores_esval.parquet files cannot be replaced.

Round 4 options (defaults keep the earlier behaviour):
  --aux-labels logvol  an extra grade set about the size of the next hour: d = |log(rms(y_c) + 1e-7) -
                 log(rms(y_q) + 1e-7)| on the raw cumulative paths, grades 3/2/1 at the 5/15/35% quantiles of d
                 over 200k random train pairs that satisfy the availability rule (rng 650). The thresholds are
                 stored in run.json. Loss: CE(--labels grades) + --aux-weight x CE(logvol grades); the dev and val
                 pools are graded the same way for logging (dev_ndcg10_logvol, val_ndcg10_logvol).
  --aux-only     train on the logvol grades only (still needs --labels for the val pools, normally original).

Round 5 options (defaults keep the earlier behaviour):
  --vol-feats FILE  volfc.parquet from vol_baselines.py: the log sigma-hat columns in --vol-cols (default har har_tod
                 histgb predvol; train rows are 5-fold date-block out-of-fold, other rows the full-train fit), z-scored
                 with train statistics, appended to the inputs (query and candidate side, like --ctx).
  --aux-labels stdpath  grades from the RMSE between the vol-standardised paths y_q / sigma_q and y_c / sigma_c
                 (sigma = exp(ls_<--std-col>) from --vol-feats), 3/2/1 at the 5/15/35% quantiles over the same 200k
                 random train pairs as logvol. With --aux-only it is the whole training signal.
  --aux-labels sign  (E24 groundwork) a = sign(y_q,h12) * y_c,h12 / train sd of h12: positive when the candidate
                 moved the query's way, larger for bigger moves; grades 3/2/1 at the 95/85/65% quantiles of a over
                 the 200k train pairs.
  --rescale-members  the ES used for epoch selection (dev) and logging (val) rescales each member's path by
                 sigma_q / sigma_c (needs --vol-feats; sigma from --std-col).

Round 6 options (defaults keep the earlier behaviour):
  --sel-metric hit    (E24) pick the epoch by the dev hit rate of sign(mean h12 of the top-50 futures) against
                 sign(y_q,h12); queries with y_q,h12 = 0 are dropped, a zero prediction counts as half a hit.
  --sel-metric eslaw  (E28) pick the epoch by the lowest dev plain energy score of the whole law of the top-200
                 futures, each rescaled by sigma_q / sigma_c (needs --vol-feats; sigma from --std-col), raw scale.

Round 9 options (defaults keep the earlier behaviour):
  --es-rescale-loss   the ES loss uses members y_c * sigma_q / sigma_c (sigma from --std-col; needs --vol-feats);
                 the query's own path y_q stays raw, the scaling by max(rv_q, es_floor) is unchanged.
  --sel-metric eswlaw  pick the epoch by the dev mean of the training loss itself: the softmax(score)-weighted
                 energy score over each whole 500-candidate dev pool, over max(rv_q, es_floor), in the loss's view
                 (rescaled members with --es-rescale-loss, raw otherwise).
  --train-start DATE  training queries only from sessions >= DATE (candidates still from all earlier train history).

Training lists are drawn like the evaluation pools: a train query plus L random train candidates whose
outcome is known at the query's decision time (candidate.future_end <= query.obs_end), with the query's
own ticker-session dropped. Pairs are graded with the label set's distance and the train-only thresholds
in label_config.json. Loss: softmax cross-entropy against target weights 2^grade - 1.

--exp picks the training queries/candidates (calm = observed rv below the train median):
  all       every train episode can be a query or a candidate
  volq      queries only from volatile train episodes; candidates from all train episodes
  volonly   calm train episodes removed entirely, as queries and as candidates

python train.py <si650_root> <out_dir> --exp all --labels original --seed 0
writes <out_dir>/<name>_<labels>_s<seed>/{scores.parquet, history.csv, run.json, model.pt}
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("out_dir")
ap.add_argument("--exp", choices=["all", "volq", "volonly"], required=True)
ap.add_argument("--labels", choices=["original", "scalefree", "both"], default="original")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", help="run name (default: --exp); runs are written to <out_dir>/<name>_<labels>_s<seed>")
ap.add_argument("--tag", default="q12_h12")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--steps", type=int, default=200, help="training steps per epoch")
ap.add_argument("--batch", type=int, default=128, help="queries per step")
ap.add_argument("--list-size", type=int, default=256, help="candidates per query")
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--weight-decay", type=float, default=1e-4)
ap.add_argument("--patience", type=int, default=8, help="epochs without a better selection nDCG@10 before stopping")
ap.add_argument("--min-pool", type=int, default=2000, help="drop train queries with fewer available candidates")
ap.add_argument("--early-stop", choices=["val", "dev"], default="val", help="split used to pick the epoch")
ap.add_argument("--dev-start", default="2024-10-01", help="first session of the train-dev split")
ap.add_argument("--dev-queries", type=int, default=2000)
ap.add_argument("--ctx", action="store_true", help="add the 18 context features")
ap.add_argument("--model", choices=["sym", "asym"], default="sym")
ap.add_argument("--bias", action="store_true", help="candidate bias head")
ap.add_argument("--bias-only", action="store_true", help="score = b(c) only")
ap.add_argument("--cand-future", action="store_true", help="candidate tower sees the candidate's known future")
ap.add_argument("--write-test", action="store_true", help="also score the test pools (final round only)")
ap.add_argument("--loss", choices=["softmax", "es", "lambda", "ples", "both_ples"], default="softmax")
ap.add_argument("--sel-metric", choices=["ndcg", "es", "hit", "eslaw", "eswlaw"], default="ndcg",
                help="dev metric used to pick the epoch")
ap.add_argument("--es-floor", type=float, help="floor on the query rv in the ES scaling (default: train 10th pct of rv)")
ap.add_argument("--es-topk", type=int, default=0, help="soft top-K weights in the ES loss (0: softmax over the list)")
ap.add_argument("--init-prior", help="round-1 bias-only run folder to freeze and add a query term to")
ap.add_argument("--pl-samples", type=int, default=8, help="ples: sampled top-K lists per query")
ap.add_argument("--pl-k", type=int, default=10, help="ples: size of the sampled top-K")
ap.add_argument("--init-from", help="run folder whose model.pt to start from (same architecture)")
ap.add_argument("--extra-pool", help="labels.parquet of an extra val pool to score after training")
ap.add_argument("--score-from", help="run folder to rescore on --extra-pool, no training")
# reranker pools hold train-period queries; every availability and session assert still runs. Without it nothing changes.
ap.add_argument("--extra-split", choices=["train"], help="the split the --extra-pool queries come from (reranker pools)")
ap.add_argument("--final-dir", help="final round: write val+test pool scores here (needs --score-from)")
ap.add_argument("--score-name", help="round 7: file name for the --extra-pool scores (default scores_esval.parquet, "
                "or scores_estest.parquet with --final-dir); with --score-from an existing file is never overwritten")
ap.add_argument("--check-ples", action="store_true", help="check the ples reward against es_top10 at init")
ap.add_argument("--aux-labels", choices=["logvol", "stdpath", "sign"], help="extra grade set added to the softmax loss")
ap.add_argument("--aux-weight", type=float, default=1.0, help="weight of the aux CE term")
ap.add_argument("--aux-only", action="store_true", help="train on the aux grades only")
ap.add_argument("--vol-feats", help="volfc.parquet: add vol forecasts as inputs")
ap.add_argument("--vol-cols", nargs="+", default=["har", "har_tod", "histgb", "predvol"])
ap.add_argument("--std-col", default="predvol", help="vol model used by stdpath grades and --rescale-members")
ap.add_argument("--rescale-members", action="store_true", help="rescale members by sigma_q / sigma_c in the ES")
ap.add_argument("--es-rescale-loss", action="store_true", help="round 9: ES loss on members y_c * sigma_q / sigma_c")
ap.add_argument("--train-start", help="round 9: first session of the training queries (YYYY-MM-DD)")
cli = ap.parse_args()
if cli.score_from:
    # take every setting from the saved run, keep only what this call is for
    saved = json.loads((Path(cli.score_from).expanduser() / "run.json").read_text())["args"]
    keep = {"score_from": cli.score_from, "extra_pool": cli.extra_pool, "final_dir": cli.final_dir,
            "score_name": cli.score_name}
    assert cli.extra_pool or cli.final_dir, "--score-from needs --extra-pool"
    for k, v in saved.items():
        setattr(cli, k, v)
    for k, v in keep.items():
        setattr(cli, k, v)
    cli.init_from, cli.check_ples = None, False
    # the final round scores the test pools too; every availability assert below still runs on them
    cli.write_test = bool(cli.final_dir)
assert not cli.final_dir or cli.score_from, "--final-dir needs --score-from"
if cli.loss == "both_ples":
    assert cli.labels == "both", "--loss both_ples needs --labels both"
if cli.labels == "both":
    assert cli.loss in ("softmax", "both_ples"), "--labels both supports the softmax and both_ples losses"
if cli.bias_only:
    cli.model, cli.bias = "asym", True
if cli.cand_future:
    assert cli.model == "asym", "--cand-future needs separate towers (--model asym or --bias-only)"
if cli.sel_metric in ("es", "hit", "eslaw", "eswlaw"):
    assert cli.early_stop == "dev", f"--sel-metric {cli.sel_metric} is computed on the dev pools"
if cli.sel_metric == "eslaw":
    assert cli.vol_feats, "--sel-metric eslaw rescales members and needs --vol-feats"
if cli.es_rescale_loss:
    assert cli.vol_feats and cli.loss == "es", "--es-rescale-loss needs --loss es and --vol-feats"
if cli.sel_metric == "eswlaw":
    assert cli.loss == "es", "--sel-metric eswlaw is the dev value of the ES loss"
if cli.aux_labels or cli.aux_only:
    assert cli.aux_labels and cli.loss == "softmax" and cli.labels != "both", \
        "--aux-labels works with the softmax loss and one --labels set"
if cli.aux_labels == "stdpath" or cli.rescale_members:
    assert cli.vol_feats, "stdpath grades and --rescale-members need --vol-feats"
if cli.init_prior:
    assert cli.model == "asym" and cli.ctx and cli.cand_future and not cli.bias_only, \
        "--init-prior needs --model asym --ctx --cand-future"

t0 = time.time()
root = Path(cli.si650_root).expanduser()
proc = root / "data/processed"
ep_dir = proc / "episodes" / cli.tag
LSETS = ["original", "scalefree"] if cli.labels == "both" else [cli.labels]
lab_dirs = {l: proc / "labels" / (cli.tag if l == "original" else f"{cli.tag}_scalefree") for l in LSETS}
lab_dir = lab_dirs[LSETS[0]]  # the val pools come from here (both label sets hold the same pairs)
cli.name = cli.name or cli.exp
if cli.score_from:
    run_dir = Path(cli.score_from).expanduser()
else:
    run_dir = Path(cli.out_dir).expanduser() / f"{cli.name}_{cli.labels}_s{cli.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(cli.seed)
rng = np.random.default_rng(cli.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- episodes, features, outcomes
ep = pd.read_parquet(ep_dir / "episodes.parquet",
                     columns=["episode_id", "ticker", "session_date", "obs_end", "future_end", "split", "row"])
ep = ep.sort_values("row").reset_index(drop=True)
assert (ep.row.to_numpy() == np.arange(len(ep))).all(), "episode rows are not 0..N-1"
tgt = pd.read_parquet(ep_dir / "targets.parquet")
assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all(), "targets not in row order"
Y_raw = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
rms_raw = np.sqrt(np.mean(Y_raw ** 2, axis=1))
U_raw = np.where((rms_raw == 0)[:, None], 0.0, Y_raw / np.where(rms_raw == 0, 1.0, rms_raw)[:, None])
# same as scalefree_labels.py: each path over its RMS
Ys = {l: (U_raw if l == "scalefree" else Y_raw) for l in LSETS}
Y = Ys[LSETS[0]]
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
thrs = {}
for l in LSETS:
    # thresholds are read from each label set's own label_config.json, never recomputed
    t_ = json.loads((lab_dirs[l] / "label_config.json").read_text())["grade_thresholds"]
    thrs[l] = (t_["grade3_max_distance"], t_["grade2_max_distance"], t_["grade1_max_distance"])
    # the on-the-fly grades must reproduce the stored train labels
    chk = pd.read_parquet(lab_dirs[l] / "labels.parquet", columns=["query_id", "candidate_id", "query_split", "grade"])
    chk = chk[chk.query_split == "train"]
    d_chk = np.sqrt(np.mean((Ys[l][row_of[chk.query_id].to_numpy()] - Ys[l][row_of[chk.candidate_id].to_numpy()]) ** 2,
                            axis=1))
    g_chk = (d_chk <= thrs[l][2]).astype(int) + (d_chk <= thrs[l][1]) + (d_chk <= thrs[l][0])
    agree = float((g_chk == chk.grade.to_numpy()).mean())
    print(f"grade check ({l}) on {len(chk):,} stored train pairs: {agree:.5f} agree", flush=True)
    assert agree > 0.999, f"on-the-fly {l} grades do not match labels.parquet"
    del chk, d_chk, g_chk
thr = thrs[LSETS[0]]

X = np.load(ep_dir / "features_scaled.npy").astype(np.float32).reshape(len(ep), -1)
n_bad = int((~np.isfinite(X)).sum())
X = np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -10, 10)
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
rv = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))

split = ep.split.to_numpy()
train = split == "train"
q_edges = np.quantile(rv[train], [0.25, 0.5, 0.75])
if cli.es_floor is None:
    cli.es_floor = float(np.quantile(rv[train], 0.1))
volatile = rv >= q_edges[1]
obs_end = pd.to_datetime(ep.obs_end, utc=True).astype("int64").to_numpy()
fut_end = pd.to_datetime(ep.future_end, utc=True).astype("int64").to_numpy()
session_key = pd.factorize(ep.ticker.astype(str) + "|" + ep.session_date.astype(str))[0]
sess = ep.session_date.astype(str).to_numpy()

# context features: NaN -> 0, z-score with train-only statistics, clip
if cli.ctx:
    ctx = pd.read_parquet(ep_dir / "context_features.parquet").sort_values("row")
    assert (ctx.row.to_numpy() == np.arange(len(ep))).all(), "context rows are not 0..N-1"
    C = np.nan_to_num(ctx.drop(columns=["row"]).to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu, sd = C[train].mean(0), C[train].std(0)
    C = np.clip((C - mu) / np.where(sd > 0, sd, 1.0), -10, 10).astype(np.float32)
    XQ = np.concatenate([X, C], 1)
    print(f"context features: {C.shape[1]} columns", flush=True)
    del ctx, C
else:
    XQ = X
sig_std = None
if cli.vol_feats:
    vfc = pd.read_parquet(Path(cli.vol_feats).expanduser())
    assert (vfc.row.to_numpy() == np.arange(len(ep))).all(), "volfc rows are not 0..N-1"
    Vf = vfc[[f"ls_{m}" for m in cli.vol_cols]].to_numpy(np.float64)
    assert np.isfinite(Vf).all()
    Vf = np.clip((Vf - Vf[train].mean(0)) / Vf[train].std(0), -10, 10).astype(np.float32)
    XQ = np.concatenate([XQ, Vf], 1)
    sig_std = np.exp(vfc[f"ls_{cli.std_col}"].to_numpy(np.float64))
    print(f"vol features: {cli.vol_cols} (sigma for stdpath / rescaling: {cli.std_col})", flush=True)
    del vfc, Vf
# candidate inputs: the query inputs, plus the candidate's own known future if asked
if cli.cand_future:
    sd_h = Y_raw[train].std(0)
    lr_ = np.log(rms_raw + 1e-6)
    F = np.concatenate([Y_raw / sd_h, U_raw, ((lr_ - lr_[train].mean()) / lr_[train].std())[:, None]], 1)
    F = np.clip(F, -10, 10).astype(np.float32)
    XC = np.concatenate([XQ, F], 1)
    del F, lr_
else:
    XC = XQ

# ---- training queries and candidates for this experiment
q_mask = train & volatile if cli.exp in ("volq", "volonly") else train
c_mask = train & volatile if cli.exp == "volonly" else train
if cli.early_stop == "dev":
    # training queries end before the dev period, with the last session before it dropped as an embargo
    before = train & (sess < cli.dev_start)
    embargo = sess[before].max()
    q_mask = q_mask & before & (sess != embargo)
    print(f"dev split: training queries before {cli.dev_start}, embargo session {embargo} dropped", flush=True)
if cli.train_start:
    q_mask = q_mask & (sess >= cli.train_start)
    print(f"training queries from {cli.train_start} on", flush=True)
c_rows = np.flatnonzero(c_mask)
c_rows = c_rows[np.argsort(fut_end[c_rows], kind="stable")]
q_rows = np.flatnonzero(q_mask)
n_avail = np.searchsorted(fut_end[c_rows], obs_end[q_rows], side="right")
keep = n_avail >= cli.min_pool
q_rows, n_avail = q_rows[keep], n_avail[keep]
print(f"exp={cli.exp} labels={cli.labels} seed={cli.seed} device={dev} model={cli.model} ctx={cli.ctx} "
      f"bias={cli.bias} bias_only={cli.bias_only} cand_future={cli.cand_future} | train queries {len(q_rows):,} "
      f"(last session {sess[q_rows].max()}) candidates {len(c_rows):,} | rv edges {np.round(q_edges, 5).tolist()} "
      f"| non-finite features {n_bad} | inputs q {XQ.shape[1]} c {XC.shape[1]}", flush=True)

aux_thr = None
AUX = cli.aux_labels
if AUX == "stdpath":
    Ystd = Y_raw / sig_std[:, None]
if AUX == "sign":
    sd12 = float(Y_raw[train, -1].std())


def aux_dist_np(q, c):
    """The aux distance (or, for sign, the agreement score) of pairs q (n,) / (n, 1) and c."""
    if AUX == "logvol":
        return np.abs(lrms[c] - lrms[q])
    if AUX == "stdpath":
        return np.sqrt(((Ystd[c] - Ystd[q]) ** 2).mean(-1))
    return np.sign(Y_raw[q, -1]) * Y_raw[c, -1] / sd12


if AUX:
    # train-only thresholds: 200k random train pairs (query, candidate known at its decision time, other session)
    lrms = np.log(rms_raw + 1e-7)
    r_ = np.random.default_rng(650)
    all_c = np.flatnonzero(train)
    all_c = all_c[np.argsort(fut_end[all_c], kind="stable")]
    qq = r_.choice(np.flatnonzero(train), 400_000)
    na_ = np.searchsorted(fut_end[all_c], obs_end[qq], side="right")
    qq, na_ = qq[na_ > 0], na_[na_ > 0]
    cc = all_c[(r_.random(len(qq)) * na_).astype(np.int64)]
    ok_ = session_key[cc] != session_key[qq]
    qq, cc = qq[ok_][:200_000], cc[ok_][:200_000]
    assert len(qq) == 200_000 and (fut_end[cc] <= obs_end[qq]).all() and train[cc].all() and train[qq].all()
    d_ = aux_dist_np(qq, cc)
    if AUX == "sign":
        # higher is better here: grade 3/2/1 above the 95/85/65% quantiles
        aux_thr = tuple(float(v) for v in np.quantile(d_, [0.95, 0.85, 0.65]))
    else:
        aux_thr = tuple(float(v) for v in np.quantile(d_, [0.05, 0.15, 0.35]))
    print(f"{AUX} thresholds (train pairs): {np.round(aux_thr, 5).tolist()}", flush=True)
    lrms_t = torch.from_numpy(lrms).to(dev)
    if AUX == "stdpath":
        Ystd_t = torch.from_numpy(Ystd).to(dev)
    if AUX == "sign":
        y12_t = torch.from_numpy(Y_raw[:, -1].copy()).to(dev)
    del r_, all_c, qq, na_, cc, ok_, d_


def grade_aux_np(q, c):
    d = aux_dist_np(q[:, None], c)
    t = aux_thr
    if AUX == "sign":
        return (d >= t[2]).astype(int) + (d >= t[1]) + (d >= t[0])
    return (d <= t[2]).astype(int) + (d <= t[1]) + (d <= t[0])


XQt = torch.from_numpy(np.ascontiguousarray(XQ)).to(dev)
XCt = XQt if XC is XQ else torch.from_numpy(np.ascontiguousarray(XC)).to(dev)
Yts = {l: torch.from_numpy(Ys[l]).to(dev) for l in LSETS}
Yt = Yts[LSETS[0]]
# the ES / ples losses and the ES selection metric always use the raw paths, never the scale-free shapes
Y_es = Y_raw
assert Y_es is Y_raw and (cli.labels != "scalefree" or Y is not Y_raw)
Yraw_t = torch.from_numpy(Y_es.astype(np.float32)).to(dev)
rv_t = torch.from_numpy(rv.astype(np.float32)).to(dev)
sig_t = torch.from_numpy(sig_std.astype(np.float32)).to(dev) if sig_std is not None else None
key_t = torch.from_numpy(session_key.astype(np.int64)).to(dev)


def sample_batch():
    i = rng.integers(0, len(q_rows), cli.batch)
    q = q_rows[i]
    c = c_rows[(rng.random((cli.batch, cli.list_size)) * n_avail[i][:, None]).astype(np.int64)]
    assert (fut_end[c] <= obs_end[q][:, None]).all(), "a training candidate's future is not known at query time"
    return torch.from_numpy(q).to(dev), torch.from_numpy(c).to(dev)


def grade_aux(q, c):
    t = aux_thr
    if AUX == "sign":
        d = torch.sign(y12_t[q]).unsqueeze(1) * y12_t[c] / sd12
        return (d >= t[2]).long() + (d >= t[1]).long() + (d >= t[0]).long()
    if AUX == "stdpath":
        d = torch.sqrt(((Ystd_t[q].unsqueeze(1) - Ystd_t[c]) ** 2).mean(-1))
    else:
        d = (lrms_t[q].unsqueeze(1) - lrms_t[c]).abs()
    return (d <= t[2]).long() + (d <= t[1]).long() + (d <= t[0]).long()


def grade(q, c, l=None):
    l = l or LSETS[0]
    t, Yl = thrs[l], Yts[l]
    d = torch.sqrt(((Yl[q].unsqueeze(1) - Yl[c]) ** 2).mean(-1))
    return (d <= t[2]).long() + (d <= t[1]).long() + (d <= t[0]).long()


class Encoder(nn.Module):
    """Round-0 model: one shared MLP, negative squared distance."""

    def __init__(self, d_in):
        super().__init__()
        h, p = cli.hidden, cli.dropout
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, cli.dim))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def embed_q(self, x):
        return self.net(x)

    def embed_c(self, x):
        return self.net(x), None

    def score(self, eq, ec, bc=None):  # eq (B, D), ec (B, L, D) -> (B, L)
        return -((eq.unsqueeze(1) - ec) ** 2).sum(-1) * self.log_scale.exp()


class Tower(nn.Module):
    def __init__(self, d_in, bias):
        super().__init__()
        h, p = cli.hidden, cli.dropout
        self.trunk = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(p),
                                   nn.Linear(h, h), nn.GELU(), nn.Dropout(p))
        self.proj = nn.Linear(h, cli.dim)
        self.bias = nn.Linear(h, 1) if bias else None

    def forward(self, x):
        h = self.trunk(x)
        return self.proj(h), (self.bias(h).squeeze(-1) if self.bias is not None else None)


class TwoTower(nn.Module):
    """Query tower f, candidate tower g (optionally with a bias head b). The query tower only ever sees XQ."""

    def __init__(self, d_q, d_c):
        super().__init__()
        self.f = None if cli.bias_only else Tower(d_q, False)
        self.g = Tower(d_c, cli.bias)
        self.log_scale = nn.Parameter(torch.zeros(()))

    def embed_q(self, x):
        return None if self.f is None else self.f(x)[0]

    def embed_c(self, x):
        return self.g(x)

    def score(self, eq, ec, bc=None):
        if self.f is None:
            return bc
        s = torch.einsum("bd,bld->bl", eq, ec) * self.log_scale.exp()
        return s if bc is None else s + bc


class SymBias(Encoder):
    """Round-0 distance plus a candidate bias from a small head on the candidate embedding."""

    def __init__(self, d_in):
        super().__init__(d_in)
        self.b = nn.Sequential(nn.Linear(cli.dim, cli.hidden), nn.GELU(), nn.Linear(cli.hidden, 1))

    def embed_c(self, x):
        e = self.net(x)
        return e, self.b(e).squeeze(-1)

    def score(self, eq, ec, bc=None):
        return super().score(eq, ec) + bc


class ResidOnPrior(nn.Module):
    """Frozen round-1 prior b(c) plus a new query term: b(c) + alpha * <f(q), g'(c)>, alpha starts at 0."""

    def __init__(self, d_q, d_c, prior_state):
        super().__init__()
        self.prior = Tower(d_c, True)
        self.prior.load_state_dict({k[2:]: v for k, v in prior_state.items() if k.startswith("g.")})
        for p in self.prior.parameters():
            p.requires_grad_(False)
        self.f = Tower(d_q, False)
        self.g = Tower(d_c, False)
        self.alpha = nn.Parameter(torch.zeros(()))

    def train(self, mode=True):
        super().train(mode)
        self.prior.eval()  # the prior stays deterministic (no dropout)
        return self

    def embed_q(self, x):
        return self.f(x)[0]

    def embed_c(self, x):
        with torch.no_grad():
            b = self.prior(x)[1]
        return self.g(x)[0], b

    def score(self, eq, ec, bc=None):
        return bc + self.alpha * torch.einsum("bd,bld->bl", eq, ec)


if cli.init_prior:
    pdir = Path(cli.init_prior).expanduser()
    pa = json.loads((pdir / "run.json").read_text())["args"]
    assert pa["labels"] == cli.labels and pa["bias_only"] and pa["ctx"] and pa["cand_future"] \
        and pa["seed"] == cli.seed and pa["hidden"] == cli.hidden and pa["dim"] == cli.dim, \
        f"--init-prior {pdir} was trained with different settings"
    model = ResidOnPrior(XQ.shape[1], XC.shape[1], torch.load(pdir / "model.pt", map_location="cpu")).to(dev)
    print(f"frozen prior loaded from {pdir}", flush=True)
elif cli.model == "sym":
    model = (SymBias if cli.bias else Encoder)(XQ.shape[1]).to(dev)
else:
    model = TwoTower(XQ.shape[1], XC.shape[1]).to(dev)
ARCH = {"model": "sym", "ctx": False, "bias": False, "bias_only": False, "cand_future": False, "hidden": 256, "dim": 64}
if cli.init_from:
    ia = json.loads((Path(cli.init_from).expanduser() / "run.json").read_text())["args"]
    for k_, d_ in ARCH.items():
        assert ia.get(k_, d_) == getattr(cli, k_), f"--init-from: {k_} differs ({ia.get(k_, d_)} vs {getattr(cli, k_)})"
    model.load_state_dict(torch.load(Path(cli.init_from).expanduser() / "model.pt", map_location=dev), strict=True)
    print(f"initialised from {cli.init_from}", flush=True)
if cli.score_from:
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=dev), strict=True)
    print(f"loaded {run_dir / 'model.pt'} for rescoring", flush=True)
opt =torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cli.lr, weight_decay=cli.weight_decay)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cli.epochs * cli.steps)
print(f"model parameters: {sum(p.numel() for p in model.parameters()):,} "
      f"(trainable {sum(p.numel() for p in model.parameters() if p.requires_grad):,}) | loss {cli.loss} "
      f"sel {cli.sel_metric} es_floor {cli.es_floor:.6f}", flush=True)


# ---- fixed evaluation pools from labels.parquet (500 candidates per query); test only with --write-test
def load_pools():
    keep_splits = ["val", "test"] if cli.write_test else ["val"]
    lab = pd.read_parquet(lab_dir / "labels.parquet", columns=["query_id", "candidate_id", "query_split", "grade"])
    lab = lab[lab.query_split.isin(keep_splits)].sort_values("query_id", kind="stable").reset_index(drop=True)
    k = lab.groupby("query_id").size()
    assert (k == k.iloc[0]).all()
    k = int(k.iloc[0])
    nq = len(lab) // k
    q = row_of[lab.query_id.to_numpy()[::k]].to_numpy()
    c = row_of[lab.candidate_id].to_numpy().reshape(nq, k)
    G = {LSETS[0]: lab.grade.to_numpy().reshape(nq, k)}
    for l in LSETS[1:]:
        # the other label set has the same pairs; line its grades up with this order
        o = pd.read_parquet(lab_dirs[l] / "labels.parquet", columns=["query_id", "candidate_id", "query_split", "grade"])
        o = o[o.query_split.isin(keep_splits)]
        m = lab[["query_id", "candidate_id"]].merge(o, on=["query_id", "candidate_id"], how="left", validate="1:1")
        assert m.grade.notna().all() and len(o) == len(lab), f"{l} labels do not hold the same pairs"
        G[l] = m.grade.to_numpy().astype(int).reshape(nq, k)
    return lab, q, c, G, lab.query_split.to_numpy()[::k]


lab, P_q, P_c, P_G, P_split = load_pools()
P_g = P_G[LSETS[0]]
assert (fut_end[P_c] <= obs_end[P_q][:, None]).all(), "an evaluation candidate's future is not known at query time"
P_q4 = rv[P_q] >= q_edges[2]
val = P_split == "val"
if aux_thr is not None:
    P_G[AUX] = grade_aux_np(P_q, P_c)


def load_extra_pool(path):
    """The round-3 val ES pool: val queries only, 500 candidates each, availability and session rule asserted."""
    ex = pd.read_parquet(path, columns=["query_id", "candidate_id", "query_split"])
    ok_split = cli.extra_split or ("test" if cli.final_dir else "val")
    assert (ex.query_split == ok_split).all(), f"the extra pool must hold {ok_split} queries only"
    assert (split[row_of[ex.query_id.unique()].to_numpy()] == ok_split).all()
    ex = ex.sort_values("query_id", kind="stable").reset_index(drop=True)
    n = ex.groupby("query_id").size()
    assert (n == n.iloc[0]).all()
    n = int(n.iloc[0])
    eq_ = row_of[ex.query_id.to_numpy()[::n]].to_numpy()
    ec_ = row_of[ex.candidate_id].to_numpy().reshape(-1, n)
    assert (fut_end[ec_] <= obs_end[eq_][:, None]).all(), "an extra-pool candidate's future is not known at query time"
    assert (session_key[ec_] != session_key[eq_][:, None]).all(), "an extra-pool candidate from the query's session"
    return ex[["query_id", "candidate_id"]], eq_, ec_


def make_dev_pools():
    """2,000 train queries from the dev period, each with 500 train candidates known at its decision time."""
    r = np.random.default_rng(650)
    all_c = np.flatnonzero(train)
    all_c = all_c[np.argsort(fut_end[all_c], kind="stable")]
    cand_q = np.flatnonzero(train & (sess >= cli.dev_start))
    qs = r.choice(cand_q, size=cli.dev_queries, replace=False)
    na = np.searchsorted(fut_end[all_c], obs_end[qs], side="right")
    Dq, Dc = [], []
    for q, n in zip(qs, na):
        idx = np.unique(r.integers(0, n, 700))
        c = all_c[r.permutation(idx)]
        c = c[session_key[c] != session_key[q]][:500]
        assert len(c) == 500
        Dq.append(q)
        Dc.append(c)
    Dq, Dc = np.array(Dq), np.stack(Dc)
    G = {}
    for l in LSETS:
        d = np.sqrt(((Ys[l][Dq][:, None, :] - Ys[l][Dc]) ** 2).mean(-1))
        t = thrs[l]
        G[l] = (d <= t[2]).astype(int) + (d <= t[1]) + (d <= t[0])
    ok = np.any([G[l].sum(1) > 0 for l in LSETS], axis=0)
    return Dq[ok], Dc[ok], {l: G[l][ok] for l in LSETS}


if cli.early_stop == "dev" and not cli.score_from:
    D_q, D_c, D_G = make_dev_pools()
    D_g = D_G[LSETS[0]]
    assert (fut_end[D_c] <= obs_end[D_q][:, None]).all(), "a dev candidate's future is not known at query time"
    assert not np.isin(D_q, q_rows).any(), "dev queries overlap the training queries"
    D_q4 = rv[D_q] >= q_edges[2]
    if aux_thr is not None:
        D_G[AUX] = grade_aux_np(D_q, D_c)
    print(f"dev pools: {len(D_q)} queries ({int(D_q4.sum())} in Q4), sessions {sess[D_q].min()}..{sess[D_q].max()}",
          flush=True)


@torch.no_grad()
def pool_scores(Pq, Pc):
    model.eval()
    uq, uc = np.unique(Pq), np.unique(Pc.ravel())
    EQ = [model.embed_q(XQt[torch.from_numpy(uq[s:s + 65536]).to(dev)]) for s in range(0, len(uq), 65536)]
    EQ = None if EQ[0] is None else torch.cat(EQ)
    EC = [model.embed_c(XCt[torch.from_numpy(uc[s:s + 65536]).to(dev)]) for s in range(0, len(uc), 65536)]
    BC = None if EC[0][1] is None else torch.cat([b for _, b in EC])
    EC = torch.cat([e for e, _ in EC])
    posq = lambda r: torch.from_numpy(np.searchsorted(uq, r)).to(dev)
    posc = lambda r: torch.from_numpy(np.searchsorted(uc, r)).to(dev)
    out = []
    for s in range(0, len(Pq), 256):
        pc = posc(Pc[s:s + 256])
        eq = None if EQ is None else EQ[posq(Pq[s:s + 256])]
        out.append(model.score(eq, EC[pc], None if BC is None else BC[pc]))
    model.train()
    return torch.cat(out).float().cpu().numpy()


def ndcg_at(S, G, k=10):
    order = np.argsort(-S, axis=1, kind="stable")
    gain = 2.0 ** np.take_along_axis(G, order, axis=1)[:, :k] - 1
    ideal = 2.0 ** -np.sort(-G, axis=1)[:, :k] - 1
    disc = 1 / np.log2(np.arange(2, k + 2))
    idcg = (ideal * disc).sum(1)
    return np.where(idcg > 0, (gain * disc).sum(1) / np.where(idcg > 0, idcg, 1), np.nan)


def es_top10(S, Pq, Pc, k=10):
    """Per-query energy score of the top-k raw futures (equal weights), divided by max(rv_q, es_floor)."""
    order = np.argsort(-S, axis=1, kind="stable")[:, :k]
    top = np.take_along_axis(Pc, order, 1)
    x = Y_es[top]
    if cli.rescale_members:
        x = x * (sig_std[Pq][:, None] / sig_std[top])[..., None]
    yq = Y_es[Pq]
    a = np.linalg.norm(x - yq[:, None, :], axis=-1).mean(1)
    b = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=-1).sum((1, 2)) / (2 * k * k)
    return (a - b) / np.maximum(rv[Pq], cli.es_floor)


def hit_top(S, Pq, Pc, k=50):
    """Per-query hit (1 / 0, 0.5 for a zero prediction, NaN when y_q,h12 = 0) of sign(mean h12 of the top-k)."""
    order = np.argsort(-S, axis=1, kind="stable")[:, :k]
    pred = np.sign(Y_raw[np.take_along_axis(Pc, order, 1), -1].mean(1))
    act = np.sign(Y_raw[Pq, -1])
    h = np.where(pred == 0, 0.5, (pred == act).astype(float))
    return np.where(act == 0, np.nan, h)


def eslaw_top(S, Pq, Pc, k=200):
    """Per-query plain energy score of the equal-weight law of the top-k futures, rescaled by sigma_q / sigma_c."""
    order = np.argsort(-S, axis=1, kind="stable")[:, :k]
    top = np.take_along_axis(Pc, order, 1)
    yq = Y_raw[Pq]
    out = np.empty(len(Pq))
    for s0 in range(0, len(Pq), 100):
        x = Y_raw[top[s0:s0 + 100]] * (sig_std[Pq[s0:s0 + 100]][:, None] / sig_std[top[s0:s0 + 100]])[..., None]
        a = np.linalg.norm(x - yq[s0:s0 + 100, None, :], axis=-1).mean(1)
        b = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=-1).mean((1, 2)) / 2
        out[s0:s0 + 100] = a - b
    return out


@torch.no_grad()
def eswlaw_pool(S, Pq, Pc):
    """Per-query value of the ES loss over a whole pool: softmax(S)-weighted energy score of the pool futures
    (members rescaled with --es-rescale-loss), over max(rv_q, es_floor)."""
    out = []
    for s0 in range(0, len(Pq), 50):
        q = torch.from_numpy(Pq[s0:s0 + 50]).to(dev)
        c = torch.from_numpy(Pc[s0:s0 + 50]).to(dev)
        w = torch.softmax(torch.from_numpy(S[s0:s0 + 50]).to(dev).double(), dim=1)
        yc, yq = Yraw_t[c].double(), Yraw_t[q].double()
        if cli.es_rescale_loss:
            yc = yc * (sig_t[q].double().unsqueeze(1) / sig_t[c].double()).unsqueeze(-1)
        a = (w * torch.linalg.norm(yc - yq.unsqueeze(1), dim=-1)).sum(1)
        b = 0.5 * torch.einsum("bi,bij,bj->b", w, torch.cdist(yc, yc), w)
        out.append(((a - b) / torch.clamp(rv_t[q].double(), min=cli.es_floor)).cpu().numpy())
    return np.concatenate(out)


DISC10 = None


def lambda_loss(s, g, valid):
    """LambdaRank on nDCG@10. s, g, valid: (B, L). Pairs with g_i > g_j, weighted by |delta DCG@10| / IDCG@10."""
    global DISC10
    gain = (2.0 ** g - 1) * valid
    with torch.no_grad():
        sd = s.detach().masked_fill(~valid, -1e9)
        rank = torch.argsort(torch.argsort(-sd, dim=1), dim=1)
        disc = torch.where(rank < 10, 1.0 / torch.log2(rank.float() + 2), torch.zeros_like(sd))
        if DISC10 is None:
            DISC10 = 1.0 / torch.log2(torch.arange(10, device=s.device).float() + 2)
        idcg = (torch.sort(gain, dim=1, descending=True).values[:, :10] * DISC10).sum(1)
        pair = (g.unsqueeze(2) > g.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
        delta = ((gain.unsqueeze(2) - gain.unsqueeze(1)).abs() * (disc.unsqueeze(2) - disc.unsqueeze(1)).abs()
                 / idcg.clamp_min(1e-12)[:, None, None]) * pair
        n_pairs = (delta > 0).sum((1, 2))
        ok = (n_pairs > 0) & (idcg > 0)
    diff = s.unsqueeze(2) - s.unsqueeze(1)
    per_list = (delta * nn.functional.softplus(-diff)).sum((1, 2)) / n_pairs.clamp_min(1)
    return per_list[ok].mean(), int((~ok).sum())


def es_loss(s, q, c, valid):
    """Weighted energy score of the list (weights softmax(s)) on raw paths, over max(rv_q, es_floor)."""
    s = s.masked_fill(~valid, -1e9)
    if cli.es_topk:
        with torch.no_grad():
            top = torch.topk(s, cli.es_topk + 1, dim=1).values
            t = 0.5 * (top[:, -2] + top[:, -1])
        w = torch.sigmoid(s - t.unsqueeze(1)) * valid
        w = w / w.sum(1, keepdim=True)
    else:
        w = torch.softmax(s, dim=1)
    with torch.no_grad():
        yc, yq = Yraw_t[c], Yraw_t[q]
        if cli.es_rescale_loss:
            yc = yc * (sig_t[q].unsqueeze(1) / sig_t[c]).unsqueeze(-1)
        d_q = torch.linalg.norm(yc - yq.unsqueeze(1), dim=-1)          # (B, L)
        d_cc = torch.cdist(yc, yc)                                      # (B, L, L)
        scale = torch.clamp(rv_t[q], min=cli.es_floor)
    a = (w * d_q).sum(1)
    b = 0.5 * torch.einsum("bi,bij,bj->b", w, d_cc, w)
    return ((a - b) / scale).mean()


@torch.no_grad()
def topk_reward(q, c, idx):
    """ES of each equal-weight top-K on the raw paths over max(rv_q, es_floor).
    q (B,), c (B, L) candidate rows, idx (B, M, K) positions in the list -> (B, M)."""
    B, M, K_ = idx.shape
    rows = torch.gather(c.unsqueeze(1).expand(-1, M, -1), 2, idx)
    x = Yraw_t[rows]                                                   # (B, M, K, 12)
    yq = Yraw_t[q]
    a = torch.linalg.norm(x - yq[:, None, None, :], dim=-1).mean(-1)
    b = torch.linalg.norm(x.unsqueeze(3) - x.unsqueeze(2), dim=-1).sum((-1, -2)) / (2 * K_ * K_)
    return (a - b) / torch.clamp(rv_t[q], min=cli.es_floor)[:, None]


def ples_loss(s, q, c, valid):
    """REINFORCE on the Plackett-Luce log-probability of M sampled ordered top-K lists, with a leave-one-out
    baseline. Lower reward (ES) is better, so minimising adv * logp pushes probability towards low-ES lists."""
    M, K_ = cli.pl_samples, cli.pl_k
    s = s.masked_fill(~valid, -1e9)
    with torch.no_grad():
        u = torch.rand(s.shape[0], M, s.shape[1], device=s.device).clamp(1e-12, 1 - 1e-7)
        z = s.detach().unsqueeze(1) - torch.log(-torch.log(u))         # Gumbel top-K = a PL sample
        idx = torch.topk(z, K_, dim=-1).indices                         # (B, M, K), in order
        r = topk_reward(q, c, idx)                                      # (B, M)
        adv = r - (r.sum(1, keepdim=True) - r) / (M - 1)
    # PL log-probability, in float64 so the "remaining mass" subtraction does not lose precision
    s64 = s.double()
    mx = s64.detach().max(1).values
    e = torch.exp(s64 - mx[:, None]) * valid
    sel = torch.gather(s64.unsqueeze(1).expand(-1, M, -1), 2, idx)     # (B, M, K)
    ex = torch.exp(sel - mx[:, None, None])
    rest = e.sum(1)[:, None, None] - (torch.cumsum(ex, -1) - ex)
    logp = (sel - mx[:, None, None] - torch.log(torch.clamp(rest, min=1e-12))).sum(-1)
    return (adv.double() * logp).mean().float(), float(r.mean())


def check_ples():
    """The ples reward of the deterministic top-K (no noise) must match es_top10 on the same lists."""
    q, c = sample_batch()
    valid = key_t[c] != key_t[q].unsqueeze(1)
    with torch.no_grad():
        model.eval()
        s = model.score(model.embed_q(XQt[q]), *model.embed_c(XCt[c])).masked_fill(~valid, -1e9)
        model.train()
        r = topk_reward(q, c, torch.topk(s, cli.pl_k, dim=-1).indices.unsqueeze(1))[:, 0].cpu().numpy()
    ref = es_top10(s.float().cpu().numpy(), q.cpu().numpy(), c.cpu().numpy(), k=cli.pl_k)
    err = float(np.max(np.abs(r - ref) / np.maximum(np.abs(ref), 1e-9)))
    print(f"ples check: deterministic top-{cli.pl_k} reward {r.mean():.6f} vs es_top10 {ref.mean():.6f}, "
          f"max rel diff {err:.2e}", flush=True)
    assert err < 1e-3, "ples reward does not match es_top10"


def write_extra_scores():
    ex, eq_, ec_ = load_extra_pool(Path(cli.extra_pool).expanduser())
    SE = pool_scores(eq_, ec_)
    ex = ex.copy()
    ex["score"] = SE.ravel().astype(np.float32)
    name = cli.score_name or ("scores_estest.parquet" if cli.final_dir else "scores_esval.parquet")
    f = Path(cli.final_dir).expanduser() / name if cli.final_dir else run_dir / name
    if cli.score_from:
        # rescoring must never replace scores that earlier results were computed from
        assert not f.exists(), f"{f} exists; pick another --score-name"
    ex.to_parquet(f, index=False)
    print(f"wrote {f}: {len(eq_)} queries x {ec_.shape[1]}", flush=True)


if cli.score_from:
    # the rebuilt model must reproduce the stored val scores before it scores anything new
    old = pd.read_parquet(run_dir / "scores.parquet")
    S_all = pool_scores(P_q, P_c)
    # the check only uses the val pools (test grades are never looked at here)
    new = lab[["query_id", "candidate_id"]].copy()
    new["s_new"] = S_all.ravel()
    new = new[np.repeat(val, P_c.shape[1])].reset_index(drop=True)
    new = new.merge(old, on=["query_id", "candidate_id"], how="left", validate="1:1")
    assert new.score.notna().all(), "stored scores.parquet lacks some val pairs"
    gap = float(np.max(np.abs(new.s_new - new.score)) / (np.max(np.abs(new.score)) + 1e-12))
    nd_new = ndcg_at(new.s_new.to_numpy().reshape(-1, P_c.shape[1]), P_g[val])
    nd_old = ndcg_at(new.score.to_numpy().reshape(-1, P_c.shape[1]), P_g[val])
    print(f"rescoring check: max |new - stored| / max|stored| = {gap:.2e}; val nDCG@10 new {np.nanmean(nd_new):.4f} "
          f"stored {np.nanmean(nd_old):.4f}", flush=True)
    assert gap < 1e-3, "the rebuilt model does not reproduce the stored val scores"
    if cli.final_dir:
        fd = Path(cli.final_dir).expanduser()
        fd.mkdir(parents=True, exist_ok=True)
        out = lab[["query_id", "candidate_id"]].copy()
        out["score"] = S_all.ravel().astype(np.float32)
        out.to_parquet(fd / "scores.parquet", index=False)
        meta = json.loads((run_dir / "run.json").read_text())
        meta["final_rescore"] = {"from": str(run_dir), "val_gap": gap, "splits": sorted(set(P_split.tolist()))}
        (fd / "run.json").write_text(json.dumps(meta, indent=2))
        print(f"wrote {fd / 'scores.parquet'}: {len(P_q)} queries ({int(val.sum())} val)", flush=True)
    if cli.extra_pool:
        write_extra_scores()
    raise SystemExit(0)
if cli.check_ples:
    check_ples()


# ---- train; keep the epoch with the best selection metric on the selection split (val or dev)
SEL_KEYS = {"es": "dev_es", "ndcg": "dev_ndcg10", "hit": "dev_hit", "eslaw": "dev_eslaw", "eswlaw": "dev_eswlaw"}
sel_key = SEL_KEYS[cli.sel_metric] if cli.early_stop == "dev" else "val_ndcg10"
sel_sign = -1.0 if cli.sel_metric in ("es", "eslaw", "eswlaw") else 1.0  # ES: lower is better
if cli.init_prior:
    nd0 = ndcg_at(pool_scores(P_q, P_c), P_g)
    print(f"before training (alpha = 0, the frozen prior alone): val nDCG@10 {np.nanmean(nd0[val]):.4f}", flush=True)
hist, best, best_state, bad = [], -np.inf, None, 0
def softmax_ce(s, gain, has):
    target = gain[has] / gain[has].sum(1, keepdim=True)
    return -(target * torch.log_softmax(s[has], dim=1)).sum(1).mean()


for epoch in range(1, cli.epochs + 1):
    losses, skipped, parts, rewards = [], 0, {}, []
    for _ in range(cli.steps):
        q, c = sample_batch()
        g = grade(q, c)
        valid = key_t[c] != key_t[q].unsqueeze(1)
        gain = (2.0 ** g - 1) * valid
        has = gain.sum(1) > 0
        skipped += int((~has).sum())
        eq = model.embed_q(XQt[q])
        ec, bc = model.embed_c(XCt[c])
        if cli.loss == "es":
            skipped = 0  # every list counts under the ES loss, relevant or not
            loss = es_loss(model.score(eq, ec, bc), q, c, valid)
        elif cli.loss == "lambda":
            loss, n_skip = lambda_loss(model.score(eq, ec, bc), g, valid)
            skipped += n_skip - int((~has).sum())  # lists without any pair; avoid counting them twice
        elif cli.loss == "ples":
            skipped = 0  # every list counts, relevant or not
            loss, rw = ples_loss(model.score(eq, ec, bc), q, c, valid)
            rewards.append(rw)
        elif cli.labels == "both":
            s = model.score(eq, ec, bc)
            sm = s.masked_fill(~valid, -1e9)
            terms = {"ce_original": softmax_ce(sm, gain, has)}
            g_s = grade(q, c, "scalefree")
            gain_s = (2.0 ** g_s - 1) * valid
            has_s = gain_s.sum(1) > 0
            skipped += int((~has_s).sum())
            terms["ce_scalefree"] = softmax_ce(sm, gain_s, has_s)
            if cli.loss == "both_ples":
                terms["ples"], rw = ples_loss(s, q, c, valid)
                rewards.append(rw)
            loss = sum(terms.values())
            for k_, v_ in terms.items():
                parts.setdefault(k_, []).append(v_.item())
        elif cli.aux_labels:
            s = model.score(eq, ec, bc).masked_fill(~valid, -1e9)
            gain_a = (2.0 ** grade_aux(q, c) - 1) * valid
            has_a = gain_a.sum(1) > 0
            terms = {f"ce_{AUX}": softmax_ce(s, gain_a, has_a)}
            if cli.aux_only:
                skipped += int((~has_a).sum()) - int((~has).sum())
                loss = terms[f"ce_{AUX}"]
            else:
                skipped += int((~has_a).sum())
                terms[f"ce_{LSETS[0]}"] = softmax_ce(s, gain, has)
                loss = terms[f"ce_{LSETS[0]}"] + cli.aux_weight * terms[f"ce_{AUX}"]
            for k_, v_ in terms.items():
                parts.setdefault(k_, []).append(v_.item())
        else:
            s = model.score(eq, ec, bc).masked_fill(~valid, -1e9)
            loss = softmax_ce(s, gain, has)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    SP = pool_scores(P_q, P_c)
    ev = es_top10(SP, P_q, P_c)  # logged only, never used for the choice
    h = {"epoch": epoch, "loss": float(np.mean(losses))}
    h.update({f"loss_{k_}": float(np.mean(v_)) for k_, v_ in parts.items()})
    if rewards:
        h["mean_reward"] = float(np.mean(rewards))  # mean rv-scaled ES of the sampled top-K (lower is better)
    for l in LSETS:
        nd = ndcg_at(SP, P_G[l])
        sfx = "" if len(LSETS) == 1 else f"_{l}"
        h.update({f"val_ndcg10{sfx}": float(np.nanmean(nd[val])), f"val_ndcg10_q4{sfx}": float(np.nanmean(nd[val & P_q4]))})
    if len(LSETS) > 1:
        h["val_ndcg10"] = float(np.mean([h[f"val_ndcg10_{l}"] for l in LSETS]))
        h["val_ndcg10_q4"] = float(np.mean([h[f"val_ndcg10_q4_{l}"] for l in LSETS]))
    h.update({"val_es": float(ev[val].mean()), "val_es_q4": float(ev[val & P_q4].mean())})
    if aux_thr is not None:
        nd = ndcg_at(SP, P_G[AUX])
        h.update({f"val_ndcg10_{AUX}": float(np.nanmean(nd[val])), f"val_ndcg10_q4_{AUX}": float(np.nanmean(nd[val & P_q4]))})
    if cli.early_stop == "dev":
        SD = pool_scores(D_q, D_c)
        edd = es_top10(SD, D_q, D_c)
        for l in LSETS:
            ndd = ndcg_at(SD, D_G[l])
            sfx = "" if len(LSETS) == 1 else f"_{l}"
            h.update({f"dev_ndcg10{sfx}": float(np.nanmean(ndd)), f"dev_ndcg10_q4{sfx}": float(np.nanmean(ndd[D_q4]))})
        if len(LSETS) > 1:
            # selection on the mean of the two label sets
            h["dev_ndcg10"] = float(np.mean([h[f"dev_ndcg10_{l}"] for l in LSETS]))
            h["dev_ndcg10_q4"] = float(np.mean([h[f"dev_ndcg10_q4_{l}"] for l in LSETS]))
        h.update({"dev_es": float(edd.mean()), "dev_es_q4": float(edd[D_q4].mean())})
        if cli.sel_metric == "hit":
            h.update({"dev_hit": float(np.nanmean(hit_top(SD, D_q, D_c))),
                      "val_hit": float(np.nanmean(hit_top(SP, P_q, P_c)[val]))})  # val logged only
        if cli.sel_metric == "eslaw":
            h.update({"dev_eslaw": float(eslaw_top(SD, D_q, D_c).mean()),
                      "val_eslaw": float(eslaw_top(SP, P_q, P_c)[val].mean())})
        if cli.sel_metric == "eswlaw":
            h.update({"dev_eswlaw": float(eswlaw_pool(SD, D_q, D_c).mean()),
                      "val_eswlaw": float(eswlaw_pool(SP[val], P_q[val], P_c[val]).mean())})  # val logged only
        if aux_thr is not None:
            ndd = ndcg_at(SD, D_G[AUX])
            h.update({f"dev_ndcg10_{AUX}": float(np.nanmean(ndd)), f"dev_ndcg10_q4_{AUX}": float(np.nanmean(ndd[D_q4]))})
    if cli.init_prior:
        h["alpha"] = float(model.alpha.item())
    h.update({"lists_skipped": skipped, "minutes": (time.time() - t0) / 60})
    hist.append(h)
    dev_txt = (f" dev {h['dev_ndcg10']:.4f} (Q4 {h['dev_ndcg10_q4']:.4f}) dev ES {h['dev_es']:.4f}"
               if cli.early_stop == "dev" else "")
    dev_txt += f" alpha {h['alpha']:.4f}" if cli.init_prior else ""
    dev_txt += "".join(f" {k_} {h[k_]:.5f}" for k_ in ("dev_hit", "val_hit", "dev_eslaw", "val_eslaw", "dev_eswlaw",
                                                         "val_eswlaw") if k_ in h)
    dev_txt += f" reward {h['mean_reward']:.4f}" if rewards else ""
    dev_txt += "".join(f" {k_} {h[k_]:.4f}" for k_ in h if k_.startswith("loss_"))
    print(f"epoch {epoch:3d} loss {h['loss']:.4f}{dev_txt} val nDCG@10 {h['val_ndcg10']:.4f} "
          f"(Q4 {h['val_ndcg10_q4']:.4f}) val ES {h['val_es']:.4f} skipped {skipped} | {h['minutes']:.1f} min", flush=True)
    if sel_sign * h[sel_key] > best:
        best, best_state, bad = sel_sign * h[sel_key], copy.deepcopy(model.state_dict()), 0
    else:
        bad += 1
        if bad >= cli.patience:
            break

model.load_state_dict(best_state)
S = pool_scores(P_q, P_c)
nd = ndcg_at(S, P_g)
out = lab[["query_id", "candidate_id"]].copy()
out["score"] = S.ravel().astype(np.float32)
out.to_parquet(run_dir / "scores.parquet", index=False)
pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
torch.save(best_state, run_dir / "model.pt")
if cli.extra_pool:
    write_extra_scores()
best_epoch = int(np.argmax([sel_sign * h[sel_key] for h in hist]) + 1)
summary = {"name": cli.name, "labels": cli.labels, "seed": cli.seed, "args": vars(cli),
           "n_train_queries": int(len(q_rows)), "n_train_candidates": int(len(c_rows)),
           "train_rv_quartile_edges": q_edges.tolist(), "early_stop": cli.early_stop, "best_epoch": best_epoch,
           "val_ndcg10": float(np.nanmean(nd[val])), "val_ndcg10_q4": float(np.nanmean(nd[val & P_q4])),
           "loss": cli.loss, "sel_metric": cli.sel_metric, "es_floor": cli.es_floor, "es_topk": cli.es_topk,
           "val_es": hist[best_epoch - 1]["val_es"], "val_es_q4": hist[best_epoch - 1]["val_es_q4"],
           "minutes": (time.time() - t0) / 60}
if cli.init_prior:
    summary["alpha"] = hist[best_epoch - 1]["alpha"]
if aux_thr is not None:
    summary.update({"aux_labels": cli.aux_labels, "aux_only": cli.aux_only, "aux_weight": cli.aux_weight,
                    "aux_thresholds": {"grade3_max_distance": aux_thr[0], "grade2_max_distance": aux_thr[1],
                                       "grade1_max_distance": aux_thr[2]},
                    f"val_ndcg10_{AUX}": hist[best_epoch - 1][f"val_ndcg10_{AUX}"]})
if len(LSETS) > 1:
    for l in LSETS:
        summary[f"val_ndcg10_{l}"] = float(np.nanmean(ndcg_at(S, P_G[l])[val]))
        if cli.early_stop == "dev":
            summary[f"dev_ndcg10_{l}"] = hist[best_epoch - 1][f"dev_ndcg10_{l}"]
if "mean_reward" in hist[best_epoch - 1]:
    summary["mean_reward"] = hist[best_epoch - 1]["mean_reward"]
if cli.early_stop == "dev":
    summary.update({"dev_ndcg10": hist[best_epoch - 1]["dev_ndcg10"], "dev_ndcg10_q4": hist[best_epoch - 1]["dev_ndcg10_q4"],
                    "dev_es": hist[best_epoch - 1]["dev_es"], "dev_es_q4": hist[best_epoch - 1]["dev_es_q4"],
                    "n_dev_queries": int(len(D_q))})
    for k_ in ("dev_hit", "val_hit", "dev_eslaw", "val_eslaw", "dev_eswlaw", "val_eswlaw"):
        if k_ in hist[best_epoch - 1]:
            summary[k_] = hist[best_epoch - 1][k_]
(run_dir / "run.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=2))
