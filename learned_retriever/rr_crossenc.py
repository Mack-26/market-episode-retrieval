"""Two-stage retrieval, stage 2b: a transformer cross-encoder reranker over the stage-1 hybrid union.

Each (query, candidate) pair is one token sequence: [CLS] + the query's 12 five-minute bars + a query context token
+ the candidate's 12 bars + a candidate context token. Bars are the 5 train-scaled observed features
(features_scaled.npy); the context token holds decision-time context columns (context_features.parquet, train-only
z-scores). Segment and position embeddings, full self-attention, so query and candidate bars attend to each other.
Score = MLP(CLS). No first-stage scores, handcrafted similarities or candidate futures are inputs.

Training: listwise softmax cross-entropy against target weights 2^grade - 1 (as train.py), on the stage-1 union lists
of the cross-encoder pool (20,000 train queries <= 2024-09-30), each step 32 queries x up to 64 sampled list members.
Epoch selection: DCG@10 of the reranked union lists of the fit pool (8,000 queries, Oct-Dec 2024), never val.
Val-A / val-B DCG are only logged. Writes <out>/rr_xenc_<labels>_s<seed>/{scores.parquet (val), run.json, model.pt,
history.csv}; --final-dir scores the test pools from model.pt (gated).

python rr_crossenc.py <si650_root> <feat_dir> <out_dir> --labels original --seed 0
python rr_crossenc.py <si650_root> <feat_dir> <out_dir> --score-from RUN_DIR --final-dir DIR   (gated)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("feat_dir")
ap.add_argument("out_dir")
ap.add_argument("--labels", choices=["original", "scalefree"], default="original")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--d", type=int, default=128)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--qbatch", type=int, default=32)
ap.add_argument("--lsize", type=int, default=64)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--score-from")
ap.add_argument("--final-dir")
cli = ap.parse_args()
torch.manual_seed(cli.seed)
np.random.seed(cli.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feat_dir, out_dir = Path(cli.feat_dir).expanduser(), Path(cli.out_dir).expanduser()
proc = Path(cli.si650_root).expanduser() / "data/processed"
ep_dir = proc / "episodes/q12_h12"
GCOL = {"original": "grade", "scalefree": "grade_sf"}[cli.labels]

ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "split", "row"]).sort_values("row")
row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
train_rows = ep.split.to_numpy() == "train"
X = torch.from_numpy(np.ascontiguousarray(np.load(ep_dir / "features_scaled.npy"), dtype=np.float32))
ctx = pd.read_parquet(ep_dir / "context_features.parquet").sort_values("row").reset_index(drop=True)
CTX_LOG = ["rv_since_open", "rv_prev_day", "rv_prev_5d", "win_rv", "spy_rv"]
CTX_LIN = ["tod_min", "min_to_close", "ret_since_open", "gap", "win_ret", "spy_ret", "rel_ret", "sector_ret", "trend",
           "mom_last3", "ac1", "pos_in_range", "vol_abn"]
C = np.column_stack([np.log(ctx[c].to_numpy() + 1e-7) for c in CTX_LOG] + [ctx[c].to_numpy() for c in CTX_LIN])
mu, sd = np.nanmean(C[train_rows], 0), np.nanstd(C[train_rows], 0)
C = np.nan_to_num((C - mu) / np.where(sd > 0, sd, 1), nan=0.0).clip(-8, 8).astype(np.float32)
C = torch.from_numpy(C)
X, C = X.to(dev), C.to(dev)
NB, NF, NC = X.shape[1], X.shape[2], C.shape[1]


class CrossEncoder(nn.Module):
    def __init__(self, d, layers, heads, dropout):
        super().__init__()
        self.bar = nn.Linear(NF, d)
        self.ctx = nn.Linear(NC, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, 2 * (NB + 1) + 1, d) * 0.02)
        self.seg = nn.Embedding(3, d)
        seg = torch.tensor([0] + [1] * (NB + 1) + [2] * (NB + 1))
        self.register_buffer("seg_ids", seg[None])
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, q, c):
        b = q.shape[0]
        tq = torch.cat([self.bar(X[q]), self.ctx(C[q])[:, None]], 1)
        tc = torch.cat([self.bar(X[c]), self.ctx(C[c])[:, None]], 1)
        h = torch.cat([self.cls.expand(b, -1, -1), tq, tc], 1) + self.pos + self.seg(self.seg_ids)
        return self.head(self.enc(h)[:, 0]).squeeze(-1)


def lists(name):
    f = pd.read_parquet(feat_dir / f"rr_features_{name}.parquet",
                        columns=["query_id", "candidate_id", "query_split", "grade", "grade_sf"])
    f["q"] = row_of[f.query_id].to_numpy()
    f["c"] = row_of[f.candidate_id].to_numpy()
    return f


@torch.no_grad()
def score_pairs(model, q, c, bs=8192):
    model.eval()
    out = []
    for s in range(0, len(q), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(model(torch.as_tensor(q[s:s + bs], device=dev), torch.as_tensor(c[s:s + bs], device=dev)).float())
    return torch.cat(out).cpu().numpy()


def dcg10(f, s, gcol):
    t = f[["query_id", gcol]].assign(_s=s)
    t = t.sort_values(["query_id", "_s"], ascending=[True, False], kind="stable")
    t["_r"] = t.groupby("query_id", sort=False).cumcount()
    t = t[t._r < 10]
    return float(((2.0 ** t[gcol] - 1) / np.log2(t._r + 2)).groupby(t.query_id).sum().mean())


def write_scores(model, f, split, run_dir, fname):
    """Union pairs get the model score (>= 1); the other pool pairs go below (< 0). The union holds ~200 of the
    500 candidates, so the order below it never reaches a top-10 or a top-50."""
    s = score_pairs(model, f.q.to_numpy(), f.c.to_numpy())
    u = f[["query_id", "candidate_id"]].assign(score=s - s.min() + 1.0)
    lab = pd.read_parquet(proc / "labels/q12_h12/labels.parquet", columns=["query_id", "candidate_id", "query_split"])
    lab = lab[lab.query_split == split][["query_id", "candidate_id"]]
    lab = lab.merge(u, on=["query_id", "candidate_id"], how="left", validate="1:1")
    assert lab.score.notna().sum() == len(u)
    miss = lab.score.isna()
    lab.loc[miss, "score"] = -1.0 - np.arange(int(miss.sum())) / 1e7
    out = run_dir / fname
    assert not out.exists(), f"{out} exists"
    lab.to_parquet(out, index=False)
    return lab


if cli.final_dir:
    assert os.environ.get("I_AM_ALLOWED_TO_SCORE_TEST") == "yes", "the reranker test pass is gated"
    rd = Path(cli.score_from).expanduser()
    a = json.loads((rd / "run.json").read_text())["args"]
    model = CrossEncoder(a["d"], a["layers"], a["heads"], a["dropout"]).to(dev)
    model.load_state_dict(torch.load(rd / "model.pt", map_location=dev))
    fd = Path(cli.final_dir).expanduser() / rd.name
    fd.mkdir(parents=True, exist_ok=True)
    off = lists("official")
    write_scores(model, off[off.query_split == "test"].reset_index(drop=True), "test", fd, "scores.parquet")
    (fd / "run.json").write_text((rd / "run.json").read_text())
    print("scored test ->", fd, flush=True)
    raise SystemExit

tr, dv, off = lists("ce"), lists("fit"), lists("official")
val = off[off.query_split == "val"].reset_index(drop=True)
dates = val.query_id.str.split("_").str[1]
A_dates = set(np.random.default_rng(8).permutation(np.sort(dates.unique()))[: dates.nunique() // 2])
inA = dates.isin(A_dates).to_numpy()
# training lists as index ranges into tr (rows of a query are contiguous)
tr = tr.sort_values("query_id", kind="stable").reset_index(drop=True)
starts = np.r_[0, np.flatnonzero(tr.query_id.to_numpy()[1:] != tr.query_id.to_numpy()[:-1]) + 1, len(tr)]
tq_all = torch.as_tensor(tr.q.to_numpy(), device=dev)
tc_all = torch.as_tensor(tr.c.to_numpy(), device=dev)
tw_all = torch.as_tensor((2.0 ** tr[GCOL].to_numpy() - 1).astype(np.float32), device=dev)
gv = tr[GCOL].to_numpy()
keep = np.array([(gv[starts[i]:starts[i + 1]] > 0).any() for i in range(len(starts) - 1)])
qlist = np.flatnonzero(keep)

model = CrossEncoder(cli.d, cli.layers, cli.heads, cli.dropout).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=cli.lr, weight_decay=1e-4)
n_total = cli.epochs * cli.steps
sched = torch.optim.lr_scheduler.OneCycleLR(opt, cli.lr, total_steps=n_total, pct_start=max(0.05, 3 / n_total))
run_dir = out_dir / f"rr_xenc_{cli.labels}_s{cli.seed}"
run_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(cli.seed)
hist, best, bad = [], -1.0, 0
print(f"device {dev} | train lists {len(qlist):,} pairs {len(tr):,} | dev lists {dv.query_id.nunique():,} | "
      f"params {sum(p.numel() for p in model.parameters()):,}", flush=True)
for epoch in range(cli.epochs):
    model.train()
    t0, tot = time.time(), 0.0
    for _ in range(cli.steps):
        qs = rng.choice(qlist, size=cli.qbatch, replace=False)
        idx = []
        for i in qs:
            n = starts[i + 1] - starts[i]
            idx.append(starts[i] + rng.choice(n, size=min(n, cli.lsize), replace=False))
        L = min(len(x) for x in idx)
        idx = torch.as_tensor(np.stack([x[:L] for x in idx]), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            s = model(tq_all[idx].reshape(-1), tc_all[idx].reshape(-1)).float().reshape(idx.shape)
        w = tw_all[idx]
        ok = w.sum(1) > 0
        tgt = w[ok] / w[ok].sum(1, keepdim=True)
        loss = -(tgt * torch.log_softmax(s[ok], 1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tot += float(loss)
    sd_ = score_pairs(model, dv.q.to_numpy(), dv.c.to_numpy())
    sv = score_pairs(model, val.q.to_numpy(), val.c.to_numpy())
    h = {"epoch": epoch, "loss": tot / cli.steps, "dev_dcg10": dcg10(dv, sd_, GCOL),
         "valA_dcg10": dcg10(val[inA], sv[inA], GCOL), "valB_dcg10": dcg10(val[~inA], sv[~inA], GCOL),
         "minutes": (time.time() - t0) / 60}
    hist.append(h)
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}), flush=True)
    if h["dev_dcg10"] > best:
        best, bad = h["dev_dcg10"], 0
        torch.save(model.state_dict(), run_dir / "model.pt")
    else:
        bad += 1
        if bad >= cli.patience:
            break
pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
model.load_state_dict(torch.load(run_dir / "model.pt", map_location=dev))
write_scores(model, val, "val", run_dir, "scores.parquet")
best_ep = max(hist, key=lambda r: r["dev_dcg10"])
(run_dir / "run.json").write_text(json.dumps({"name": "rr_xenc", "labels": cli.labels, "seed": cli.seed,
                                              "args": vars(cli), "best_epoch": best_ep["epoch"],
                                              "dev_dcg10": best_ep["dev_dcg10"], "valA_dcg10": best_ep["valA_dcg10"]},
                                             indent=1))
print("done ->", run_dir, "best epoch", best_ep["epoch"], flush=True)
