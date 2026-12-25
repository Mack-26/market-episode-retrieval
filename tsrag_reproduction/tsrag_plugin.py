"""TS-RAG plug-in test: same TS-RAG model and checkpoint, different retrieved windows.

Question: is TS-RAG's forecast limited by what its retriever passes in about the SIZE of the coming move?
The model instance-normalises every retrieved 576-step window (512 context + 64 future) by its own mean/std,
so the only size information a retrieved window carries is relative: how big its future move is compared with
its own context. Every variant below matches on that relative size.

Retrieval variants (each picks 10 windows from the same ticker's train period, like TS-RAG's only_self_train):
  tsrag        TS-RAG's own top-10 (chronos embedding similarity), from the cached retrieval CSV
  random       10 uniformly random train windows (control: what does retrieval add at all?)
  volmatch     10 train windows whose last-hour volatility relative to the 512-step context scale is closest
               to the query's, at least one session (78 bars) apart
  hybrid       TS-RAG's top-20 re-ranked by the same volatility match, keep 10
  oracle_size  diagnostic upper bound, uses the query's TRUE future: 10 train windows whose future-64 move size
               (relative to context scale) is closest to the query's actual one, at least 78 bars apart
Also scored: Chronos-Bolt without retrieval, last value.

Metrics per forecast window (loader's train-standardised scale, as the paper): MSE of the median at h=12/64,
weighted quantile loss (2 x mean pinball over the 9 quantiles, a CRPS approximation) at h=12/64, 80% interval
coverage and width over h<=12. Paired differences vs tsrag with day-block CIs (block = window start // 78).
Size skill: Spearman of the 80% interval width (h<=12) with the realised RMS move from the last value (h<=12),
within ticker, averaged over tickers.

Run from TS-RAG/ (see run_plugin.sbatch):
  python ../tsrag_plugin.py --split val --out DIR       (test needs I_AM_ALLOWED_TO_SCORE_TEST=yes)
"""
import argparse
import json
import os
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig

from data_provider.data_factory import data_provider
from models.ChronosBolt import ChronosBoltModelForForecastingWithRetrieval
from retrieve import load_database
from utils.tools import quantiles

p = argparse.ArgumentParser()
p.add_argument("--split", choices=["val", "test"], default="val")
p.add_argument("--root_path", default="../datasets/stocks/")
p.add_argument("--retrieval_database_dir", default="../retrieval_database/")
p.add_argument("--out", required=True)
p.add_argument("--variants", default="tsrag,random,volmatch,hybrid,oracle_size")
p.add_argument("--max_windows", type=int, default=0, help="smoke test: keep only the first N windows per ticker")
cli = p.parse_args()
if cli.split == "test":
    assert os.environ.get("I_AM_ALLOWED_TO_SCORE_TEST") == "yes", "test is scored once, with a frozen config"
os.makedirs(cli.out, exist_ok=True)

SEQ, H, K, SEP, SHORT = 512, 64, 10, 78, 12
args = argparse.Namespace(
    data="custom_retrieve", root_path=cli.root_path,
    data_path=f"stocks_retrieve_stocks_{SEQ}_only_self_train_None.csv",
    model_id=f"stocks_zeroshot_{SEQ}_pred_{H}_{SEQ}_retrieve_{H}",
    seq_len=SEQ, label_len=0, pred_len=H, features="M", target="OT", embed="timeF",
    freq="h", percent=100, max_len=-1, batch_size=256, num_workers=8, top_k=20, mode="only_self_train")
device = torch.device("cuda")
borders = json.load(open(os.path.join(cli.root_path, "borders.json")))
NT = borders["n_train"]

database = load_database(os.path.join(cli.retrieval_database_dir, f"stocks_5minutes_{SEQ}.pkl"))
raw = np.array([database[v]["raw_data"] for v in database]).T
R = StandardScaler().fit_transform(raw).T  # [n_var, T], exactly as zeroshot.py / eval_compare.py
del database
ds, _ = data_provider(args, cli.split, retriever_rawdata=R)
if cli.max_windows:
    keep = cli.max_windows + SEQ + H - 1
    ds.data_x, ds.data_y = ds.data_x[:keep], ds.data_y[:keep]
    ds.timestamp_idx = ds.timestamp_idx[:keep]
    ds.tot_len = cli.max_windows
X = ds.data_x  # [L, n_var]
L, n_var = X.shape
tot = ds.tot_len
top20 = np.asarray(ds.timestamp_idx).astype(np.int64)  # [L, 20, n_var]
assert top20.shape == (L, 20, n_var)
# The cached TS-RAG retrieval lets ~1.4% of picks run past the train border (into val). Every variant here draws
# from train windows only, so keep TS-RAG's valid picks in their original order and pad (rare) short lists by
# cycling the valid ones.
valid = (top20 >= 0) & (top20 + SEQ + H <= NT)
print(f"split={cli.split} L={L} windows/var={tot} n_var={n_var} train starts={NT - SEQ - H + 1}; "
      f"TS-RAG top-20 picks past the train border: {1 - valid[:tot].mean():.4f}; "
      f"rows with <10 valid of 20: {(valid[:tot].sum(1) < K).mean():.5f}", flush=True)
order = np.argsort(~valid, axis=1, kind="stable")
top20 = np.take_along_axis(top20, order, 1)
nvalid = valid.sum(1, keepdims=True)  # [L, 1, n_var]
assert (nvalid[:tot] > 0).all()
pos = np.arange(20)[None, :, None] % np.maximum(nvalid, 1)
top20 = np.take_along_axis(top20, pos, 1)  # first nvalid entries valid; the rest cycle through them
assert (top20[:tot] + SEQ + H <= NT).all() and (top20[:tot] >= 0).all()


def size_feats(S, n_start):
    """For window starts 0..n_start-1 of series S: log(last-hour step RMS / context std) and
    log(future-64 step RMS / context std)."""
    S = np.asarray(S, dtype=np.float64)
    c1 = np.concatenate([[0], np.cumsum(S)])
    c2 = np.concatenate([[0], np.cumsum(S ** 2)])
    d2 = np.concatenate([[0], np.cumsum(np.diff(S) ** 2)])
    t = np.arange(n_start)
    m = (c1[t + SEQ] - c1[t]) / SEQ
    sd = np.sqrt(np.maximum((c2[t + SEQ] - c2[t]) / SEQ - m ** 2, 1e-12))
    last = (d2[t + SEQ - 1] - d2[t + SEQ - 1 - SHORT]) / SHORT        # diffs t+499..t+510
    fut = (d2[t + SEQ - 1 + H] - d2[t + SEQ - 1]) / H                  # diffs t+511..t+574
    return 0.5 * np.log(last + 1e-12) - np.log(sd), 0.5 * np.log(fut + 1e-12) - np.log(sd)


def nearest_sep(sorted_v, sorted_i, target, width=400):
    n = len(sorted_v)
    pos = np.searchsorted(sorted_v, target)
    while True:
        lo, hi = max(0, pos - width), min(n, pos + width)
        cand = sorted_i[lo:hi][np.argsort(np.abs(sorted_v[lo:hi] - target), kind="stable")]
        chosen = []
        for c in cand:
            if all(abs(c - x) >= SEP for x in chosen):
                chosen.append(c)
                if len(chosen) == K:
                    return chosen
        width *= 2


n_db = NT - SEQ - H + 1
db_ctx, db_fut, q_ctx, q_fut = [], [], [], []
for f in range(n_var):
    a, b = size_feats(R[f], n_db)
    db_ctx.append(a), db_fut.append(b)
    a, b = size_feats(X[:, f], tot)
    q_ctx.append(a), q_fut.append(b)

rng = np.random.default_rng(0)
variants = {}
want = cli.variants.split(",")
for v in want:
    arr = np.zeros((L, K, n_var), dtype=np.int64)
    for f in range(n_var):
        if v == "tsrag":
            arr[:tot, :, f] = top20[:tot, :K, f]
        elif v == "random":
            arr[:tot, :, f] = rng.integers(0, n_db, size=(tot, K))
        elif v == "hybrid":
            cand = top20[:tot, :, f]
            d = np.abs(db_ctx[f][cand] - q_ctx[f][:, None])
            arr[:tot, :, f] = np.take_along_axis(cand, np.argsort(d, axis=1, kind="stable")[:, :K], 1)
        elif v in ("volmatch", "oracle_size"):
            key_db, key_q = (db_ctx[f], q_ctx[f]) if v == "volmatch" else (db_fut[f], q_fut[f])
            o = np.argsort(key_db, kind="stable")
            sv, si = key_db[o], o
            for s in range(tot):
                arr[s, :, f] = nearest_sep(sv, si, key_q[s])
        else:
            raise ValueError(v)
    assert arr[:tot].max() + SEQ + H <= NT
    variants[v] = arr
    print(f"built {v}", flush=True)

tau = torch.tensor(quantiles, device=device).view(1, -1, 1)


def window_metrics(q, y, x_last):
    """q [B,9,H] quantile forecasts, y [B,H], x_last [B] -> dict of [B] arrays."""
    med = q[:, len(quantiles) // 2]
    e = y.unsqueeze(1) - q
    pin = torch.maximum(tau * e, (tau - 1) * e)
    r = {}
    for h in (SHORT, H):
        r[f"mse@{h}"] = ((med - y)[:, :h] ** 2).mean(1)
        r[f"wql@{h}"] = 2 * pin[..., :h].mean((1, 2))
    lo, hi = q[:, 0, :SHORT], q[:, -1, :SHORT]
    r["cov80@12"] = ((y[:, :SHORT] >= lo) & (y[:, :SHORT] <= hi)).float().mean(1)
    r["width80@12"] = (hi - lo).mean(1)
    return {k: t.float().cpu().numpy() for k, t in r.items()}


tsrag = ChronosBoltModelForForecastingWithRetrieval.from_pretrained(
    "./checkpoints/base", config=AutoConfig.from_pretrained("./checkpoints/base"), augment="moe")
state = torch.load("./checkpoints/chronos-bolt/best.pth", map_location="cpu")
tsrag.load_state_dict(OrderedDict((k.replace("module.", ""), v) for k, v in state.items()))
tsrag.to(device).eval()
bolt = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", torch_dtype=torch.float32)

ds.top_k = K
ds.distance = np.zeros((L, K, n_var))  # unused by the moe mixer; kept only for shape
results = {}
realised = None
for v in ["_baselines"] + want:
    if v != "_baselines":
        ds.timestamp_idx = variants[v]
    loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=8)
    acc = {}
    with torch.no_grad():
        for batch_x, batch_y, _, _, rseq, dist in tqdm(loader, mininterval=120, desc=v):
            x = batch_x.float().to(device).squeeze(-1)
            y = batch_y.float().to(device).squeeze(-1)
            xl = x[:, -1]
            if v == "_baselines":
                fc = {"Chronos-Bolt (no retrieval)": bolt.predict(x.cpu(), prediction_length=H).float().to(device),
                      "Last value": xl.view(-1, 1, 1).expand(-1, len(quantiles), H)}
                acc.setdefault("_realised", []).append(
                    torch.sqrt(((y[:, :SHORT] - xl[:, None]) ** 2).mean(1)).cpu().numpy())
            else:
                fc = {v: tsrag(context=x, target=y, retrieved_seq=rseq.float().to(device),
                               distances=dist.float().to(device)).quantile_preds.float()}
            for m, q in fc.items():
                for k, a in window_metrics(q, y, xl).items():
                    acc.setdefault((m, k), []).append(a)
    for key, a in acc.items():
        if key == "_realised":
            realised = np.concatenate(a)
        else:
            results.setdefault(key[0], {})[key[1]] = np.concatenate(a)
    print(f"done {v}", flush=True)

# loader order: index = var * tot + start
N = n_var * tot
assert len(realised) == N
day = (np.arange(N) % tot) // SEP
np.savez_compressed(os.path.join(cli.out, f"per_window_{cli.split}.npz"), realised=realised, day=day,
                    **{f"{m}|{k}": a for m, r in results.items() for k, a in r.items()})


def block_ci(d):
    s = pd.Series(d).groupby(day).mean()
    return d.mean(), 1.96 * s.std(ddof=1) / np.sqrt(len(s))


lines = [f"TS-RAG plug-in, split={cli.split}, {n_var} tickers x {tot} windows, {len(np.unique(day))} day blocks"]
mets = ["mse@12", "mse@64", "wql@12", "wql@64", "cov80@12", "width80@12"]
lines.append(f"{'method':28s}" + "".join(f"{m:>12s}" for m in mets) + f"{'size rho':>10s}")
for m, r in results.items():
    rho = np.nanmean([spearmanr(r["width80@12"][f * tot:(f + 1) * tot], realised[f * tot:(f + 1) * tot])[0]
                      for f in range(n_var)])
    lines.append(f"{m:28s}" + "".join(f"{r[k].mean():12.5f}" for k in mets) + f"{rho:10.3f}")
lines.append("\npaired difference vs tsrag (negative = better than TS-RAG's own retrieval), 95% day-block CI:")
for m, r in results.items():
    if m == "tsrag" or "tsrag" not in results:
        continue
    cells = []
    for k in ["mse@12", "mse@64", "wql@12", "wql@64"]:
        mu, h = block_ci(r[k] - results["tsrag"][k])
        cells.append(f"{k} {mu:+.5f} [{mu - h:+.5f}, {mu + h:+.5f}]")
    lines.append(f"  {m:28s} " + " | ".join(cells))
txt = "\n".join(lines)
print(txt)
open(os.path.join(cli.out, f"summary_{cli.split}.txt"), "w").write(txt)
