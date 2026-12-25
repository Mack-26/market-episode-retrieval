"""NVDA 1-second pilot: is the direction or the size of the next minute retrievable at second scale?

Design (fixed before looking at results; no tuning, one evaluation):
  data      1-second top-of-book bars (alpaca_nvda.py), 20 sessions in date order
  episode   observe 60 s, outcome = the next H s of mid-price log returns (H = 10 and 60 reported)
  history   sessions 1-14: candidate episodes every 5 s (outcome inside the same session)
  queries   sessions 15-20: one query every 60 s (outcomes do not overlap at H <= 60)
  retrieval each method returns the 10 nearest history episodes; its forecast is their mean future return
            (direction) and their mean absolute future return (size)
Methods
  Random              10 random history episodes (mean of 20 draws)
  Euclidean (ret)     60 one-second mid returns, z-scored with history statistics
  Vol-match           |log RV(60 s) difference|
  Euclidean (ret+OB)  returns plus 60 s of order-book imbalance (bid_size-ask_size)/(bid_size+ask_size)
  Imbalance-match     last imbalance and its 10 s mean (the known microstructure signal)
  Ridge (no retrieval)  linear regression of the future return on all features, fit on history: is there a
                        signal at all, retrieval aside?
  Last-10s reversal   forecast = -(return of the last 10 s), size = none (classic bid-ask-bounce benchmark)
Scores over queries, with 95% CIs from a 30-minute block bootstrap (1,000 draws):
  dir IC     Spearman(forecast mean return, actual return)
  hit rate   share of queries with matching sign (queries with a zero actual move left out)
  size IC    Spearman(forecast size, actual |return|); benchmark "own RV" = the query's own last-60 s RV

usage: python nvda_pilot.py <bars_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

bars, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
out.mkdir(parents=True, exist_ok=True)
files = sorted(bars.glob("NVDA_*.parquet"))
assert len(files) == 20, len(files)
OBS, HS, K, N_HIST = 60, (10, 60), 10, 14
rng = np.random.default_rng(0)


def episodes(f, stride):
    b = pd.read_parquet(f)
    lm = np.log(b.mid.to_numpy())
    r = np.diff(lm) * 1e4                                    # bps, r[i] = second i -> i+1
    imb = ((b.bid_size - b.ask_size) / (b.bid_size + b.ask_size).clip(lower=1)).to_numpy()
    T = len(lm)
    starts = np.arange(0, T - 1 - OBS - max(HS), stride)
    idx = starts[:, None] + np.arange(OBS)
    R = r[idx]                                               # [n, 60] returns inside the observation
    I = imb[idx + 1]                                         # imbalance at the end of each observed second
    end = starts + OBS                                       # index of the last observed second
    fut = {h: (lm[end + h] - lm[end]) * 1e4 for h in HS}
    return dict(R=R, I=I, fut=fut, day=f.stem[5:], t=end)


H = [episodes(f, 5) for f in files[:N_HIST]]
Q = [episodes(f, 60) for f in files[N_HIST:]]
cat = lambda E, k: np.concatenate([e[k] for e in E])
hR, hI, qR, qI = cat(H, "R"), cat(H, "I"), cat(Q, "R"), cat(Q, "I")
hF = {h: np.concatenate([e["fut"][h] for e in H]) for h in HS}
qF = {h: np.concatenate([e["fut"][h] for e in Q]) for h in HS}
q_block = np.concatenate([[f"{e['day']}_{t // 1800}" for t in e["t"]] for e in Q])
print(f"history episodes {len(hR):,} ({files[0].stem[5:]}..{files[N_HIST - 1].stem[5:]}), "
      f"queries {len(qR):,} ({files[N_HIST].stem[5:]}..{files[-1].stem[5:]})", flush=True)

mu, sd = hR.mean(), hR.std()
zR_h, zR_q = (hR - mu) / sd, (qR - mu) / sd
zI_h, zI_q = (hI - hI.mean()) / hI.std(), (qI - hI.mean()) / hI.std()
lrv_h, lrv_q = np.log(np.sqrt((hR ** 2).sum(1)) + 1e-6), np.log(np.sqrt((qR ** 2).sum(1)) + 1e-6)
imbf = lambda I: np.stack([I[:, -1], I[:, -10:].mean(1)], 1)
fI_h, fI_q = imbf(hI), imbf(qI)
fI_q, fI_h = (fI_q - fI_h.mean(0)) / fI_h.std(0), (fI_h - fI_h.mean(0)) / fI_h.std(0)


def knn(Xh, Xq, k=K, chunk=256):
    sq = (Xh ** 2).sum(1)
    outi = np.empty((len(Xq), k), dtype=np.int64)
    for i in range(0, len(Xq), chunk):
        d = sq[None, :] - 2 * Xq[i:i + chunk] @ Xh.T
        outi[i:i + chunk] = np.argpartition(d, k, axis=1)[:, :k]
    return outi


nbrs = {
    "Euclidean (ret)": knn(zR_h, zR_q),
    "Vol-match": np.argpartition(np.abs(lrv_q[:, None] - lrv_h[None, :]), K, axis=1)[:, :K],
    "Euclidean (ret+OB)": knn(np.hstack([zR_h, zI_h]), np.hstack([zR_q, zI_q])),
    "Imbalance-match": knn(fI_h, fI_q),
}
fc = {}
for h in HS:
    for m, nb in nbrs.items():
        fc[(m, h)] = (hF[h][nb].mean(1), np.abs(hF[h][nb]).mean(1))
    rd = [rng.integers(0, len(hR), size=(len(qR), K)) for _ in range(20)]
    fc[("Random", h)] = (np.mean([hF[h][r].mean(1) for r in rd], 0), np.mean([np.abs(hF[h][r]).mean(1) for r in rd], 0))
    Xh = np.hstack([zR_h, zI_h, lrv_h[:, None]])
    Xq = np.hstack([zR_q, zI_q, lrv_q[:, None]])
    A = np.hstack([Xh, np.ones((len(Xh), 1))])
    w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ hF[h])
    fc[("Ridge (no retrieval)", h)] = (np.hstack([Xq, np.ones((len(Xq), 1))]) @ w, None)
    fc[("Last-10s reversal", h)] = (-qR[:, -10:].sum(1), None)
    fc[("Own RV (no retrieval)", h)] = (None, lrv_q)


def rank(x):
    return pd.Series(x).rank().to_numpy()


def spear(a, b):
    return np.corrcoef(rank(a), rank(b))[0, 1]


blocks = pd.Series(np.arange(len(qR))).groupby(q_block).apply(np.array).tolist()


def boot(stat, *arrs):
    est = stat(*arrs)
    bs = []
    for _ in range(1000):
        sel = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        bs.append(stat(*[a[sel] for a in arrs]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def hit(f, y):
    m = y != 0
    return np.mean(np.sign(f[m]) == np.sign(y[m]))


lines = [f"NVDA 1-second pilot: {len(hR):,} history episodes (14 sessions), {len(qR):,} queries (6 sessions), "
         f"{len(blocks)} 30-min blocks"]
order = ["Random", "Euclidean (ret)", "Vol-match", "Euclidean (ret+OB)", "Imbalance-match",
         "Ridge (no retrieval)", "Last-10s reversal", "Own RV (no retrieval)"]
for h in HS:
    y = qF[h]
    lines.append(f"\n=== next {h} s (share of queries with zero mid move: {(y == 0).mean():.2f})")
    lines.append(f"  {'method':24s}{'dir IC':>26s}{'hit rate':>26s}{'size IC':>26s}")
    for m in order:
        d, s = fc[(m, h)]
        lines.append(f"  {m:24s}" + (f"{boot(spear, d, y):>26s}{boot(hit, d, y):>26s}" if d is not None else " " * 52)
                     + (f"{boot(spear, s, np.abs(y)):>26s}" if s is not None else ""))
txt = "\n".join(lines)
print(txt)
(out / "pilot.txt").write_text(txt)
