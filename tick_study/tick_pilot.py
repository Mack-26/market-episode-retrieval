"""1-second pilot across several stocks: is the direction or the size of the next minute retrievable?

Same fixed design as nvda_pilot.py, run per stock (retrieval only within the stock's own history), plus a pooled
row in which forecasts and outcomes are first turned into within-stock percentile ranks (so pooled correlations
are within-stock, not driven by one stock being more volatile than another).
  data      1-second top-of-book bars (alpaca_nvda.py --symbol S), 20 sessions in date order, files S_<date>.parquet
  episode   observe 60 s, outcome = next H s of mid log returns (H = 10, 60)
  history   sessions 1-14, candidate episodes every 5 s;  queries: sessions 15-20, one every 60 s
  methods   Random, Euclidean (ret), Vol-match, Euclidean (ret+OB), Imbalance-match, Ridge (no retrieval),
            Last-10s reversal, Own RV (no retrieval); forecasts = mean (direction) / mean |.| (size) of the top 10
Scores: dir IC (Spearman), hit rate (zero moves left out), size IC; 95% CIs from a block bootstrap over
30-minute blocks (stock x day x half-hour), 1,000 draws. Stocks without 20 sessions are skipped and listed.

usage: python tick_pilot.py <bars_dir> <out_dir> SYM [SYM ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

bars, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
symbols = sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)
OBS, HS, K, N_HIST = 60, (10, 60), 10, 14
METHODS = ["Random", "Euclidean (ret)", "Vol-match", "Euclidean (ret+OB)", "Imbalance-match",
           "Ridge (no retrieval)", "Last-10s reversal", "Own RV (no retrieval)"]
rng = np.random.default_rng(0)


def episodes(f, stride):
    b = pd.read_parquet(f)
    lm = np.log(b.mid.to_numpy())
    r = np.diff(lm) * 1e4
    imb = ((b.bid_size - b.ask_size) / (b.bid_size + b.ask_size).clip(lower=1)).to_numpy()
    starts = np.arange(0, len(lm) - 1 - OBS - max(HS), stride)
    idx = starts[:, None] + np.arange(OBS)
    end = starts + OBS
    return dict(R=r[idx], I=imb[idx + 1], fut={h: (lm[end + h] - lm[end]) * 1e4 for h in HS},
                day=f.stem.split("_", 1)[1], t=end)


def knn(Xh, Xq, k=K, chunk=256):
    sq = (Xh ** 2).sum(1)
    o = np.empty((len(Xq), k), dtype=np.int64)
    for i in range(0, len(Xq), chunk):
        o[i:i + chunk] = np.argpartition(sq[None, :] - 2 * Xq[i:i + chunk] @ Xh.T, k, axis=1)[:, :k]
    return o


def run(sym):
    files = sorted(bars.glob(f"{sym}_*.parquet"))
    if len(files) != 20:
        return None
    H = [episodes(f, 5) for f in files[:N_HIST]]
    Q = [episodes(f, 60) for f in files[N_HIST:]]
    cat = lambda E, k: np.concatenate([e[k] for e in E])
    hR, hI, qR, qI = cat(H, "R"), cat(H, "I"), cat(Q, "R"), cat(Q, "I")
    hF = {h: np.concatenate([e["fut"][h] for e in H]) for h in HS}
    qF = {h: np.concatenate([e["fut"][h] for e in Q]) for h in HS}
    block = np.concatenate([[f"{sym}_{e['day']}_{t // 1800}" for t in e["t"]] for e in Q])
    mu, sd = hR.mean(), hR.std()
    zR_h, zR_q = (hR - mu) / sd, (qR - mu) / sd
    zI_h, zI_q = (hI - hI.mean()) / hI.std(), (qI - hI.mean()) / hI.std()
    lrv_h, lrv_q = np.log(np.sqrt((hR ** 2).sum(1)) + 1e-6), np.log(np.sqrt((qR ** 2).sum(1)) + 1e-6)
    imbf = lambda I: np.stack([I[:, -1], I[:, -10:].mean(1)], 1)
    fI_h, fI_q = imbf(hI), imbf(qI)
    fI_q, fI_h = (fI_q - fI_h.mean(0)) / fI_h.std(0), (fI_h - fI_h.mean(0)) / fI_h.std(0)
    nbrs = {"Euclidean (ret)": knn(zR_h, zR_q),
            "Vol-match": np.argpartition(np.abs(lrv_q[:, None] - lrv_h[None, :]), K, axis=1)[:, :K],
            "Euclidean (ret+OB)": knn(np.hstack([zR_h, zI_h]), np.hstack([zR_q, zI_q])),
            "Imbalance-match": knn(fI_h, fI_q)}
    res = {"block": block, "y": qF, "fc": {}}
    for h in HS:
        fc = {m: (hF[h][nb].mean(1), np.abs(hF[h][nb]).mean(1)) for m, nb in nbrs.items()}
        rd = [rng.integers(0, len(hR), size=(len(qR), K)) for _ in range(20)]
        fc["Random"] = (np.mean([hF[h][r].mean(1) for r in rd], 0), np.mean([np.abs(hF[h][r]).mean(1) for r in rd], 0))
        Xh, Xq = np.hstack([zR_h, zI_h, lrv_h[:, None]]), np.hstack([zR_q, zI_q, lrv_q[:, None]])
        A = np.hstack([Xh, np.ones((len(Xh), 1))])
        w = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ hF[h])
        fc["Ridge (no retrieval)"] = (np.hstack([Xq, np.ones((len(Xq), 1))]) @ w, None)
        fc["Last-10s reversal"] = (-qR[:, -10:].sum(1), None)
        fc["Own RV (no retrieval)"] = (None, lrv_q)
        res["fc"][h] = fc
    res["info"] = f"{sym}: {len(hR):,} history episodes ({files[0].stem}..{files[N_HIST - 1].stem}), {len(qR):,} queries"
    return res


def prank(x):
    return pd.Series(x).rank(pct=True).to_numpy()


def spear(a, b):
    return np.corrcoef(prank(a), prank(b))[0, 1]


def hit(f, y):
    m = y != 0
    return np.mean(np.sign(f[m]) == np.sign(y[m]))


def boot(stat, blocks, *arrs):
    est = stat(*arrs)
    bs = []
    for _ in range(1000):
        sel = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        bs.append(stat(*[a[sel] for a in arrs]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def table(title, block, y_by_h, fc_by_h):
    blocks = pd.Series(np.arange(len(block))).groupby(block).apply(np.array).tolist()
    L = [f"\n##### {title}  ({len(block):,} queries, {len(blocks)} blocks)"]
    for h in HS:
        y = y_by_h[h]
        L.append(f"=== next {h} s (zero-move share {(y == 0).mean():.2f})")
        L.append(f"  {'method':24s}{'dir IC':>26s}{'hit rate':>26s}{'size IC':>26s}")
        for m in METHODS:
            d, s = fc_by_h[h][m]
            L.append(f"  {m:24s}" + (f"{boot(spear, blocks, d, y):>26s}{boot(hit, blocks, d, y):>26s}"
                                     if d is not None else " " * 52)
                     + (f"{boot(spear, blocks, s, np.abs(y)):>26s}" if s is not None else ""))
    return L


lines, runs, skipped = [], {}, []
for sym in symbols:
    r = run(sym)
    if r is None:
        skipped.append(sym)
        continue
    runs[sym] = r
    lines.append(r["info"])
    print(r["info"], flush=True)
lines.append(f"skipped (not 20 sessions): {skipped or 'none'}")
for sym, r in runs.items():
    lines += table(sym, r["block"], r["y"], r["fc"])
if len(runs) > 1:
    # pooled: signed within-stock percentile ranks (sign kept for the hit rate, size by within-stock rank)
    signed = lambda v: np.sign(v) * prank(np.abs(v))
    block = np.concatenate([r["block"] for r in runs.values()])
    y_by_h, fc_by_h = {}, {}
    for h in HS:
        y_by_h[h] = np.concatenate([signed(r["y"][h]) for r in runs.values()])
        fc_by_h[h] = {}
        for m in METHODS:
            d = [r["fc"][h][m][0] for r in runs.values()]
            s = [r["fc"][h][m][1] for r in runs.values()]
            fc_by_h[h][m] = (np.concatenate([signed(x) for x in d]) if d[0] is not None else None,
                             np.concatenate([prank(x) for x in s]) if s[0] is not None else None)
    lines += table(f"POOLED over {', '.join(runs)} (within-stock ranks)", block, y_by_h, fc_by_h)
txt = "\n".join(lines)
print(txt)
(out / "tick_pilot.txt").write_text(txt)
