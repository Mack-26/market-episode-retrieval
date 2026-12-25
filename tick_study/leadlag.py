"""1-second lead-lag direction test: does what SPY / QQQ just did predict a single stock's next few seconds?

E24 (5-minute bars) found no direction signal, including SPY-move regimes. This checks the one place lead-lag is
most plausible: seconds. Index ETFs reprice first and single stocks catch up.
  data      1-second top-of-book bars (alpaca_nvda.py), 20 sessions, same dates for every symbol, 23,400 s per day
  episode   query at second t; outcome = next H s of the stock's mid log return (H = 2, 10, 60), in bp
  features  stock's own return over the last 1/5/10/30 s; SPY's and QQQ's over the same windows (the leaders);
            catch-up gap = beta * leader_30s - stock_30s (beta fitted on history)
  history   sessions 1-14, every 5 s; queries: sessions 15-20, every 10 s
  methods   Random; Own-only kNN (retrieval on the stock's own features: the control); Lead-lag kNN (own + leader
            features + gap, top 10, forecast = mean future); Ridge (same features, no retrieval);
            rule sign(leader last 5 s); rule sign(catch-up gap)
Scores: dir IC, hit rate (zero moves left out), per stock and pooled (signed within-stock ranks); 95% CIs from a
block bootstrap over stock x day x half-hour blocks, 1,000 draws. A leader is never its own leader:
SPY uses QQQ, every other symbol uses SPY for the gap and the rule.

usage: python leadlag.py <bars_dir> <out_dir> SYM [SYM ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

bars, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
symbols = sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)
WIN, HS, K, N_HIST, MAXLB = (1, 5, 10, 30), (2, 10, 60), 10, 14, 30
LEADERS = ("SPY", "QQQ")
METHODS = ["Random", "Own-only kNN", "Lead-lag kNN", "Ridge (lead features)", "Rule: sign(leader 5s)",
           "Rule: sign(catch-up gap)"]
rng = np.random.default_rng(0)


def load(sym):
    files = sorted(bars.glob(f"{sym}_*.parquet"))
    days = [f.stem.split("_", 1)[1] for f in files]
    lm = []
    for f in files:
        b = pd.read_parquet(f, columns=["mid"])
        assert len(b) == 23400, (f, len(b))
        lm.append(np.log(b.mid.to_numpy()) * 1e4)
    return days, lm


data = {s: load(s) for s in sorted(set(symbols) | set(LEADERS))}
days = data[symbols[0]][0]
for s, (d, _) in data.items():
    assert d == days and len(d) == 20, f"{s}: sessions differ or not 20"


def feats(lm, t):
    return np.stack([lm[t] - lm[t - w] for w in WIN], 1)


def episodes(sym, di, stride):
    t = np.arange(MAXLB, 23400 - max(HS), stride)
    lm = data[sym][1][di]
    leader = "QQQ" if sym == "SPY" else "SPY"
    lf = feats(data[leader][1][di], t)
    leads = np.hstack([feats(data[L][1][di], t) for L in LEADERS if L != sym])
    return dict(own=feats(lm, t), lead=leads, l30=lf[:, 3], l5=lf[:, 1],
                fut={h: lm[t + h] - lm[t] for h in HS},
                block=np.array([f"{sym}_{days[di]}_{x // 1800}" for x in t]))


def knn(Xh, Xq, k=K, chunk=512):
    sq = (Xh ** 2).sum(1)
    o = np.empty((len(Xq), k), dtype=np.int64)
    for i in range(0, len(Xq), chunk):
        o[i:i + chunk] = np.argpartition(sq[None, :] - 2 * Xq[i:i + chunk] @ Xh.T, k, axis=1)[:, :k]
    return o


def run(sym):
    H = [episodes(sym, d, 5) for d in range(N_HIST)]
    Q = [episodes(sym, d, 10) for d in range(N_HIST, 20)]
    cat = lambda E, k: np.concatenate([e[k] for e in E])
    hF = {h: np.concatenate([e["fut"][h] for e in H]) for h in HS}
    qF = {h: np.concatenate([e["fut"][h] for e in Q]) for h in HS}
    h30, hl30 = cat(H, "own")[:, 3], cat(H, "l30")
    beta = (h30 @ hl30) / (hl30 @ hl30)
    gap = lambda E: beta * cat(E, "l30") - cat(E, "own")[:, 3]
    Xo_h, Xo_q = cat(H, "own"), cat(Q, "own")
    Xa_h = np.hstack([Xo_h, cat(H, "lead"), gap(H)[:, None]])
    Xa_q = np.hstack([Xo_q, cat(Q, "lead"), gap(Q)[:, None]])

    def zs(h, q):
        m, s = h.mean(0), h.std(0) + 1e-9
        return (h - m) / s, (q - m) / s

    (zo_h, zo_q), (za_h, za_q) = zs(Xo_h, Xo_q), zs(Xa_h, Xa_q)
    nb_own, nb_all = knn(zo_h, zo_q), knn(za_h, za_q)
    fc = {}
    for h in HS:
        rd = [rng.integers(0, len(zo_h), size=(len(zo_q), K)) for _ in range(20)]
        A = np.hstack([za_h, np.ones((len(za_h), 1))])
        w = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ hF[h])
        fc[h] = {"Random": np.mean([hF[h][r].mean(1) for r in rd], 0),
                 "Own-only kNN": hF[h][nb_own].mean(1),
                 "Lead-lag kNN": hF[h][nb_all].mean(1),
                 "Ridge (lead features)": np.hstack([za_q, np.ones((len(za_q), 1))]) @ w,
                 "Rule: sign(leader 5s)": cat(Q, "l5"),
                 "Rule: sign(catch-up gap)": gap(Q)}
    info = (f"{sym}: {len(zo_h):,} history, {len(zo_q):,} queries, leader = "
            f"{'QQQ' if sym == 'SPY' else 'SPY'}, beta = {beta:.2f}")
    return dict(block=cat(Q, "block"), y=qF, fc=fc, info=info)


def prank(x):
    return pd.Series(x).rank(pct=True).to_numpy()


def spear(a, b):
    return np.corrcoef(prank(a), prank(b))[0, 1]


def hit(f, y):
    m = (y != 0) & (f != 0)
    return np.mean(np.sign(f[m]) == np.sign(y[m]))


def boot(stat, blocks, *arrs):
    est = stat(*arrs)
    bs = []
    for _ in range(1000):
        sel = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        bs.append(stat(*[a[sel] for a in arrs]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    c = 0.5 if stat is hit else 0.0
    flag = " *" if lo > c or hi < c else "  "
    return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]{flag}"


def table(title, block, y_by_h, fc_by_h):
    blocks = pd.Series(np.arange(len(block))).groupby(block).apply(np.array).tolist()
    L = [f"\n##### {title}  ({len(block):,} queries, {len(blocks)} blocks)   * = CI excludes chance"]
    for h in HS:
        y = y_by_h[h]
        L.append(f"=== next {h} s (zero-move share {(y == 0).mean():.2f})")
        L.append(f"  {'method':26s}{'dir IC':>28s}{'hit rate':>28s}")
        for m in METHODS:
            d = fc_by_h[h][m]
            L.append(f"  {m:26s}{boot(spear, blocks, d, y):>28s}{boot(hit, blocks, d, y):>28s}")
    return L


lines, runs = [], {}
for sym in symbols:
    runs[sym] = run(sym)
    lines.append(runs[sym]["info"])
    print(runs[sym]["info"], flush=True)
for sym, r in runs.items():
    lines += table(sym, r["block"], r["y"], r["fc"])
    print(f"table done: {sym}", flush=True)
if len(runs) > 1:
    signed = lambda v: np.sign(v) * prank(np.abs(v))
    single = [s for s in runs if s not in LEADERS]
    for title, group in [("POOLED single stocks " + ", ".join(single), single),
                         ("POOLED all " + ", ".join(runs), list(runs))]:
        block = np.concatenate([runs[s]["block"] for s in group])
        y_by_h = {h: np.concatenate([signed(runs[s]["y"][h]) for s in group]) for h in HS}
        fc_by_h = {h: {m: np.concatenate([signed(runs[s]["fc"][h][m]) for s in group]) for m in METHODS}
                   for h in HS}
        lines += table(title, block, y_by_h, fc_by_h)
txt = "\n".join(lines)
print(txt)
(out / "leadlag.txt").write_text(txt)
