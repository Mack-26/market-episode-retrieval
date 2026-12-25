"""Explorer diag for the round 9 plan (val-A only, read-only): herd N beyond 200, and weighted herding
(Bayes act under a weighted pool law) with PredVol-kernel or rank-decay weights. Single seed for r4."""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, "/home/aromanan/learned_retriever")
from setlevel import load_base, baseline_scores, learned_scores, pool_mats, es_curve, rand_curve, oracle, herd
from retrieval_metrics import predvol_prediction

def wherd(D, w, kmax=10):
    # greedy Bayes act: minimise E_w[ES(S, X)], X ~ w over pool rows
    a = D @ w
    sel, A, Bs = [], 0.0, 0.0
    cross = np.zeros(len(a))
    for m in range(kmax):
        v = (A + a) / (m + 1) - (Bs + 2 * cross) / (2 * (m + 1) ** 2)
        v[sel] = np.inf
        c = int(np.argmin(v)); sel.append(c)
        A += a[c]; Bs += 2 * cross[c]; cross += D[:, c]
    return np.array(sel)

G = {}
def one(qi):
    g = G; ix = g["groups"][qi]; qr = g["qr"][ix[0]]; cr = g["cr"][ix]; y = g["Y"][qr]
    out = {}
    for view in ("raw", "resc"):
        X = g["Y"][cr] if view == "raw" else g["Y"][cr] * np.exp(g["ls"][qr] - g["ls"][cr])[:, None]
        D, dy = pool_mats(X, y)
        rn = rand_curve(dy, D)[-1]; oc = es_curve(oracle(dy, D), dy, D)[-1]
        def rec(name, s):
            out[(view, name)] = ((rn - es_curve(s, dy, D)[-1]) / (rn - oc), (rn - es_curve(s, dy, D)[-1]))
        rec("Pool-herd", herd(D, np.arange(len(D))))
        dist = np.abs(g["lrms"][cr] - g["pred"][qr])
        for base in ("PredVol-match", "r4 s0"):
            o = np.argsort(-g["S"][base][ix], kind="stable")
            for n in (200, 300, 400):
                rec(f"{base} +herd{n}", herd(D, o[:n]))
            rank = np.empty(len(o)); rank[o] = np.arange(len(o))
            for n0 in (50, 100, 200):
                w = np.exp(-rank / n0); rec(f"{base} +wherd(rank n0={n0})", wherd(D, w / w.sum()))
        for tau in (0.1, 0.2, 0.35, 0.5, 1.0):
            w = np.exp(-dist / tau); rec(f"PredVol kernel wherd tau={tau}", wherd(D, w / w.sum()))
    return qi, out

if __name__ == "__main__":
    d = load_base("val"); lab = d["lab"]
    base = baseline_scores(d)
    rms = np.sqrt((d["Y"] ** 2).mean(1))
    pred, lrms = predvol_prediction(__import__("setlevel").P / "episodes/q12_h12", d["train"], d["rv"], rms)
    lr = learned_scores(lab, rounds=[4])
    S = {"PredVol-match": base["PredVol-match"], "r4 s0": lr["r4_symctx_orglv [original]"][0]}
    groups = list(lab.groupby("query_id", sort=False).indices.values())
    qids = lab.query_id.unique()
    qrow = d["row"][qids].to_numpy()
    sd = d["ep"].session_date.to_numpy()[qrow].astype(str)
    dates = np.sort(np.unique(sd)); perm = np.random.default_rng(8).permutation(dates)
    inA = np.isin(sd, perm[: len(perm) // 2])
    Q = np.searchsorted(d["edges"], d["rv"][qrow], side="right") + 1
    scale = np.maximum(d["rv"][qrow], d["floor"])
    G.update(groups=groups, qr=lab.qr.to_numpy(), cr=lab.cr.to_numpy(), Y=d["Y"], ls=d["ls"], S=S, lrms=lrms, pred=pred)
    A = np.flatnonzero(inA)
    with Pool(8) as p:
        res = p.map(one, A, chunksize=8)
    rows = []
    for qi, out in res:
        for (view, name), (n, raw) in out.items():
            rows.append((qi, view, name, n, raw / scale[qi], Q[qi]))
    df = pd.DataFrame(rows, columns=["qi", "view", "method", "nES10", "sES10", "Q"])
    df.to_csv(sys.argv[1], index=False)
    t = df.groupby(["view", "method"]).agg(nES10=("nES10", "mean"), sES10=("sES10", "mean")).unstack(0).round(4)
    t2 = df[df.Q == 4].groupby(["view", "method"]).nES10.mean().unstack(0).round(4).add_prefix("Q4_")
    print(f"val-A queries {len(A)}"); print(t.join(t2).to_string())
