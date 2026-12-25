"""Round 9 (E36 / E37 / E39): more set selectors on top of setlevel.py, val only.

New selectors (all pick 10 pool members; ES@k of the first k picks, both views, like setlevel.py):
  herd N      herding inside the top-N (setlevel.herd), N in 150 / 250 / 300 / 400 here (20..200 are in E34)
  wherd(w)    greedy Bayes act under a weighted pool law: minimise sum_j w_j ES(S, x_j). Same greedy as the
              oracle with d(c, y) replaced by a_c = sum_j w_j d(c, x_j) (explorer's setes_r9_diag.py).
              Uniform w gives Pool-herd. Weights:
                wk  kernel on a vol distance: w ~ exp(-dist / tau)
                     'PredVol kernel'          dist = |log rms(y_c) - ridge pred_q|   (PredVol-match's distance)
                     'PredVol(volfc) kernel'   dist = |log step-rms(y_c) - ls_predvol_q|
                     'Vol-match kernel'        dist = |log rv_c - log rv_q|
                wr  rank decay of a ranking: w ~ exp(-rank / n0)
                ws  the ranking's own softmax law: w = softmax(s / (tau * sd_q(s))); 'nat' = softmax(s) as is
The candidate's future path is only used through the law members (as every set method does); the weights use
decision-time inputs (query obs, vol forecasts) and the candidates' known futures.

  python setlevel_r9.py e36 <out>                    new E36 entries on the val label pool
  python setlevel_r9.py e37 <out> --runs DIR         E37 entries for the run folders in DIR (val label pool)
  python setlevel_r9.py val2 <out> --spec FILE       the entries listed in FILE on runs/round5/es_pool_val2
Outputs follow setlevel.run: curves.npz (es, sel, rnd, orc), entries.json, queries.parquet.
"""
import argparse
import json

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from setlevel import (DIV_BASES, K, KEY, P, R, VIEWS, es_curve, herd, load_base, mmr, oracle, pool_mats,
                      rand_curve)

HERD_N9 = (150, 250, 300, 400)
HERD_ALL = (20, 50, 100, 150, 200, 250, 300, 400)
WR_N0 = (50, 100, 200, 400)
WK_TAU = (0.2, 0.35, 0.5, 0.75, 1.0)
WS_TAU = (0.5, 1.0, 2.0, "nat")
WS_BASES = ["r2_es [original]", "r2_es_obs [original]", "r3_ples_symctx [original]", "r6_std_law [original]"]
KERNELS = ["PredVol kernel", "PredVol(volfc) kernel", "Vol-match kernel"]
VAL2 = R / "round5/es_pool_val2"


def wherd(D, w, kmax=K):
    a = D @ w
    sel, A, Bs = [], 0.0, 0.0
    cross = np.zeros(len(a))
    for m in range(kmax):
        v = (A + a) / (m + 1) - (Bs + 2 * cross) / (2 * (m + 1) ** 2)
        v[sel] = np.inf
        c = int(np.argmin(v))
        sel.append(c)
        A += a[c]
        Bs += 2 * cross[c]
        cross += D[:, c]
    return np.array(sel)


def softw(s, tau):
    z = s if tau == "nat" else s / (float(tau) * max(s.std(), 1e-12))
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


# ---------- data ----------

def vol_dists(d, qr, cr):
    """Per-pair distances the kernels use (decision-time on the query side)."""
    from retrieval_metrics import predvol_prediction
    Y, rv, ls = d["Y"], d["rv"], d["ls"]
    rms = np.sqrt((Y ** 2).mean(1))
    pred, lrms = predvol_prediction(P / "episodes/q12_h12", d["train"], rv, rms)
    lstep = np.log(np.sqrt((np.diff(np.concatenate([np.zeros((len(Y), 1)), Y], 1), axis=1) ** 2).mean(1)) + 1e-7)
    lrv = np.log(rv + 1e-12)
    assert np.isfinite(pred).all() and np.isfinite(lstep).all() and np.isfinite(ls).all()
    return {"PredVol kernel": np.abs(lrms[cr] - pred[qr]), "PredVol(volfc) kernel": np.abs(lstep[cr] - ls[qr]),
            "Vol-match kernel": np.abs(lrv[cr] - lrv[qr])}


def val2_base(d):
    """es_pool_val2 pairs in the same layout as load_base's lab (query order of the file)."""
    lab = pd.read_parquet(VAL2 / "processed/labels/q12_h12/labels.parquet", columns=KEY + ["query_split"])
    assert (lab.query_split == "val").all()
    lab["qr"] = d["row"][lab.query_id].to_numpy()
    lab["cr"] = d["row"][lab.candidate_id].to_numpy()
    assert (d["ep"].split.to_numpy()[lab.qr] == "val").all()
    return lab


def baselines_on(d, lab, bm25_file):
    """evaluate.py's baselines on an arbitrary pool (no TS-RAG here: its scores need the TS-RAG model)."""
    from retrieval_metrics import cross_rag_vectors, predvol_prediction
    Y, rv, train = d["Y"], d["rv"], d["train"]
    qr, cr = lab.qr.to_numpy(), lab.cr.to_numpy()
    S = {}
    b = pd.read_parquet(bm25_file)
    S["BM25"] = lab[KEY].merge(b, on=KEY, how="left", validate="1:1")["BM25"].to_numpy(np.float64)
    lrv = np.log(rv + 1e-12)
    S["Vol-match"] = -np.abs(lrv[qr] - lrv[cr])
    rms = np.sqrt((Y ** 2).mean(1))
    S["Calm prior"] = -rv[cr]
    S["Flat-future prior"] = -rms[cr]
    W = cross_rag_vectors(d["raw"][:, :, 0])
    S["Cross-RAG"] = (W[qr] * W[cr]).sum(1)
    del W
    pred, lrms = predvol_prediction(P / "episodes/q12_h12", train, rv, rms)
    S["PredVol-match"] = -np.abs(lrms[cr] - pred[qr])
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    return S


def learned_on(lab, dirs, fname):
    """{'name [labels]': {seed: scores}} for run folders `dirs`, read from fname inside each."""
    out = {}
    for p in dirs:
        meta = json.loads((p / "run.json").read_text())
        s = lab[KEY].merge(pd.read_parquet(p / fname), on=KEY, how="left", validate="1:1")["score"].to_numpy()
        assert np.isfinite(s).all(), p
        out.setdefault(f"{meta['name']} [{meta['labels']}]", {})[int(meta["seed"])] = s.astype(np.float64)
    return out


# ---------- per-query curves ----------

G = {}


def one_query(qi):
    g = G
    ix = g["groups"][qi]
    qr = g["qr"][ix[0]]
    cr = g["cr"][ix]
    y = g["Y"][qr]
    ent = g["ent"]
    es = np.empty((len(ent) + 1, 2, K))
    sel = np.empty((len(ent) + 1, 2, K), np.int16)
    rnd = np.empty((2, K))
    orc = np.empty((2, K))
    orders = {c: np.argsort(-g["cols"][c][ix], kind="stable") for c in g["need_order"]}
    for v, view in enumerate(VIEWS):
        X = g["Y"][cr] if view == "raw" else g["Y"][cr] * np.exp(g["ls"][qr] - g["ls"][cr])[:, None]
        D, dy = pool_mats(X, y)
        med = np.median(D[np.triu_indices(len(D), 1)])
        rnd[v] = rand_curve(dy, D)
        orc[v] = es_curve(oracle(dy, D), dy, D)
        for e, (_, c, kind, par) in enumerate(ent):
            if kind == "top":
                s = orders[c][:K]
            elif kind == "herd":
                s = herd(D, orders[c][:par])
            elif kind == "mmr":
                s = mmr(orders[c], D, par, med)
            elif kind == "wr":
                rank = np.empty(len(ix))
                rank[orders[c]] = np.arange(len(ix))
                w = np.exp(-rank / par)
                s = wherd(D, w / w.sum())
            elif kind == "ws":
                s = wherd(D, softw(g["cols"][c][ix], par))
            elif kind == "wk":
                w = np.exp(-g["dist"][c][ix] / par)
                s = wherd(D, w / w.sum())
            else:
                raise ValueError(kind)
            sel[e, v] = s
            es[e, v] = es_curve(s, dy, D)
        s = herd(D, np.arange(len(D)))
        sel[-1, v] = s
        es[-1, v] = es_curve(s, dy, D)
    return es, sel, rnd, orc


def compute(out, d, lab, cols, dist, ent, procs, nq=None):
    t0 = time.time()
    groups = list(lab.groupby("query_id", sort=False).indices.values())
    qids = lab.query_id.unique()
    assert all(len(ix) == len(groups[0]) for ix in groups)
    if nq:
        groups, qids = groups[:nq], qids[:nq]
    need = sorted({c for _, c, kind, _ in ent if kind in ("top", "herd", "mmr", "wr")})
    G.update(groups=groups, qr=lab.qr.to_numpy(), cr=lab.cr.to_numpy(), Y=d["Y"], ls=d["ls"], cols=cols, dist=dist,
             ent=ent, need_order=need)
    print(f"{len(ent)} entries, {len(groups)} queries", flush=True)
    with Pool(procs) as pool:
        res = pool.map(one_query, range(len(groups)), chunksize=8)
    es = np.stack([r[0] for r in res], 1)
    sel = np.stack([r[1] for r in res], 1)
    rnd = np.stack([r[2] for r in res])
    orc = np.stack([r[3] for r in res])
    labels = [e[0] for e in ent] + ["Pool-herd (query-blind)"]
    qrow = d["row"][qids].to_numpy()
    meta = pd.DataFrame({"query_id": qids, "rv": d["rv"][qrow],
                         "session_date": d["ep"].session_date.to_numpy()[qrow].astype(str),
                         "Q": np.searchsorted(d["edges"], d["rv"][qrow], side="right") + 1})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out / "queries.parquet", index=False)
    np.savez_compressed(out / "curves.npz", es=es, sel=sel, rnd=rnd, orc=orc)
    (out / "entries.json").write_text(json.dumps({"labels": labels, "entries": [list(map(str, e)) for e in ent],
                                                  "floor": d["floor"], "views": VIEWS}, indent=1))
    print(f"done {time.time() - t0:.0f}s, min oracle gap {(rnd - orc).min():.2e}", flush=True)


def seed_cols(name, seeds):
    return {f"{name} s{s}": v for s, v in seeds.items()}


def e36(out, procs, nq):
    from setlevel import baseline_scores, learned_scores
    d = load_base("val")
    lab = d["lab"]
    base = baseline_scores(d)
    learned = learned_scores(lab)
    cols = dict(base)
    ent = []
    for m in DIV_BASES + [w for w in WS_BASES if w not in DIV_BASES]:
        keys = [m] if m in base else list(seed_cols(m, learned[m]))
        for c in keys:
            cols[c] = base[m] if m in base else learned[m][int(c.rsplit(" s", 1)[1])]
            suf = c[len(m):]
            if m in DIV_BASES:
                ent += [(f"{m} +herd{n}{suf}", c, "herd", n) for n in HERD_N9]
                ent += [(f"{m} +wr{n0}{suf}", c, "wr", n0) for n0 in WR_N0]
            if m in WS_BASES:
                ent += [(f"{m} +ws{t}{suf}", c, "ws", t) for t in WS_TAU]
    dist = vol_dists(d, lab.qr.to_numpy(), lab.cr.to_numpy())
    for k in KERNELS:
        ent += [(f"{k} +wk{t}", k, "wk", t) for t in WK_TAU]
    compute(out, d, lab, cols, dist, ent, procs, nq)


def e37(out, runs, procs, nq):
    d = load_base("val")
    lab = d["lab"]
    dirs = sorted(p for p in Path(runs).iterdir() if (p / "run.json").exists())
    learned = learned_on(lab, dirs, "scores.parquet")
    cols, ent = {}, []
    for m, seeds in learned.items():
        for c, v in seed_cols(m, seeds).items():
            cols[c] = v
            suf = c[len(m):]
            ent.append((c, c, "top", None))
            ent += [(f"{m} +herd{n}{suf}", c, "herd", n) for n in HERD_ALL]
            ent += [(f"{m} +ws{t}{suf}", c, "ws", t) for t in WS_TAU]
    compute(out, d, lab, cols, {}, ent, procs, nq)


def val2(out, spec, procs, nq):
    """spec: {"learned_dirs": [...], "entries": [[label, col, kind, param], ...]}; col names a baseline, a kernel,
    or 'name [labels] sN' of a learned run (scored into scores_val2_r9.parquet)."""
    sp = json.loads(Path(spec).read_text())
    d = load_base("val")
    lab = val2_base(d)
    cols = baselines_on(d, lab, VAL2 / "baselines/scores_bm25.parquet")
    dirs = [Path(p) for p in sp["learned_dirs"]]
    for m, seeds in learned_on(lab, dirs, "scores_val2_r9.parquet").items():
        cols.update(seed_cols(m, seeds))
    dist = vol_dists(d, lab.qr.to_numpy(), lab.cr.to_numpy())
    ent = []
    for lab_, c, kind, par in sp["entries"]:
        if kind in ("herd", "wr"):
            par = int(par)
        elif kind in ("mmr", "wk"):
            par = float(par)
        elif kind == "ws":
            par = par if par == "nat" else float(par)
        assert c in cols or c in dist, c
        ent.append((lab_, c, kind, par))
    compute(out, d, lab, cols, dist, ent, procs, nq)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["e36", "e37", "val2"])
    ap.add_argument("out")
    ap.add_argument("--runs")
    ap.add_argument("--spec")
    ap.add_argument("--nq", type=int)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.mode == "e36":
        e36(a.out, a.procs, a.nq)
    elif a.mode == "e37":
        e37(a.out, a.runs, a.procs, a.nq)
    else:
        val2(a.out, a.spec, a.procs, a.nq)
