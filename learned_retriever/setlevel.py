"""Round 8 (E33/E34): set-level energy score of a ranking's top-k futures, on the val label pool.

Built from the explorer's runs/round8/explorer_diag/setes_diag.py.

For a query with realised future y (12-step cumulative path) and a set S of k pool candidates, ES(S) is the plain
energy score of the equal-weight law of their futures:  mean_i ||x_i - y|| - 1/(2k^2) sum_ij ||x_i - x_j||.
ES@k of a ranking uses its first k picks, k = 1..10.

Two views of the members: raw, and rescaled x_c * exp(ls_q - ls_c) with ls = ls_predvol (runs/round5/volfc).

References per query and view:
  Random  closed form  E[ES] = mean_i d(x_i, y) - (k-1)/(2k) * mean_{i != j} d(x_i, x_j)  (k distinct draws)
  Oracle  greedy pick that minimises ES(S + c, y); it knows y, so it is only a normaliser.
Scores:  nES@k = (Rand - M) / (Rand - Orc),   sES@k = (Rand - M) / max(rv_q, train p10 of rv).

Methods: every baseline of evaluate.py (same score definitions), the three priors, every learned run of
round0..round6 (each seed kept; tables average the per-query ES over seeds), Pool-herd (herd 10 out of the whole
pool, query-blind), and diversity variants of nine methods: herd 10 out of the top-N (only top-N members can be
picked) and MMR over the top-200. Plain rankings use a stable sort on the score (pool order breaks ties), like the
explorer's diag; evaluate.py breaks ties at random, which only matters for exact ties.

  python setlevel.py check <out_dir>            E33 checks (Random vs Monte Carlo, oracle vs 1-swap, diag rerun)
  python setlevel.py run <out_dir> [--nq N]     E34 per-query ES curves for every method, both views
Val only: the pool is labels.parquet filtered to query_split == 'val'.
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
P = HOME / "SI650_intraday_retrieval/data/processed"
R = HOME / "learned_retriever/runs"
B = HOME / "TS-RAG-repo/results_episode"
K = 10
KEY = ["query_id", "candidate_id"]
VIEWS = ("raw", "resc")
HERD_N = (20, 50, 100, 200)
MMR_LAM = (0.3, 0.5, 0.7, 0.9)
MMR_TOP = 200
DIV_BASES = ["BM25", "TS-RAG (price)", "Cross-RAG", "Vol-match", "PredVol-match", "r4_symctx_orglv [original]",
             "r6_std_law [original]", "r3_ples_symctx [original]", "r2_es_top10 [original]"]
PRIORS = ["Calm prior", "Flat-future prior", "Hub-shape prior"]


# ---------- metric pieces (one query, one view) ----------

def pool_mats(X, y):
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    dy = np.linalg.norm(X - y, axis=1)
    return D, dy


def es_curve(sel, dy, D):
    """ES@k of the first k entries of sel, k = 1..len(sel)."""
    sel = np.asarray(sel)
    Dk = D[np.ix_(sel, sel)]
    k = np.arange(1, len(sel) + 1)
    pair = 2 * np.cumsum(np.tril(Dk).sum(1))   # sum over the k x k block
    return np.cumsum(dy[sel]) / k - pair / (2 * k ** 2)


def es_set(sel, dy, D):
    sel = np.asarray(sel)
    k = len(sel)
    return dy[sel].mean() - D[np.ix_(sel, sel)].sum() / (2 * k * k)


def rand_curve(dy, D, kmax=K):
    n = len(dy)
    k = np.arange(1, kmax + 1)
    off = D.sum() / (n * (n - 1))    # diagonal is 0
    return dy.mean() - (k - 1) / (2 * k) * off


def oracle(dy, D, kmax=K):
    """Greedy: each step adds the candidate that gives the lowest ES of the set against y."""
    sel, A, Bs = [], 0.0, 0.0
    cross = np.zeros(len(dy))
    for m in range(kmax):
        v = (A + dy) / (m + 1) - (Bs + 2 * cross) / (2 * (m + 1) ** 2)
        v[sel] = np.inf
        c = int(np.argmin(v))
        sel.append(c)
        A += dy[c]
        Bs += 2 * cross[c]
        cross += D[:, c]
    return np.array(sel)


def herd(D, idx, kmax=K):
    """Energy-distance herding: pick kmax of the rows idx whose law is closest to the law of all of idx.
    Only rows in idx can be picked. Returns pool positions in pick order."""
    idx = np.asarray(idx)
    if len(idx) <= kmax:
        return idx[:kmax]
    Ds = D[np.ix_(idx, idx)]
    a = Ds.mean(1)
    sel, A, Bs = [], 0.0, 0.0
    cross = np.zeros(len(idx))
    for m in range(kmax):
        v = 2 * (A + a) / (m + 1) - (Bs + 2 * cross) / (m + 1) ** 2
        v[sel] = np.inf
        c = int(np.argmin(v))
        sel.append(c)
        A += a[c]
        Bs += 2 * cross[c]
        cross += Ds[:, c]
    return idx[np.array(sel)]


def diag_herd(D, target, kmax=K):
    """The explorer diag's herd: herds to the law of target but may pick any pool row. Only used to rerun the diag."""
    a = D[:, target].mean(1)
    sel, A, Bs = [], 0.0, 0.0
    cross = np.zeros(len(D))
    for m in range(kmax):
        v = 2 * (A + a) / (m + 1) - (Bs + 2 * cross) / ((m + 1) ** 2)
        v[sel] = np.inf
        c = int(np.argmin(v))
        sel.append(c)
        A += a[c]
        Bs += 2 * cross[c]
        cross += D[:, c]
    return np.array(sel)


def mmr(order, D, lam, med, top=MMR_TOP, kmax=K):
    """MMR over the top `top` of a ranking: argmax lam * r - (1 - lam) * max_s sim(c, s), with r the rank score
    (1 for the best, 0 for the last of the top) and sim = -d / med (med = median pool distance)."""
    idx = np.asarray(order[:top])
    n = len(idx)
    r = 1.0 - np.arange(n) / max(n - 1, 1)
    Ds = D[np.ix_(idx, idx)] / med
    best_sim = np.full(n, -np.inf)
    sel = []
    for m in range(kmax):
        v = lam * r if m == 0 else lam * r - (1 - lam) * best_sim
        v = v.copy()
        v[sel] = -np.inf
        c = int(np.argmax(v))
        sel.append(c)
        best_sim = np.maximum(best_sim, -Ds[:, c])
    return idx[np.array(sel)]


def swap_search(sel, dy, D):
    """1-swap local search from sel: swap a member for a non-member while ES of the k-set drops."""
    sel = list(sel)
    k = len(sel)
    n = len(dy)
    while True:
        S = np.array(sel)
        sdy = dy[S].sum()
        P = D[np.ix_(S, S)].sum()
        rowS = D[S][:, S].sum(1)          # (k,) sum of each member's distances to the set
        colS = D[:, S].sum(1)             # (n,) sum of each row's distances to the set
        # remove member i, add row j
        new_dy = sdy - dy[S][:, None] + dy[None, :]
        new_P = P - 2 * rowS[:, None] + 2 * (colS[None, :] - D[S, :])
        es = new_dy / k - new_P / (2 * k * k)
        es[:, S] = np.inf
        i, j = np.unravel_index(np.argmin(es), es.shape)
        if es[i, j] < sdy / k - P / (2 * k * k) - 1e-15:
            sel[i] = int(j)
        else:
            return np.array(sel)


# ---------- data ----------

def load_base(split="val"):
    """Pool pairs of one query split plus the arrays every part needs."""
    ep = pd.read_parquet(P / "episodes/q12_h12/episodes.parquet",
                         columns=["episode_id", "row", "split", "session_date"]).sort_values("row")
    assert (ep.row.to_numpy() == np.arange(len(ep))).all()
    row = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
    Y = pd.read_parquet(P / "episodes/q12_h12/targets.parquet").filter(like="fut_cum_ret_h").to_numpy(np.float64)
    raw = np.load(P / "episodes/q12_h12/features_raw.npy", mmap_mode="r")
    rv = np.sqrt((np.asarray(raw[:, :, 0], dtype=np.float64) ** 2).sum(1))
    train = (ep.split == "train").to_numpy()
    vf = pd.read_parquet(R / "round5/volfc/volfc.parquet", columns=["row", "ls_predvol"]).sort_values("row")
    assert (vf.row.to_numpy() == np.arange(len(ep))).all()
    ls = vf.ls_predvol.to_numpy()
    lab = pd.read_parquet(P / "labels/q12_h12/labels.parquet", columns=KEY + ["query_split"])
    lab = lab[lab.query_split == split].reset_index(drop=True)
    lab["qr"] = row[lab.query_id].to_numpy()
    lab["cr"] = row[lab.candidate_id].to_numpy()
    return dict(ep=ep, row=row, Y=Y, raw=raw, rv=rv, train=train, ls=ls, lab=lab,
                edges=np.quantile(rv[train], [.25, .5, .75]), floor=float(np.quantile(rv[train], .10)))


def baseline_scores(d):
    """evaluate.py's baselines and priors on the pool rows (same definitions)."""
    from retrieval_metrics import cross_rag_vectors, predvol_prediction
    lab, Y, rv, train = d["lab"], d["Y"], d["rv"], d["train"]
    qr, cr = lab.qr.to_numpy(), lab.cr.to_numpy()
    S = {}
    for f in ("scores_tsrag.parquet", "scores_bm25.parquet"):
        s = pd.read_parquet(B / f)
        for c in [x for x in s.columns if x not in KEY]:
            if c in ("BM25", "TS-RAG (price)"):
                S[c] = lab[KEY].merge(s[KEY + [c]], on=KEY, how="left")[c].to_numpy(np.float64)
    lrv = np.log(rv + 1e-12)
    S["Vol-match"] = -np.abs(lrv[qr] - lrv[cr])
    rms = np.sqrt((Y ** 2).mean(1))
    U = np.where(rms[:, None] > 0, Y / np.where(rms > 0, rms, 1)[:, None], 0.0)
    ubar = U[train].mean(0)
    S["Calm prior"] = -rv[cr]
    S["Flat-future prior"] = -rms[cr]
    S["Hub-shape prior"] = U[cr] @ ubar
    W = cross_rag_vectors(d["raw"][:, :, 0])
    S["Cross-RAG"] = (W[qr] * W[cr]).sum(1)
    del W
    pred, lrms = predvol_prediction(P / "episodes/q12_h12", train, rv, rms)
    S["PredVol-match"] = -np.abs(lrms[cr] - pred[qr])
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    return S


def learned_scores(lab, rounds=range(7)):
    """Every round0..round6 run with a val scores.parquet: {'name [labels]': {seed: scores}}."""
    out = {}
    for r in rounds:
        for p in sorted((R / f"round{r}").iterdir()):
            if not (p / "scores.parquet").exists() or not (p / "run.json").exists():
                continue
            meta = json.loads((p / "run.json").read_text())
            name = meta.get("name") or meta["args"]["exp"]
            labels = meta.get("labels") or meta["args"]["labels"]
            seed = meta.get("seed", meta["args"].get("seed"))
            s = lab[KEY].merge(pd.read_parquet(p / "scores.parquet"), on=KEY, how="left")["score"].to_numpy()
            assert np.isfinite(s).all(), p
            out.setdefault(f"{name} [{labels}]", {})[int(seed)] = s.astype(np.float64)
    return out


# ---------- E34: per-query curves ----------

G = {}


def build_entries(base, learned):
    """Every (label, score key, kind, param). label is what the tables show; seeds keep their own entry."""
    cols, ent = {}, []
    for k, v in base.items():
        cols[k] = v
    for m, seeds in learned.items():
        for s, v in seeds.items():
            cols[f"{m} s{s}"] = v
    for c in cols:
        ent.append((c, c, "top", None))
    for m in DIV_BASES:
        keys = [m] if m in base else [f"{m} s{s}" for s in sorted(learned[m])]
        for c in keys:
            suf = c[len(m):]
            for n in HERD_N:
                ent.append((f"{m} +herd{n}{suf}", c, "herd", n))
            for lam in MMR_LAM:
                ent.append((f"{m} +mmr{lam}{suf}", c, "mmr", lam))
    return cols, ent


def one_query(qi):
    g = G
    ix = g["groups"][qi]
    qr = g["qr"][ix[0]]
    cr = g["cr"][ix]
    y = g["Y"][qr]
    n_ent = len(g["ent"])
    es = np.empty((n_ent + 1, 2, K))           # last slot: Pool-herd
    sel = np.empty((n_ent + 1, 2, K), np.int16)
    rnd = np.empty((2, K))
    orc = np.empty((2, K))
    orders = {c: np.argsort(-g["cols"][c][ix], kind="stable") for c in g["cols"]}
    for v, view in enumerate(VIEWS):
        X = g["Y"][cr] if view == "raw" else g["Y"][cr] * np.exp(g["ls"][qr] - g["ls"][cr])[:, None]
        D, dy = pool_mats(X, y)
        med = np.median(D[np.triu_indices(len(D), 1)])
        rnd[v] = rand_curve(dy, D)
        orc[v] = es_curve(oracle(dy, D), dy, D)
        for e, (_, c, kind, par) in enumerate(g["ent"]):
            o = orders[c]
            if kind == "top":
                s = o[:K]
            elif kind == "herd":
                s = herd(D, o[:par])
            else:
                s = mmr(o, D, par, med)
            sel[e, v] = s
            es[e, v] = es_curve(s, dy, D)
        s = herd(D, np.arange(len(D)))
        sel[-1, v] = s
        es[-1, v] = es_curve(s, dy, D)
    return es, sel, rnd, orc


def run(out, nq=None, procs=4):
    t0 = time.time()
    d = load_base("val")
    lab = d["lab"]
    base = baseline_scores(d)
    learned = learned_scores(lab)
    cols, ent = build_entries(base, learned)
    print(f"loaded {time.time() - t0:.0f}s: {len(base)} baselines, {len(learned)} learned configs, {len(ent)} entries",
          flush=True)
    groups = list(lab.groupby("query_id", sort=False).indices.values())
    qids = lab.query_id.unique()
    if nq:
        groups, qids = groups[:nq], qids[:nq]
    G.update(groups=groups, qr=lab.qr.to_numpy(), cr=lab.cr.to_numpy(), Y=d["Y"], ls=d["ls"], cols=cols, ent=ent)
    with Pool(procs) as pool:
        res = pool.map(one_query, range(len(groups)), chunksize=10)
    es = np.stack([r[0] for r in res], 1)      # (entries+1, nq, 2, K)
    sel = np.stack([r[1] for r in res], 1)
    rnd = np.stack([r[2] for r in res])        # (nq, 2, K)
    orc = np.stack([r[3] for r in res])
    print(f"curves {time.time() - t0:.0f}s", flush=True)
    labels = [e[0] for e in ent] + ["Pool-herd (query-blind)"]
    qrow = d["row"][qids].to_numpy()
    meta = pd.DataFrame({"query_id": qids, "rv": d["rv"][qrow], "session_date": d["ep"].session_date.to_numpy()[qrow].astype(str),
                         "Q": np.searchsorted(d["edges"], d["rv"][qrow], side="right") + 1})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out / "queries.parquet", index=False)
    np.savez_compressed(out / "curves.npz", es=es.astype(np.float64), sel=sel, rnd=rnd, orc=orc)
    (out / "entries.json").write_text(json.dumps({"labels": labels, "entries": [list(map(str, e)) for e in ent],
                                                  "floor": d["floor"], "views": VIEWS}, indent=1))
    # long per-query table (seeds kept; method names end in sN for learned runs)
    nq_, nv = es.shape[1], 2
    long = pd.DataFrame({
        "query_id": np.tile(np.repeat(qids, nv * K), len(labels)),
        "view": np.tile(np.repeat(np.array(VIEWS), K), len(labels) * nq_),
        "method": np.repeat(labels, nq_ * nv * K),
        "k": np.tile(np.arange(1, K + 1), len(labels) * nq_ * nv),
        "es": es.reshape(-1),
        "rand": np.tile(rnd.reshape(-1), len(labels)),
        "orc": np.tile(orc.reshape(-1), len(labels)),
    }).merge(meta[["query_id", "Q", "session_date"]], on="query_id")
    long.to_parquet(out / "per_query.parquet", index=False)
    print(f"done {time.time() - t0:.0f}s, min oracle gap {(rnd - orc).min():.2e}", flush=True)


# ---------- E33 checks ----------

def check(out, n_mc=20, n_swap=100):
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_base("val")
    lab, Y, ls, rv = d["lab"], d["Y"], d["ls"], d["rv"]
    groups = list(lab.groupby("query_id", sort=False).indices.values())
    qids = lab.query_id.unique()
    rng = np.random.default_rng(33)
    rep = {}

    def mats(qi, view):
        ix = groups[qi]
        qr, cr = lab.qr[ix[0]], lab.cr.to_numpy()[ix]
        X = Y[cr] if view == "raw" else Y[cr] * np.exp(ls[qr] - ls[cr])[:, None]
        return pool_mats(X, Y[qr])

    # 1. closed-form Random vs Monte Carlo
    errs = []
    for qi in range(n_mc):
        for view in VIEWS:
            D, dy = mats(qi, view)
            mc = np.mean([es_curve(rng.choice(len(dy), K, replace=False), dy, D) for _ in range(2000)], 0)
            errs.append(np.abs(mc / rand_curve(dy, D) - 1))
    errs = np.array(errs)
    rep["random_mc_max_rel_err"] = float(errs.max())
    rep["random_mc_mean_rel_err"] = float(errs.mean())
    print("random vs MC: max rel err", errs.max(), flush=True)

    # 2. greedy oracle vs greedy + 1-swap
    gaps, gaps_es = [], []
    for qi in range(n_swap):
        for view in VIEWS:
            D, dy = mats(qi, view)
            g = oracle(dy, D)
            ls_ = swap_search(g, dy, D)
            eg, el, er = es_set(g, dy, D), es_set(ls_, dy, D), rand_curve(dy, D)[-1]
            gaps.append((eg - el) / (er - el))
            gaps_es.append((eg - el) / el)
    rep["oracle_swap_gap_of_rand_minus_orc_mean"] = float(np.mean(gaps))
    rep["oracle_swap_gap_of_rand_minus_orc_max"] = float(np.max(gaps))
    rep["oracle_swap_gap_rel_es_mean"] = float(np.mean(gaps_es))
    rep["oracle_swap_share_improved"] = float(np.mean(np.array(gaps) > 1e-12))
    print("oracle vs 1-swap:", {k: v for k, v in rep.items() if "oracle" in k}, flush=True)

    # 3. rerun the explorer's diag methods and compare with its csv
    base = baseline_scores(d)
    S = {k: base[k] for k in ("Flat-future prior", "Calm prior", "Hub-shape prior", "Vol-match", "BM25", "TS-RAG (price)")}
    Ylab = Y
    lstep = np.log(np.sqrt((np.diff(np.concatenate([np.zeros((len(lab), 1)), Ylab[lab.cr]], 1), axis=1) ** 2).mean(1)) + 1e-7)
    S["PredVol(volfc)-match"] = -np.abs(lstep - ls[lab.qr])
    lr = learned_scores(lab, rounds=[1, 4, 6])
    S["r4_symctx_orglv s0"] = lr["r4_symctx_orglv [original]"][0]
    S["r1_prior[orig] s0"] = lr["r1_prior [original]"][0]
    S["r1_prior[sf] s0"] = lr["r1_prior [scalefree]"][0]
    S["r6_std_law s0"] = lr["r6_std_law [original]"][0]
    rows = []
    for qi, q in enumerate(qids):
        ix = groups[qi]
        for view in VIEWS:
            D, dy = mats(qi, view)
            res = {"Random": rand_curve(dy, D), "Oracle": es_curve(oracle(dy, D), dy, D),
                   "Pool-herd (query-blind)": es_curve(herd(D, np.arange(len(D))), dy, D)}
            for name, s in S.items():
                o = np.argsort(-s[ix], kind="stable")
                res[name] = es_curve(o[:K], dy, D)
                if name in ("BM25", "Vol-match", "PredVol(volfc)-match", "r4_symctx_orglv s0"):
                    res[name + " +herd50"] = es_curve(diag_herd(D, o[:50]), dy, D)
                    res[name + " +herd50 (in top-50)"] = es_curve(herd(D, o[:50]), dy, D)
            for name, c in res.items():
                for kk in (1, 5, 10):
                    rows.append((q, view, name, kk, c[kk - 1]))
    mine = pd.DataFrame(rows, columns=["query_id", "view", "method", "k", "es_new"])
    diag = pd.read_csv(R / "round8/explorer_diag/setes_diag.csv", usecols=["query_id", "view", "method", "k", "es"])
    m = diag.merge(mine, on=["query_id", "view", "method", "k"], how="left")
    assert m.es_new.notna().all()
    rep["diag_rows_compared"] = int(len(m))
    rep["diag_max_abs_diff"] = float((m.es - m.es_new).abs().max())
    print("diag rerun: rows", len(m), "max abs diff", rep["diag_max_abs_diff"], flush=True)
    # what the in-top-50 herd changes (the diag's herd could pick from the whole pool)
    t = mine[mine.k == 10].merge(mine[(mine.k == 10) & (mine.method == "Random")][["query_id", "view", "es_new"]]
                                 .rename(columns={"es_new": "r"}), on=["query_id", "view"])
    t = t.merge(mine[(mine.k == 10) & (mine.method == "Oracle")][["query_id", "view", "es_new"]]
                .rename(columns={"es_new": "o"}), on=["query_id", "view"])
    t["nES"] = (t.r - t.es_new) / (t.r - t.o)
    tab = t.groupby(["view", "method"]).nES.mean().unstack(0).round(4)
    (out / "diag_rerun_nes10.csv").write_text(tab.to_csv())
    print(tab.to_string(), flush=True)
    rep["seconds"] = time.time() - t0
    (out / "checks.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "run"])
    ap.add_argument("out")
    ap.add_argument("--nq", type=int)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "check":
        check(a.out)
    else:
        run(a.out, a.nq, a.procs)
