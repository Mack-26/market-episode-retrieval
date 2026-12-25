"""Round 6: shared pieces for law_eval.py (E25), stack_eval.py (E26) and weighted_eval.py (E27).

The E11 pool set-up is the same as hybrid_eval.py / forecast_eval.py:
  queries   the 8,000 val queries of runs/round3/es_pool_val, sorted by query id; 500 candidates each
  top-N     the N best-scored candidates, ties broken by default_rng(650 + position of the query) (first permutation)
  A / B     default_rng(655).permutation of the sorted ids, first half = A (tuning), second half = B (report)
  Q4        observed rv >= 0.00618 (train edge)
  sigma     exp(ls_<model>) from runs/round5/volfc/volfc.parquet (train rows out-of-fold, other rows full-train fit)

Scoring a law (the round-6 protocol). A law is a set of M member paths x_1..x_M (n, M, H) with weights w (default
1/M). With a spread factor s, members become m + s (x_i - m), where m is the weighted mean (center="mean") or 0
(center="zero", used for the zero-mean parametric laws, where s is then the usual scale c).
  plain ES    sum_i w_i ||x_i - y|| - 1/2 sum_ij w_i w_j ||x_i - x_j||      (the energy score of the law itself)
  plain CRPS  the same per horizon with |.|, averaged over the 12 horizons
  cov80       y_h12 inside the law's own weighted 10% / 90% quantiles of x_h12 (target 0.80)
  lrr         log(sum_i w_i step rms(x_i) + 1e-7) - log(step rms(y) + 1e-7)
Skill is 1 - mean score / mean score of Clim-1000 (1,000 random train futures, rng 650, the same for every query).
The spread terms scale with s (and with a per-query multiplier), so they are computed once per law.
"""
from pathlib import Path

import numpy as np
import pandas as pd

H = 12
SEED = 650
Q4_EDGE = 0.00618
S_GRID = np.round(np.arange(0.70, 1.501, 0.05), 2)


class E11:
    def __init__(self, si650_root, pool_dir, volfc_dir, max_queries=0, extra_vol=None, split="val"):
        ep_dir = Path(si650_root).expanduser() / "data/processed/episodes/q12_h12"
        ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split", "session_date"])
        ep = ep.sort_values("row").reset_index(drop=True)
        assert (ep.row.to_numpy() == np.arange(len(ep))).all()
        self.n = len(ep)
        self.train = (ep.split == "train").to_numpy()
        self.sess = ep.session_date.astype(str).to_numpy()
        self.row_of = pd.Series(ep.row.to_numpy(), index=ep.episode_id)
        tgt = pd.read_parquet(ep_dir / "targets.parquet")
        assert (tgt.episode_id.to_numpy() == ep.episode_id.to_numpy()).all()
        self.y = tgt.filter(like="fut_cum_ret_h").to_numpy(np.float64)
        del tgt
        ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")
        self.rv = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))
        vf = pd.read_parquet(Path(volfc_dir).expanduser() / "volfc.parquet")
        assert (vf.row.to_numpy() == np.arange(self.n)).all()
        self.ls = {c[3:]: vf[c].to_numpy(np.float64) for c in vf.columns if c.startswith("ls_")}
        del vf
        if extra_vol:
            # round 7: extra vol columns (e.g. ls_predvol_ol) from another parquet with the same rows
            xv = pd.read_parquet(Path(extra_vol).expanduser())
            assert (xv.row.to_numpy() == np.arange(self.n)).all()
            self.ls.update({c[3:]: xv[c].to_numpy(np.float64) for c in xv.columns if c.startswith("ls_")})
            del xv
        self.pool_dir = Path(pool_dir).expanduser()
        lab = pd.read_parquet(self.pool_dir / "labels/q12_h12/labels.parquet",
                              columns=["query_id", "candidate_id", "query_split"])
        assert (lab.query_split == split).all()
        lab = lab.drop(columns="query_split").sort_values("query_id", kind="stable").reset_index(drop=True)
        k = int(lab.groupby("query_id").size().iloc[0])
        all_ids = lab.query_id.to_numpy()[::k]
        perm = np.random.default_rng(655).permutation(len(all_ids))
        isA_all = np.zeros(len(all_ids), bool)
        isA_all[perm[:len(all_ids) // 2]] = True
        if max_queries:
            lab = lab[lab.query_id.isin(all_ids[:max_queries])].reset_index(drop=True)
        self.lab, self.k = lab, k
        self.nq = len(lab) // k
        self.qids = lab.query_id.to_numpy()[::k]
        pos = pd.Series(np.arange(len(all_ids)), index=all_ids)[self.qids].to_numpy()
        self.isA = isA_all[pos]
        self.Q = self.row_of[self.qids].to_numpy()
        self.C = self.row_of[lab.candidate_id].to_numpy().reshape(self.nq, k)
        self.yQ = self.y[self.Q]
        self.q4 = self.rv[self.Q] >= Q4_EDGE
        self.day = self.sess[self.Q]
        self.tie = np.stack([np.random.default_rng(SEED + int(p)).permutation(k) for p in pos])

    def sig(self, model):
        return np.exp(self.ls[model])

    def topn_rows(self, score_mat, N):
        return np.take_along_axis(self.C, np.lexsort((self.tie, -score_mat), axis=-1)[:, :N], 1)

    def topn_pos(self, score_mat, N):
        """Positions (into the 500 candidates) of the top-N, in score order."""
        return np.lexsort((self.tie, -score_mat), axis=-1)[:, :N]

    def score_matrix(self, x, runs_dirs=(), score_file="scores_esval.parquet", baselines_dir=None):
        """{seed: (nq, k) score matrix} for a learned model "name [labels]", BM25 or Vol-match."""
        lab = self.lab[["query_id", "candidate_id"]]
        if x == "BM25":
            b = pd.read_parquet(Path(baselines_dir).expanduser() / "scores_bm25.parquet")
            b = lab.merge(b, on=["query_id", "candidate_id"], how="left", validate="1:1")
            assert b.BM25.notna().all()
            return {0: b.BM25.to_numpy().reshape(self.nq, self.k)}
        if x == "Vol-match":
            lrv = np.log(self.rv + 1e-12)
            return {0: -np.abs(lrv[self.Q][:, None] - lrv[self.C])}
        import json
        mats = {}
        for d in runs_dirs:
            for p in sorted(Path(d).expanduser().iterdir()):
                if not (p / score_file).exists() or not (p / "run.json").exists():
                    continue
                meta = json.loads((p / "run.json").read_text())
                if f"{meta['name']} [{meta['labels']}]" != x:
                    continue
                s = pd.read_parquet(p / score_file)
                s = lab.merge(s, on=["query_id", "candidate_id"], how="left", validate="1:1")
                assert s.score.notna().all(), p
                mats[int(meta["seed"])] = s.score.to_numpy().reshape(self.nq, self.k)
        assert mats, f"no runs found for {x}"
        return mats

    def fhs_rows(self, N=500):
        """The FHS control: random train episodes (rng 710, as hybrid_eval and the explorer's diagnostic)."""
        return np.random.default_rng(710).choice(np.flatnonzero(self.train), (self.nq, N))[:, :N]

    def clim_law(self):
        return self.y[np.random.default_rng(SEED).choice(np.flatnonzero(self.train), 1000, replace=False)]


def _wq(xs, ws, p):
    """Weighted quantile along axis 1 of sorted values xs with weights ws (rows sum to 1): linear in the
    midpoint cumulative weights, which gives numpy's 'hazen' rule for equal weights."""
    cw = np.cumsum(ws, 1) - ws / 2
    out = np.empty(len(xs))
    for i in range(len(xs)):
        out[i] = np.interp(p, cw[i], xs[i])
    return out


def law_spread(X, w=None, chunk_elems=4e7):
    """Spread terms of a law at s = 1: sp = 1/2 sum_ij w_i w_j ||x_i - x_j||, csp = the same per horizon with |.|,
    averaged over horizons. X (n, M, H)."""
    n, M, _ = X.shape
    sp, csp = np.empty(n), np.empty(n)
    ch = max(1, int(chunk_elems // (M * M)))
    for s0 in range(0, n, ch):
        Xi = np.asarray(X[s0:s0 + ch], dtype=np.float64)
        wi = np.full(Xi.shape[:2], 1.0 / M) if w is None else np.asarray(w[s0:s0 + ch], dtype=np.float64)
        sq = (Xi ** 2).sum(-1)
        D2 = sq[:, :, None] + sq[:, None, :] - 2 * np.matmul(Xi, Xi.transpose(0, 2, 1))
        D = np.sqrt(np.clip(D2, 0, None))
        sp[s0:s0 + ch] = 0.5 * np.einsum("ni,nij,nj->n", wi, D, wi)
        del D2, D
        o = np.argsort(Xi, axis=1)
        xs = np.take_along_axis(Xi, o, 1)
        ws = np.take_along_axis(np.broadcast_to(wi[:, :, None], Xi.shape), o, 1)
        Cc = np.cumsum(ws, 1)
        csp[s0:s0 + ch] = (ws * xs * (2 * Cc - ws - 1)).sum(1).mean(1)
    return sp, csp


def law_terms(X, y, S, w=None, center="mean", mult=None, spread=None, chunk=250):
    """Per-query plain ES / CRPS / cov80 / lrr of the law X (optionally times a per-query multiplier `mult`)
    for every spread factor in S. Returns {metric: (len(S), n) float32}."""
    n, M, _ = X.shape
    if spread is None:
        spread = law_spread(X, w)
    sp, csp = spread
    mlt = np.ones(n) if mult is None else np.asarray(mult, dtype=np.float64)
    out = {m: np.empty((len(S), n), np.float32) for m in ("es", "crps", "cov80", "lrr")}
    ystep = np.diff(np.concatenate([np.zeros((n, 1)), y], 1), axis=1)
    lr_y = np.log(np.sqrt((ystep ** 2).mean(1)) + 1e-7)
    for s0 in range(0, n, chunk):
        e = min(n, s0 + chunk)
        Xi = np.asarray(X[s0:e], dtype=np.float64) * mlt[s0:e, None, None]
        wi = np.full(Xi.shape[:2], 1.0 / M) if w is None else np.asarray(w[s0:e], dtype=np.float64)
        m = (wi[:, :, None] * Xi).sum(1, keepdims=True) if center == "mean" else np.zeros((e - s0, 1, H))
        D = Xi - m
        yy = y[s0:e]
        o = np.argsort(Xi[:, :, -1], 1)
        x12 = np.take_along_axis(Xi[:, :, -1], o, 1)
        w12 = np.take_along_axis(wi, o, 1)
        q10, q90 = _wq(x12, w12, 0.1), _wq(x12, w12, 0.9)
        m12 = m[:, 0, -1]
        Dstep = np.diff(np.concatenate([np.zeros(D.shape[:2] + (1,)), D], -1), axis=-1)
        mstep = np.diff(np.concatenate([np.zeros((e - s0, 1, 1)), m], -1), axis=-1)
        for j, s in enumerate(S):
            Xs = m + s * D
            dif = Xs - yy[:, None, :]
            out["es"][j, s0:e] = (wi * np.linalg.norm(dif, axis=-1)).sum(1) - s * sp[s0:e] * mlt[s0:e]
            out["crps"][j, s0:e] = (wi[:, :, None] * np.abs(dif)).sum(1).mean(1) - s * csp[s0:e] * mlt[s0:e]
            lo, hi = m12 + s * (q10 - m12), m12 + s * (q90 - m12)
            out["cov80"][j, s0:e] = (yy[:, -1] >= lo) & (yy[:, -1] <= hi)
            srms = np.sqrt(((mstep + s * Dstep) ** 2).mean(-1))
            out["lrr"][j, s0:e] = np.log((wi * srms).sum(1) + 1e-7) - lr_y[s0:e]
    return out


def small_terms(X10, y, S, center="mean"):
    """The secondary 10-member product (already herded): plain ES and plain CRPS for every s."""
    r = law_terms(X10, y, S, center=center)
    return {"es_h10": r["es"], "crps_h10": r["crps"]}


def skill(score, clim, mask):
    return 1 - float(np.mean(score[mask])) / float(np.mean(clim[mask]))


def clim_scores(E):
    """Per-query plain ES and plain CRPS of Clim-1000 (s = 1)."""
    cl = E.clim_law()[None]
    sp, csp = law_spread(cl)
    X = np.broadcast_to(cl, (E.nq,) + cl.shape[1:])
    r = law_terms(X, E.yQ, [1.0], center="mean", spread=(np.full(E.nq, sp[0]), np.full(E.nq, csp[0])))
    return r["es"][0].astype(np.float64), r["crps"][0].astype(np.float64)


def unit_law(E, dist, shape, M=1000, seed=760, tod=None):
    """Unit-scale parametric paths (n, M, H) of law_eval's families (gauss, t<df>, mix<tau>), drawn like law_eval
    when seed = 760 and M = 1000. Multiply by c * sigma_q to get the law."""
    nq = E.nq
    Z0 = np.random.default_rng(seed).standard_normal((nq, M, H)).astype(np.float32)
    if dist == "gauss":
        base = Z0
    elif dist.startswith("t"):
        df = int(dist[1:])
        base = Z0 * np.sqrt((df - 2) / np.random.default_rng(seed + 1 + df).chisquare(df, (nq, M, H)).astype(np.float32))
    else:
        tau = float(dist[3:])
        e = np.random.default_rng(seed + 2).standard_normal((nq, M, 1)).astype(np.float32)
        base = Z0 * np.exp(tau * e - tau ** 2)
    w = np.ones((nq, H), np.float32) if shape == "flat" else tod.astype(np.float32)
    return np.cumsum(base * w[:, None, :], -1)


def parse_cfg(cfg):
    """'t4 x predvol (tod)' -> ('t4', 'predvol', 'tod')."""
    dist, rest = cfg.split(" x ")
    model, shape = rest.split(" (")
    return dist, model, shape.rstrip(")")


def fast_herd(Xn, K=10, chunk=100):
    """retrieval_metrics.herd_select with the pairwise distances from the Gram matrix instead of an (n, N, N, H)
    difference array (much faster at N = 500); the greedy steps are the same."""
    n, N, _ = Xn.shape
    if N <= K:
        return np.tile(np.arange(min(N, K)), (n, 1))
    out = np.empty((n, K), dtype=np.int64)
    for s0 in range(0, n, chunk):
        Xi = np.asarray(Xn[s0:s0 + chunk], dtype=np.float64)
        sq = (Xi ** 2).sum(-1)
        D = np.sqrt(np.clip(sq[:, :, None] + sq[:, None, :] - 2 * np.matmul(Xi, Xi.transpose(0, 2, 1)), 0, None))
        m = len(Xi)
        a = D.mean(2)
        sel = np.zeros((m, K), dtype=np.int64)
        inS = np.zeros((m, N), bool)
        sumD_S = np.zeros((m, N))
        sa, sdd = np.zeros(m), np.zeros(m)
        ar = np.arange(m)
        for k in range(K):
            cand = (2 * (sa[:, None] + a) / (k + 1)) - (sdd[:, None] + 2 * sumD_S) / (k + 1) ** 2
            cand[inS] = np.inf
            j = cand.argmin(1)
            sel[:, k] = j
            inS[ar, j] = True
            sa += a[ar, j]
            sdd += 2 * sumD_S[ar, j]
            sumD_S += D[ar, j]
        out[s0:s0 + chunk] = sel
    return out


def step_rms_paths(paths):
    """RMS of the 5-minute steps of cumulative paths (..., H) -> (...)."""
    z = np.zeros(paths.shape[:-1] + (1,))
    return np.sqrt((np.diff(np.concatenate([z, paths], -1), axis=-1) ** 2).mean(-1))


def bar_perquery(e25_dir, cell):
    """Per-query plain ES / CRPS (at the A-tuned s) of the E25 law bar for one cell ('es all', 'es Q4', ...),
    plus its config and s."""
    import json
    e25_dir = Path(e25_dir).expanduser()
    bar = json.loads((e25_dir / "bar_law.json").read_text())
    cfg, s = bar[cell]["config"], bar[cell]["s"]
    z = np.load(e25_dir / f"law_param_{parse_cfg(cfg)[0]}.npz", allow_pickle=True)
    j = int(np.argmin(np.abs(S_GRID - s)))
    return {"es": z[f"{cfg}|es"][j].astype(np.float64), "crps": z[f"{cfg}|crps"][j].astype(np.float64),
            "config": cfg, "s": s}


def wquant_sorted(xs, ws, p):
    """Vectorised weighted quantile (rows of sorted values xs with weights ws summing to 1), interpolated linearly
    in the midpoint cumulative weights, clamped at the ends (as np.interp)."""
    cw = np.cumsum(ws, 1) - ws / 2
    M = xs.shape[1]
    k = np.clip((cw < p).sum(1), 1, M - 1)
    r = np.arange(len(xs))
    c0, c1 = cw[r, k - 1], cw[r, k]
    x0, x1 = xs[r, k - 1], xs[r, k]
    f = np.clip((p - c0) / np.where(c1 > c0, c1 - c0, 1), 0, 1)
    return x0 + f * (x1 - x0)


def mix_cross_abs(R, wr, Gs, Gcum):
    """Round 7 (copied from weighted_eval.cross_abs): mean over h of sum_i w_i mean_j |R_ih - G_jh|, with Gs (n, M, H)
    sorted along M and Gcum its cumulative sums."""
    n, N, _ = R.shape
    M = Gs.shape[1]
    tot = np.zeros(n)
    off = 10.0 * np.arange(n)[:, None]
    for h in range(H):
        g = Gs[:, :, h] + off
        r = R[:, :, h] + off
        k = np.searchsorted(g.ravel(), r.ravel()).reshape(n, N) - (np.arange(n) * M)[:, None]
        k = np.clip(k, 0, M)
        cs = np.concatenate([np.zeros((n, 1)), Gcum[:, :, h]], 1)
        below = np.take_along_axis(cs, k, 1)
        total = cs[:, -1:]
        rr = R[:, :, h]
        s = rr * k - below + (total - below) - rr * (M - k)
        tot += (wr * s).sum(1) / M
    return tot / H


def mix_cross_norm(R, wr, G, chunk=100):
    """Round 7 (copied from weighted_eval.cross_norm): sum_i w_i mean_j ||R_i - G_j||."""
    n = len(R)
    out_ = np.empty(n)
    for s0 in range(0, n, chunk):
        Ri, Gi = R[s0:s0 + chunk], G[s0:s0 + chunk]
        D2 = (Ri ** 2).sum(-1)[:, :, None] + (Gi ** 2).sum(-1)[:, None, :] - 2 * np.matmul(Ri, Gi.transpose(0, 2, 1))
        out_[s0:s0 + chunk] = (wr[s0:s0 + chunk] * np.sqrt(np.clip(D2, 0, None)).mean(2)).sum(1)
    return out_
