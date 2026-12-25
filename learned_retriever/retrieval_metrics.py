"""Shared pieces for evaluate.py, forecast_eval.py and fusion.py (round 2).

Extra baselines:
  Cross-RAG      cumulative sum of the observed returns (features_raw channel 0), each window min-max scaled
                 to [0, 1] (0 when flat), L2-normalised, cosine between query and candidate. Same recipe as
                 ~/TS-RAG-repo/crossrag_baseline/baseline_crossrag.py, rewritten here so that file stays as is.
  PredVol-match  ridge (lambda 10) fitted on all train episodes, from scaled obs (60) + z-scored ctx (18) +
                 a log-vol state (log rv, log rv_since_open, log rv_prev_day, log spy_rv, tod/390; standardised
                 on train, tod halved, as in the explorer's diag4) + intercept, to log(rms(y) + 1e-7).
                 A candidate's score is -|log(rms(y_c) + 1e-7) - pred_q|. Only decision-time inputs on the
                 query side; the candidate's own future is known (future_end <= query obs_end).

Ensemble metrics for a query's top-K futures x_1..x_K against its realised path y (raw y_h01..h12):
  es     energy score  mean_i ||x_i - y|| - 1/(2K^2) sum_ij ||x_i - x_j||
  es_fair  the fair (unbiased) energy score, spread term over 2K(K-1) instead of 2K^2 (round 4)
  crps   fair CRPS per horizon, mean_i |x_ih - y_h| - 1/(2K(K-1)) sum_{i!=j} |x_ih - x_jh|, averaged over h
  plain_crps  (round 6) the same with 1/(2K^2): the CRPS of the K-member empirical law itself
  cov80  1 if y_h12 is inside the 10%..90% quantiles of the x_ih12 (numpy linear interpolation). For K = 10
         a perfectly calibrated ensemble covers 0.663 of the time, not 0.8 (round-3 review, simulated).
  cov_minmax  1 if y_h12 is inside [min, max] of the x_ih12; calibrated target (K-1)/(K+1) = 0.818 for K = 10.

Round 4: herd_select picks K members out of a query's top-N retrieved futures by energy-distance herding
(greedy: each step adds the member that makes the empirical law of the picked set closest, in energy
distance, to the law of all N). Copied from the explorer's runs/round4/explorer_diag/herd2.py, run in
chunks of queries so N = 100 does not need ~8 GB at once.
"""
import numpy as np
import pandas as pd

CLIM_SEED = 650
COV80_TARGET = 0.663     # K = 10, linear-interpolated 10%/90% quantiles
COVMM_TARGET = 0.818     # K = 10, [min, max]


def cross_rag_vectors(ret0):
    """ret0: (N, 12) observed 5-min returns -> (N, 12) unit vectors of the min-max scaled cumulative path."""
    cum = np.cumsum(np.asarray(ret0, dtype=np.float64), axis=1)
    lo, hi = cum.min(1, keepdims=True), cum.max(1, keepdims=True)
    span = hi - lo
    mm = np.where(span > 0, (cum - lo) / np.where(span > 0, span, 1), 0.0)
    n = np.linalg.norm(mm, axis=1, keepdims=True)
    return mm / np.where(n > 0, n, 1)


def predvol_prediction(ep_dir, train, rv, rms):
    """Ridge forecast of log future rms for every episode, fitted on train episodes only."""
    ctx = pd.read_parquet(ep_dir / "context_features.parquet").sort_values("row")
    assert (ctx.row.to_numpy() == np.arange(len(rv))).all()
    C = np.nan_to_num(ctx.drop(columns=["row"]).to_numpy(np.float64))
    Cz = np.clip((C - C[train].mean(0)) / (C[train].std(0) + 1e-12), -10, 10)
    Xs = np.load(ep_dir / "features_scaled.npy").reshape(len(rv), -1).astype(np.float64)
    Xs = np.clip(np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0), -10, 10)
    lg = lambda v: np.log(np.nan_to_num(v) + 1e-5)
    V = np.stack([lg(rv), lg(ctx.rv_since_open.to_numpy()), lg(ctx.rv_prev_day.to_numpy()),
                  lg(ctx.spy_rv.to_numpy()), ctx.tod_min.to_numpy() / 390.0], 1)
    V = (V - V[train].mean(0)) / V[train].std(0)
    V[:, 4] *= 0.5
    F = np.concatenate([Xs, Cz, V, np.ones((len(rv), 1))], 1)
    del Xs, C, Cz, V, ctx
    target = np.log(rms + 1e-7)
    Ft = F[train]
    W = np.linalg.solve(Ft.T @ Ft + 10 * np.eye(F.shape[1]), Ft.T @ target[train])
    pred = F @ W
    return pred, target


def climatology_rows(train, K=10):
    """The same K random train episodes for every query (rng 650)."""
    return np.random.default_rng(CLIM_SEED).choice(np.flatnonzero(train), K, replace=False)


def ensemble_scores(x, y):
    """x: (n, K, H) member paths, y: (n, H) realised paths -> dict of per-query es, crps, cov80 (n,)."""
    K = x.shape[1]
    d_xy = np.linalg.norm(x - y[:, None, :], axis=-1)                       # (n, K)
    d_xx = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=-1)     # (n, K, K)
    es = d_xy.mean(1) - d_xx.sum((1, 2)) / (2 * K * K)
    es_fair = d_xy.mean(1) - d_xx.sum((1, 2)) / (2 * K * (K - 1))
    a = np.abs(x - y[:, None, :]).mean(1)                                    # (n, H)
    b = np.abs(x[:, :, None, :] - x[:, None, :, :]).sum((1, 2)) / (2 * K * (K - 1))
    crps = (a - b).mean(1)
    # round 6: plain CRPS of the K-member empirical law (spread over 2K^2, like es); a new key only
    plain_crps = (a - b * (K - 1) / K).mean(1)
    lo, hi = np.quantile(x[:, :, -1], [0.1, 0.9], axis=1)
    cov = ((y[:, -1] >= lo) & (y[:, -1] <= hi)).astype(float)
    covmm = ((y[:, -1] >= x[:, :, -1].min(1)) & (y[:, -1] <= x[:, :, -1].max(1))).astype(float)
    return {"es": es, "es_fair": es_fair, "crps": crps, "cov80": cov, "cov_minmax": covmm, "plain_crps": plain_crps}


def step_rms(paths):
    """RMS of the 5-minute steps of cumulative paths (..., H) -> (...)."""
    z = np.zeros(paths.shape[:-1] + (1,))
    return np.sqrt((np.diff(np.concatenate([z, paths], -1), axis=-1) ** 2).mean(-1))


def log_rms_ratio(x, y):
    """Per query log(mean member step rms + 1e-7) - log(actual step rms + 1e-7); 0 = right scale."""
    return np.log(step_rms(x).mean(1) + 1e-7) - np.log(step_rms(y) + 1e-7)


def _herd_block(Xn, K):
    n, N, _ = Xn.shape
    D = np.linalg.norm(Xn[:, :, None] - Xn[:, None], axis=-1)
    a = D.mean(2)  # mean distance of each member to the N
    sel = np.zeros((n, K), dtype=np.int64)
    inS = np.zeros((n, N), bool)
    sumD_S = np.zeros((n, N))
    sa, sdd = np.zeros(n), np.zeros(n)
    ar = np.arange(n)
    for m in range(K):
        # energy distance (up to a constant) between the picked set plus j and the N, for every j
        cand = (2 * (sa[:, None] + a) / (m + 1)) - (sdd[:, None] + 2 * sumD_S) / (m + 1) ** 2
        cand[inS] = np.inf
        j = cand.argmin(1)
        sel[:, m] = j
        inS[ar, j] = True
        sa += a[ar, j]
        sdd += 2 * sumD_S[ar, j]
        sumD_S += D[ar, j]
    return sel


def herd_select(Xn, K=10, chunk=1000):
    """Xn: (n, N, H) futures of each query's top-N in score order -> (n, K) positions into the N, in the
    order they were picked. N <= K means no herding: the first K positions."""
    n, N, _ = Xn.shape
    if N <= K:
        return np.tile(np.arange(min(N, K)), (n, 1))
    out = np.empty((n, K), dtype=np.int64)
    for s in range(0, n, chunk):
        # the (chunk, N, N, H) difference array is the big one; split it further when N is large
        sub = max(1, min(chunk, int(2e8 // (N * N * Xn.shape[2]))))
        for t in range(s, min(n, s + chunk), sub):
            e = min(n, s + chunk, t + sub)
            out[t:e] = _herd_block(np.asarray(Xn[t:e], dtype=np.float64), K)
    return out


def paired_boot(d, n_boot=1000, seed=650):
    """Mean and 95% bootstrap CI over queries of a per-query difference (NaNs dropped)."""
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    r = np.random.default_rng(seed)
    b = d[r.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def paired_boot_cluster(d, groups, n_boot=2000, seed=650):
    """Round 5: like paired_boot, but resamples whole clusters (session dates) with replacement, so queries
    from the same day move together. Mean and 95% CI of the per-query mean of d (NaNs dropped)."""
    d = np.asarray(d, dtype=np.float64)
    g = np.asarray(groups)
    ok = ~np.isnan(d)
    d, g = d[ok], g[ok]
    codes, uniq = pd.factorize(g)
    G = len(uniq)
    s = np.bincount(codes, weights=d, minlength=G)
    n = np.bincount(codes, minlength=G).astype(np.float64)
    r = np.random.default_rng(seed)
    idx = r.integers(0, G, (n_boot, G))
    b = s[idx].sum(1) / n[idx].sum(1)
    return float(d.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))
