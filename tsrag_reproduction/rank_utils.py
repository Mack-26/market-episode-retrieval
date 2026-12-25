"""Shared helpers for the episode-ranking analyses (candidate age, retrieval as forecast,
retrieval models). Metric definitions match evaluate_rankings.py:
  nDCG@k   gain 2^grade - 1, log2(rank + 1) discount, ideal = best ordering of the given pool
  Recall@k share of the pool's grade >= 2 candidates in the top k
"""
from pathlib import Path

import numpy as np
import pandas as pd

RELEVANT_GRADE = 2
SEED = 650


def ndcg(grade_in_order: np.ndarray, grade_pool: np.ndarray, k: int = 10) -> float:
    ideal = np.sort(grade_pool)[::-1][:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    idcg = np.sum((2.0 ** ideal - 1) * disc[:len(ideal)])
    if idcg == 0:
        return np.nan
    g = grade_in_order[:k]
    return float(np.sum((2.0 ** g - 1) * disc[:len(g)]) / idcg)


def recall(grade_in_order: np.ndarray, grade_pool: np.ndarray, k: int = 10) -> float:
    n_rel = int((grade_pool >= RELEVANT_GRADE).sum())
    return float((grade_in_order[:k] >= RELEVANT_GRADE).sum() / n_rel) if n_rel else np.nan


def order_by(score: np.ndarray, tiebreak: np.ndarray) -> np.ndarray:
    """Indices by descending score, ties in the given (seeded random) order."""
    return np.lexsort((tiebreak, -score))


def paired_vs(per_query: pd.DataFrame, a: str, b: str, col: str = "ndcg@10") -> dict:
    """Mean per-query difference a - b with a normal 95% CI (queries where both are defined)."""
    w = per_query.pivot(index="query_id", columns="method", values=col)
    d = (w[a] - w[b]).dropna()
    return {"diff": d.mean(), "ci_low": d.mean() - 1.96 * d.sem(), "ci_high": d.mean() + 1.96 * d.sem(), "n": len(d)}


class EpisodeData:
    """Episodes, targets, observed returns, labels and stored ranker scores for one episode tag."""

    def __init__(self, si650_root, results_dir, tag="q12_h12", processed_dir=None):
        si650 = Path(si650_root).expanduser()
        self.proc = Path(processed_dir).expanduser() if processed_dir else si650 / "data/processed"
        self.res = Path(results_dir).expanduser()
        self.tag = tag
        self.ep_dir = self.proc / "episodes" / tag
        self.ep = pd.read_parquet(self.ep_dir / "episodes.parquet",
                                  columns=["episode_id", "ticker", "session_date", "obs_end", "future_end", "split", "row"])
        self.row_of = pd.Series(self.ep.row.to_numpy(), index=self.ep.episode_id)
        self.y = pd.read_parquet(self.ep_dir / "targets.parquet").filter(like="fut_cum_ret_h").to_numpy(np.float64)
        ret = np.load(self.ep_dir / "features_raw.npy", mmap_mode="r")
        self.rv = np.sqrt((np.asarray(ret[:, :, 0], dtype=np.float64) ** 2).sum(1))  # observed realised vol
        self.scores = pd.read_parquet(self.res / "scores_tsrag.parquet").merge(
            pd.read_parquet(self.res / "scores_bm25.parquet"), on=["query_id", "candidate_id"], validate="1:1")
        q = self.row_of[self.scores.query_id].to_numpy()
        c = self.row_of[self.scores.candidate_id].to_numpy()
        lrv = np.log(self.rv + 1e-12)
        self.scores["Vol-match"] = -np.abs(lrv[q] - lrv[c])

    def labels(self, label_set: str, splits=("val", "test")) -> pd.DataFrame:
        d = self.tag if label_set == "original" else f"{self.tag}_{label_set}"
        lab = pd.read_parquet(self.proc / "labels" / d / "labels.parquet")
        lab = lab[lab.query_split.isin(splits)].merge(self.scores, on=["query_id", "candidate_id"], validate="1:1")
        lab["q_row"] = self.row_of[lab.query_id].to_numpy()
        lab["c_row"] = self.row_of[lab.candidate_id].to_numpy()
        return lab


def bm25_term_weights(ep_dir: Path, ep: pd.DataFrame, rows: np.ndarray, n_bins=8, k1=1.2, b=0.75):
    """BM25 document weights and query vectors exactly as bm25_episode_retrieval.py, for `rows`.

    Returns (W, Qv): W[i] = saturated tf weights of episode rows[i], Qv[i] = IDF of its distinct words,
    so BM25(q, d) = W[d] @ Qv[q].
    """
    feats = np.load(ep_dir / "features_scaled.npy", mmap_mode="r")
    n_ch = feats.shape[2]
    train_rows = np.sort(ep.row[ep.split == "train"].to_numpy())
    X_train = np.asarray(feats[train_rows], dtype=np.float32)
    edges = [np.quantile(X_train[:, :, c], np.linspace(0, 1, n_bins + 1))[1:-1] for c in range(n_ch)]

    def counts(X):
        w = np.stack([c * n_bins + np.searchsorted(edges[c], X[:, :, c]) for c in range(n_ch)], 2).reshape(len(X), -1)
        C = np.zeros((len(X), n_ch * n_bins), dtype=np.float32)
        np.add.at(C, (np.repeat(np.arange(len(X)), w.shape[1]), w.ravel()), 1)
        return C

    C_train = counts(X_train)
    df = (C_train > 0).sum(0)
    idf = np.log1p((len(C_train) - df + 0.5) / (df + 0.5))
    avgdl = C_train.sum(1).mean()
    order = np.argsort(rows)
    C = counts(np.asarray(feats[rows[order]], dtype=np.float32))[np.argsort(order)]
    W = C * (k1 + 1) / (C + k1 * (1 - b + b * C.sum(1, keepdims=True) / avgdl))
    return W, (C > 0) * idf
