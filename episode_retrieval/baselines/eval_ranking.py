import numpy as np
import pandas as pd


def load_labels(path):
    """Read labels.parquet and sort it so each query's 500 candidates are contiguous.
    Compute scores on the DataFrame this returns to keep same row order."""
    lab = pd.read_parquet(path).sort_values("query_id", kind="stable").reset_index(drop=True)
    sizes = lab.groupby("query_id").size()
    assert (sizes == sizes.iloc[0]).all(), "queries do not all have the same number of candidates"
    return lab


def evaluate(lab, scores, ks=(5, 10, 20), rel_min=2, seed=0):
    """Rank each query's candidates by `scores` (higher = better) and grade against lab['grade'].
    nDCG gain 2^grade - 1, log2(rank+1) discount, queries with no grade>=1 candidate dropped (NaN), 
    Recall@k = share of the query's grade>=rel_min candidates in the top k, ties broken by a seeded random order.
    Returns a long DataFrame: split, metric, mean, ci_lo, ci_hi (mean +/- 1.96 SE)."""
    K = lab.groupby("query_id").size().iloc[0]
    nq = len(lab) // K
    S = np.asarray(scores, dtype=np.float64).reshape(nq, K)
    G = lab["grade"].to_numpy().reshape(nq, K)
    split = lab["query_split"].to_numpy().reshape(nq, K)[:, 0]

    tiebreak = np.random.default_rng(seed).random((nq, K))
    order = np.lexsort((tiebreak, -S), axis=1)            # primary key: -S, ties: random
    Gs = np.take_along_axis(G, order, axis=1)
    gain = 2.0 ** Gs - 1
    gain_ideal = 2.0 ** (-np.sort(-G, axis=1)) - 1
    disc = 1.0 / np.log2(np.arange(2, K + 2))

    per_q = {}
    for k in ks:
        dcg = (gain[:, :k] * disc[:k]).sum(1)
        idcg = (gain_ideal[:, :k] * disc[:k]).sum(1)
        per_q[f"ndcg@{k}"] = np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1), np.nan)
    rel = Gs >= rel_min
    n_rel = (G >= rel_min).sum(1)
    for k in ks:
        per_q[f"recall@{k}"] = np.where(n_rel > 0, rel[:, :k].sum(1) / np.maximum(n_rel, 1), np.nan)

    rows = []
    for sp in ["train", "val", "test"]:
        m = split == sp
        if not m.any():
            continue
        for name, v in per_q.items():
            x = v[m]
            x = x[~np.isnan(x)]
            mean, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
            rows.append({"split": sp, "metric": name, "mean": mean,
                         "ci_lo": mean - 1.96 * se, "ci_hi": mean + 1.96 * se})
    return pd.DataFrame(rows)