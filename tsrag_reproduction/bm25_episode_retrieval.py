"""BM25 baseline on the SI650 episode-ranking task: pair scores.

Each episode becomes a bag-of-words "document":
  - every one of the 5 train-scaled features (ret, log_range, log_volume, rvol, clv) is cut
    into N_BINS equal-count bins, edges fit on TRAIN episodes;
  - each bar contributes one word per feature, e.g. "ret_7 log_range_2 log_volume_5 rvol_3 clv_8",
    so a 12-bar episode is a 60-word document (the query is tokenised the same way).
Standard BM25 (k1 = 1.2, b = 0.75, IDF log(1 + (N - df + .5)/(df + .5))) scores every labelled
(query, candidate) pair of labels/q12_h12; df, N and avgdl come from TRAIN episodes only.
evaluate_rankings.py turns the scores into nDCG / Recall.

Run (CPU): python bm25_episode_retrieval.py <si650_root> <out_dir> [--processed-dir P --tag T]  -> scores_bm25.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_BINS = 8
K1, B = 1.2, 0.75

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("out_dir")
ap.add_argument("--processed-dir", help="default: <si650_root>/data/processed")
ap.add_argument("--tag", default="q12_h12", help="episode / label directory name")
cli = ap.parse_args()
si650, out_dir = Path(cli.si650_root).expanduser(), Path(cli.out_dir).expanduser()
proc = Path(cli.processed_dir).expanduser() if cli.processed_dir else si650 / "data/processed"
out_dir.mkdir(parents=True, exist_ok=True)
ep_dir = proc / "episodes" / cli.tag

labels = pd.read_parquet(proc / "labels" / cli.tag / "labels.parquet",
                         columns=["query_id", "candidate_id"])
episodes = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row", "split"])
feats = np.load(ep_dir / "features_scaled.npy", mmap_mode="r")
n_ch = feats.shape[2]

train_rows = np.sort(episodes.row[episodes.split == "train"].to_numpy())
ids = pd.unique(pd.concat([labels.query_id, labels.candidate_id]))
row_of = dict(zip(episodes.episode_id, episodes.row))
lab_rows = np.array([row_of[i] for i in ids])
idx_of = pd.Series(np.arange(len(ids)), index=ids)
X_train = np.asarray(feats[train_rows], dtype=np.float32)
X_lab = np.asarray(feats[np.sort(lab_rows)], dtype=np.float32)[np.argsort(np.argsort(lab_rows))]
print(f"train episodes {len(X_train)}, labelled episodes {len(X_lab)}", flush=True)

edges = [np.quantile(X_train[:, :, c], np.linspace(0, 1, N_BINS + 1))[1:-1] for c in range(n_ch)]


def term_counts(X: np.ndarray) -> np.ndarray:
    """[n_episodes, n_ch * N_BINS] word counts; word id = feature * N_BINS + bin."""
    words = np.stack([c * N_BINS + np.searchsorted(edges[c], X[:, :, c]) for c in range(n_ch)], axis=2)
    words = words.reshape(len(X), -1)
    C = np.zeros((len(X), n_ch * N_BINS), dtype=np.float32)
    np.add.at(C, (np.repeat(np.arange(len(X)), words.shape[1]), words.ravel()), 1)
    return C


C_train = term_counts(X_train)
df = (C_train > 0).sum(0)
idf = np.log1p((len(C_train) - df + 0.5) / (df + 0.5))
avgdl = C_train.sum(1).mean()
C = term_counts(X_lab)
W = C * (K1 + 1) / (C + K1 * (1 - B + B * C.sum(1, keepdims=True) / avgdl))  # BM25 tf part
Q = (C > 0) * idf  # query side: IDF of each distinct query word

qi, ci = idx_of[labels.query_id].to_numpy(), idx_of[labels.candidate_id].to_numpy()
scores = labels.copy()
scores["BM25"] = np.einsum("ij,ij->i", W[ci], Q[qi]).astype(np.float32)
scores.to_parquet(out_dir / "scores_bm25.parquet", index=False)
print(f"scored {len(scores)} pairs", flush=True)
