"""TS-RAG's retriever applied to the SI650 episode-ranking task: pair scores.

TS-RAG retrieves by L2 distance between Chronos-T5-base embeddings (the EOS-token
hidden state of the observed window; retrieve.py: `embed(...)[:, -1, :]`, faiss
IndexFlatL2). This scores every labelled (query, candidate) pair of labels/q12_h12 with
that rule (score = -L2, higher = more similar), using only the 12 observed bars.
evaluate_rankings.py turns the scores into nDCG / Recall against any label set with the
same pairs (q12_h12, q12_h12_scalefree).

Two inputs to the encoder (both univariate, as Chronos requires):
  price  exp(cumsum(ret)): the observed close path relative to the first bar's open.
         Chronos mean-scales its input, so this embeds identically to the raw close
         prices TS-RAG uses, up to bf16 rounding.
  ret    the 12 observed 5-min log returns (the proposal's `ret` feature).

Run (GPU): python tsrag_episode_retrieval.py <si650_root> <out_dir> [--processed-dir P --tag T]  -> scores_tsrag.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import ChronosPipeline

BATCH = 4096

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
episodes = pd.read_parquet(ep_dir / "episodes.parquet", columns=["episode_id", "row"])
row_of = dict(zip(episodes.episode_id, episodes.row))
ids = pd.unique(pd.concat([labels.query_id, labels.candidate_id]))
rows = np.array([row_of[i] for i in ids])
ret = np.load(ep_dir / "features_raw.npy", mmap_mode="r")[np.sort(rows), :, 0].astype(np.float32)
ret = ret[np.argsort(np.argsort(rows))]  # back to `ids` order
assert np.isfinite(ret).all()
idx_of = pd.Series(np.arange(len(ids)), index=ids)
qi, ci = idx_of[labels.query_id].to_numpy(), idx_of[labels.candidate_id].to_numpy()
print(f"{len(ids)} episodes to embed, {len(labels)} pairs", flush=True)

pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-base", device_map="cuda",
                                       torch_dtype=torch.bfloat16)


def embed(series: np.ndarray) -> np.ndarray:
    out = []
    for i in range(0, len(series), BATCH):
        e, _ = pipe.embed(torch.from_numpy(series[i:i + BATCH]))
        out.append(e[:, -1, :].float().numpy())
    return np.concatenate(out)


scores = labels.copy()
for name, x in {"price": np.exp(np.cumsum(ret, axis=1)), "ret": ret}.items():
    E = embed(x)
    scores[f"TS-RAG ({name})"] = -np.linalg.norm(E[qi] - E[ci], axis=1).astype(np.float32)
    print(f"scored {name}", flush=True)
scores.to_parquet(out_dir / "scores_tsrag.parquet", index=False)
