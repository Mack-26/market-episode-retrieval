# adapted from https://github.com/seunghan96/cross-rag/blob/main/01.pretrain_dataset_similarity.ipynb

# for each pretraining example, find 20 nearest neighbors in the retrieval database (min-max scalex, cosine similarity)
# and save a copy of the pretraining files with "indices" and "distances" columns added.

# same output as the cross-rag authors' notebook but one parquet file at a time instead of all at once to fit in memory.

# run from CROSSRAG-repo/ (where sim_utils.py is), e.g.
#   python prep_pretrain.py --pretrain_dir $DATA/datasets/pretrain/pretrain_pairs_ctx512 \
#       --database $DATA/retrieval_database/retrieval_database_512.parquet \
#       --out_dir $DATA/datasets/pretrain/pretrain_pairs_ctx512_X_space

import argparse
import gc
import glob
import os

import numpy as np
import pandas as pd
import torch

import sim_utils
from sim_utils import compute_topk_indices_distances_cosine

sim_utils.gc = gc 

# ------------------------------------------------------------------
# arguments
# ------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--pretrain_dir", required=True)
p.add_argument("--database", required=True)
p.add_argument("--out_dir", required=True)
p.add_argument("--k", type=int, default=20)            # same as the notebook
p.add_argument("--input_len", type=int, default=512)
p.add_argument("--batch_size", type=int, default=50000)

cli = p.parse_args()

device = torch.device("cuda")

# ------------------------------------------------------------------
# retrieval database (only the input part x gets searched so don't need other columns)
# ------------------------------------------------------------------

db = pd.read_parquet(cli.database, columns=["x"], engine="pyarrow")
database_array = np.array([np.asarray(x[:cli.input_len], dtype=np.float32) for x in db["x"].values], dtype=np.float32)
del db
print(f"database: {database_array.shape}, {database_array.nbytes / 1024**3:.2f} GB")    

# ------------------------------------------------------------------
# neighbors, one pretraining file at a time
# ------------------------------------------------------------------

files = sorted(glob.glob(os.path.join(cli.pretrain_dir, "*.parquet")))
print(f"{len(files)} pretraining files")

# pretrain.py won't run if out_dir holds anything that isn't a .parquet
# so files get written here first and moved over once they're complete
partial_dir = cli.out_dir.rstrip("/") + "_partial"
os.makedirs(cli.out_dir, exist_ok=True)
os.makedirs(partial_dir, exist_ok=True)

for i, path in enumerate(files):
    name = os.path.basename(path)
    out = os.path.join(cli.out_dir, name)

    if os.path.exists(out):
        print(f"[{i + 1}/{len(files)}] {name} already done")
        continue

    df = pd.read_parquet(path, engine="pyarrow")
    query_array = np.array([np.asarray(ts[:cli.input_len], dtype=np.float32) for ts in df["target"].values], dtype=np.float32)

    indices, distances = compute_topk_indices_distances_cosine(query_array, database_array, k=cli.k, batch_size=cli.batch_size, device=device, USE_GPU=True)

    df["indices"] = indices
    df["distances"] = distances

    tmp = os.path.join(partial_dir, name)
    df.to_parquet(tmp, engine="pyarrow", index=False)
    os.replace(tmp, out)

    nearest = np.stack(distances)[:, 0]
    print(f"[{i + 1}/{len(files)}] {name}: {len(df)} rows, nearest distance "
          f"median {np.median(nearest):.4f}, < 1e-3 for {np.mean(nearest < 1e-3):.1%}")

    del df, query_array, indices, distances, nearest
    gc.collect()

os.rmdir(partial_dir)
print("done")

