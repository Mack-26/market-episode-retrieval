"""Build the TS-RAG retrieval database for the stocks dataset.

Same as TS-RAG's generate_retrieval_database (chronos-t5-base EOS embedding of every
512-bar window, per ticker) but only embeds windows that START in the train split:
Retriever.build_index(begin=0, end=n_train) never searches the rest, so embedding
them would only cost GPU time. raw_data is kept in full because the loader slices
retrieved context+horizon out of it.

Run from TS-RAG/:  python ../build_stocks_db.py <root_dir> <database_dir>
"""
import json
import os
import sys

import pandas as pd
import torch
from chronos import ChronosPipeline

from retrieve import create_database, save_database

LOOKBACK = 512
root_dir, database_dir = sys.argv[1], sys.argv[2]
os.makedirs(database_dir, exist_ok=True)

df = pd.read_csv(os.path.join(root_dir, "stocks.csv"))
with open(os.path.join(root_dir, "borders.json")) as f:
    n_train = json.load(f)["n_train"]

embedding_model = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-base", device_map="cuda", torch_dtype=torch.bfloat16)

databases = {}
for variable in df.columns[1:]:
    print(f"embedding {variable}", flush=True)
    raw_data = df[variable].tolist()
    timestamps = df["date"].tolist()
    metadata = {"dataset_name": "stocks", "variable_name": variable,
                "lookback_length": LOOKBACK, "frequency": "5minutes"}
    # n_train windows: starts 0 .. n_train-1
    cut = n_train + LOOKBACK - 1
    database = create_database(raw_data[:cut], timestamps[:cut], LOOKBACK, embedding_model, metadata)
    database["raw_data"] = raw_data
    databases[variable] = database

save_database(databases, os.path.join(database_dir, f"stocks_5minutes_{LOOKBACK}.pkl"))
