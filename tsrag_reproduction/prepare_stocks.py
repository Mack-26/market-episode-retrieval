"""Convert SI650 5-minute bars into a TS-RAG dataset.

Writes <out_dir>/stocks.csv (date + one close-price column per ticker, the layout
TS-RAG expects for its "custom" datasets) and <out_dir>/borders.json holding the
row borders of the project's chronological train/val/test splits.

Run with the SI650 venv (needs pyarrow):
    ~/SI650_intraday_retrieval/.venv/bin/python prepare_stocks.py \
        ~/SI650_intraday_retrieval ~/TS-RAG-repo/datasets/stocks
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

si650_root, out_dir = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
out_dir.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load((si650_root / "configs/config.yaml").read_text())

closes = {}
for f in sorted((si650_root / "data/processed/bars_5min").glob("*.parquet")):
    d = pd.read_parquet(f, columns=["bin_start", "close"])
    closes[f.stem] = d.set_index("bin_start")["close"]

# Union of observed 5-min bins across tickers; a ticker's missing bin (<0.6% per
# ticker) carries its last close forward, i.e. "no trade -> price unchanged".
df = pd.DataFrame(closes).sort_index()
n_missing = df.isna().sum()
df = df.ffill().bfill()
df.index = df.index.tz_localize(None)  # naive America/New_York, bar-start labels
df.index.name = "date"
df.reset_index().to_csv(out_dir / "stocks.csv", index=False)

# Row borders in TS-RAG's convention: border1s[i]:border2s[i] is split i, with
# val/test starting seq_len rows early so the first window has full context.
dates = df.index.normalize()
sp = cfg["splits"]
n_train = int((dates <= pd.Timestamp(sp["train"]["end"])).sum())
n_trainval = int((dates <= pd.Timestamp(sp["val"]["end"])).sum())
borders = {"n_train": n_train, "n_trainval": n_trainval, "n_total": len(df)}
(out_dir / "borders.json").write_text(json.dumps(borders, indent=2))

print(f"{len(df)} rows x {df.shape[1]} tickers, {df.index.min()} -> {df.index.max()}")
print("forward-filled bins per ticker:", n_missing.to_dict())
print("borders:", borders)
