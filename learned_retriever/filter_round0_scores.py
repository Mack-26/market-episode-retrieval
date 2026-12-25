"""Round 3 housekeeping: keep only val-query rows in the round-0 scores.parquet files (they also held test
pairs, which nobody has read). Only the number of rows kept is printed."""
import sys
from pathlib import Path

import pandas as pd

proc = Path(sys.argv[1]).expanduser() / "data/processed"
runs = Path(sys.argv[2]).expanduser()
lab = pd.read_parquet(proc / "labels/q12_h12/labels.parquet", columns=["query_id", "query_split"])
val_q = pd.DataFrame({"query_id": lab.query_id[lab.query_split == "val"].unique()})
for f in sorted(runs.glob("*/scores.parquet")):
    s = pd.read_parquet(f)
    kept = s.merge(val_q, on="query_id", how="inner")
    tmp = f.with_suffix(".tmp.parquet")
    kept.to_parquet(tmp, index=False)
    tmp.replace(f)
    print(f"{f.parent.name}: kept {len(kept):,} val rows", flush=True)
