"""Round 5: the time-of-day shape of the 12 future 5-minute step sizes, shared by param_eval.py and hybrid_eval.py.

sqrt of the mean squared 5-min return by ticker x bar end minute (minutes from the open), from the observed bars of
train episodes before 2024-10-01 (falling back to the all-ticker minute mean), read at the 12 future bar ends of an
episode and normalised to rms 1 over the 12 steps.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DEV_START = "2024-10-01"
H = 12


class TodShape:
    def __init__(self, si650_root):
        ep_dir = Path(si650_root).expanduser() / "data/processed/episodes/q12_h12"
        ep = pd.read_parquet(ep_dir / "episodes.parquet", columns=["row", "split", "ticker", "session_date"])
        ep = ep.sort_values("row").reset_index(drop=True)
        fit_pre = ((ep.split == "train") & (ep.session_date.astype(str) < DEV_START)).to_numpy()
        ret = np.asarray(np.load(ep_dir / "features_raw.npy", mmap_mode="r")[:, :, 0], dtype=np.float64)
        tod = pd.read_parquet(ep_dir / "context_features.parquet", columns=["row", "tod_min"]).sort_values("row")
        self.tod = tod.tod_min.to_numpy().astype(int)
        self.tk, _ = pd.factorize(ep.ticker.astype(str))
        end_min = self.tod[:, None] - 55 + 5 * np.arange(12)[None]
        mm = fit_pre[:, None] & np.ones((1, 12), bool)
        self.tab = pd.DataFrame({"k": (self.tk[:, None] * 1000 + end_min)[mm], "r2": (ret ** 2)[mm]}).groupby("k").r2.mean()
        self.glob = pd.DataFrame({"m": np.broadcast_to(end_min, ret.shape)[mm], "r2": (ret ** 2)[mm]}).groupby("m").r2.mean()

    def __call__(self, rows):
        rows = np.asarray(rows)
        m = self.tod[rows][:, None] + 5 * np.arange(1, H + 1)[None]
        v = pd.Series((self.tk[rows][:, None] * 1000 + m).ravel()).map(self.tab).to_numpy()
        g = pd.Series(m.ravel()).map(self.glob).to_numpy()
        v = np.where(np.isfinite(v), v, g)
        v = np.where(np.isfinite(v), v, np.nanmean(self.glob.to_numpy())).reshape(m.shape)
        w = np.sqrt(v)
        return w / np.sqrt((w ** 2).mean(1, keepdims=True))
