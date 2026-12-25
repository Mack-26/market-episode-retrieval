"""Synthetic fixtures: no network access and no real market data required."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.common import aggregate_bins, load_config, session_table, validate_minutes

# Real NYSE dates chosen for coverage of edge cases:
#   2023-11-24 early close (13:00), 2024-03-08 (EST) / 2024-03-11 (EDT, after DST change),
#   2024-12-30 .. 2025-01-07 straddle the train/val/test split boundaries used in tests.
FIXTURE_DATES = ["2023-11-24", "2024-03-08", "2024-03-11", "2024-12-30", "2024-12-31", "2025-01-02",
                 "2025-01-03", "2025-01-06", "2025-01-07"]


@pytest.fixture(scope="session")
def base_cfg():
    cfg = copy.deepcopy(load_config("configs/config.yaml"))
    cfg["date_range"] = {"start": "2023-11-01", "end": "2025-01-31"}
    cfg["splits"] = {"train": {"start": "2023-11-01", "end": "2024-12-31"},
                     "val": {"start": "2025-01-01", "end": "2025-01-03"},
                     "test": {"start": "2025-01-06", "end": "2025-01-31"},
                     "embargo_sessions": 1}
    return cfg


@pytest.fixture(scope="session")
def sessions(base_cfg):
    return session_table(base_cfg)


def make_minutes(dates, sessions, seed=0, ticker_scale=100.0) -> pd.DataFrame:
    """Random-walk 1-minute bars covering every regular-hours minute of the given sessions."""
    rng = np.random.default_rng(seed)
    s = sessions.set_index("session_date")
    rows = []
    price = ticker_scale
    for d in dates:
        d = pd.Timestamp(d).date()
        o, n = s.loc[d, "open"], int(s.loc[d, "n_minutes"])
        for m in range(n):
            ts = (o + pd.Timedelta(minutes=m)).tz_localize(None)
            op = price
            cl = price * float(np.exp(rng.normal(0, 0.0008)))
            hi = max(op, cl) * (1 + abs(rng.normal(0, 0.0003)))
            lo = min(op, cl) * (1 - abs(rng.normal(0, 0.0003)))
            rows.append((ts.strftime("%Y-%m-%d %H:%M:%S"), op, hi, lo, cl, int(rng.integers(1, 5000)), "iex"))
            price = cl
    return pd.DataFrame(rows, columns=["datetime", "Open", "High", "Low", "Close", "Volume", "source"])


@pytest.fixture(scope="session")
def synthetic_bars(base_cfg, sessions):
    """Validated + aggregated 5-minute bars for two synthetic tickers, with one gap injected."""
    frames = []
    for i, t in enumerate(["AAA", "BBB"]):
        raw = make_minutes(FIXTURE_DATES, sessions, seed=i, ticker_scale=50.0 * (i + 1))
        if t == "AAA":  # remove 10:00-10:04 on 2024-03-08 -> one whole missing 5-min bin
            raw = raw[~raw["datetime"].between("2024-03-08 10:00:00", "2024-03-08 10:04:00")]
        clean, *_ = validate_minutes(raw, sessions, base_cfg, t)
        frames.append(aggregate_bins(clean, sessions, base_cfg, t))
    bars = pd.concat(frames, ignore_index=True)
    return bars.sort_values(["ticker", "session_date", "bin_index"]).reset_index(drop=True)
