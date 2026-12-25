"""Timestamps, calendar, validation checks, missing bars and OHLC aggregation."""
import numpy as np
import pandas as pd
import pytest

from src.common import aggregate_bins, validate_minutes

from .conftest import make_minutes


def test_calendar_dst_and_early_close(sessions):
    s = sessions.set_index("session_date")
    fri, mon = pd.Timestamp("2024-03-08").date(), pd.Timestamp("2024-03-11").date()
    # 09:30 ET is 14:30 UTC before the DST change and 13:30 UTC after it.
    assert s.loc[fri, "open"].tz_convert("UTC").hour == 14
    assert s.loc[mon, "open"].tz_convert("UTC").hour == 13
    assert s.loc[fri, "open"].strftime("%H:%M") == s.loc[mon, "open"].strftime("%H:%M") == "09:30"
    assert s.loc[pd.Timestamp("2023-11-24").date(), "n_minutes"] == 210
    assert s.loc[fri, "n_minutes"] == 390
    # weekends and holidays are not sessions
    assert pd.Timestamp("2024-03-09").date() not in s.index
    assert pd.Timestamp("2024-12-25").date() not in s.index


def test_validation_flags_each_problem(base_cfg, sessions):
    raw = make_minutes(["2024-03-08", "2023-11-24"], sessions, seed=1)
    raw = raw[~raw["datetime"].between("2024-03-08 11:00:00", "2024-03-08 11:09:00")]  # 10 missing minutes
    extra = pd.DataFrame([
        ["2024-03-08 09:31:00", *raw.iloc[1, 1:6], "iex"],                 # identical duplicate
        ["2024-03-08 09:40:00", 1.0, 1.0, 1.0, 1.0, 5, "iex"],             # conflicting duplicate
        ["2024-03-08 16:00:00", 10, 10, 10, 10, 5, "iex"],                 # outside RTH (bar-start 16:00)
        ["2023-11-24 13:05:00", 10, 10, 10, 10, 5, "iex"],                 # after early close
        ["2024-03-09 10:00:00", 10, 10, 10, 10, 5, "iex"],                 # Saturday
        ["2024-03-08 12:00:30", np.nan, 10, 10, 10, 5, "iex"],            # NaN (unique ts)
        ["2024-03-08 12:01:30", -1, 10, -1, 10, 5, "iex"],                 # non-positive price
        ["2024-03-08 12:02:30", 10, 9, 8, 10.5, 5, "iex"],                 # close above high
        ["2024-03-08 12:03:30", 10, 11, 9, 10, -5, "iex"],                 # negative volume
        ["not a time", 10, 11, 9, 10, 5, "iex"],
    ], columns=raw.columns)
    raw = pd.concat([raw, extra], ignore_index=True)
    clean, excl, summ, _, ms = validate_minutes(raw, sessions, base_cfg, "TST")
    r = excl["reason"].value_counts()
    assert r["duplicate_identical"] == 1
    assert r["duplicate_conflicting"] == 2       # both rows of the conflicting timestamp are dropped
    assert r["outside_regular_hours"] == 2
    assert r["non_session_day"] == 1
    assert r["nonfinite_value"] == 1
    assert r["nonpositive_price"] == 1
    assert r["ohlc_inconsistent"] == 1
    assert r["negative_volume"] == 1
    assert r["unparseable_timestamp"] == 1
    assert summ["n_duplicate_timestamps"] == 2
    # missing minutes: 10 removed + the conflicting timestamp (09:40) dropped entirely;
    # off-grid :30-second rows are excluded and do not count as observed minutes
    fri = ms[ms["session_date"] == pd.Timestamp("2024-03-08").date()].iloc[0]
    assert fri["missing_minutes"] == 11
    early = ms[ms["session_date"] == pd.Timestamp("2023-11-24").date()].iloc[0]
    assert early["missing_minutes"] == 0 and early["n_minutes"] == 210
    assert clean["ts"].is_monotonic_increasing and not clean["ts"].duplicated().any()
    assert str(clean["ts"].dt.tz) == "America/New_York"


def test_outliers_are_flagged_not_removed(base_cfg, sessions):
    raw = make_minutes(["2024-03-08"], sessions, seed=2)
    i = 100
    raw.loc[i, ["Close", "High"]] = raw.loc[i, "Close"] * 1.10, raw.loc[i, "Close"] * 1.10
    clean, excl, summ, outl, _ = validate_minutes(raw, sessions, base_cfg, "TST")
    assert len(clean) == len(raw) and len(excl) == 0
    assert summ["n_outlier_return_flags"] >= 1
    assert (outl["log_return_1m"].abs() > 0.05).any()


def test_aggregation_ohlcv_and_alignment(base_cfg, sessions):
    raw = pd.DataFrame([
        ["2024-03-11 09:30:00", 10.0, 10.5, 9.9, 10.2, 100, "iex"],
        ["2024-03-11 09:31:00", 10.2, 10.8, 10.1, 10.7, 200, "iex"],
        ["2024-03-11 09:34:00", 10.7, 10.9, 10.0, 10.1, 300, "iex"],
        # 09:35-09:39 bin absent entirely
        ["2024-03-11 09:41:00", 11.0, 11.2, 10.9, 11.1, 50, "iex"],
    ], columns=["datetime", "Open", "High", "Low", "Close", "Volume", "source"])
    clean, *_ = validate_minutes(raw, sessions, base_cfg, "TST")
    cfg = {**base_cfg, "bars": {"interval_minutes": 5, "min_minutes_per_bin": 3}}
    bars = aggregate_bins(clean, sessions, cfg, "TST")
    assert list(bars["bin_index"]) == [0, 2]           # no synthetic bar for the empty bin
    b0 = bars.iloc[0]
    assert (b0["open"], b0["high"], b0["low"], b0["close"], b0["volume"]) == (10.0, 10.9, 9.9, 10.1, 600)
    assert b0["n_minutes"] == 3 and bool(b0["quality_ok"])
    assert b0["bin_start"].strftime("%Y-%m-%d %H:%M %z") == "2024-03-11 09:30 -0400"
    assert b0["bin_end"].strftime("%H:%M") == "09:35"
    b1 = bars.iloc[1]
    assert b1["bin_start"].strftime("%H:%M") == "09:40" and b1["n_minutes"] == 1 and not b1["quality_ok"]
    assert b1["source"] == "iex"


def test_early_close_bins(base_cfg, sessions):
    raw = make_minutes(["2023-11-24"], sessions, seed=3)
    clean, *_ = validate_minutes(raw, sessions, base_cfg, "TST")
    bars = aggregate_bins(clean, sessions, base_cfg, "TST")
    assert len(bars) == 42
    assert bars["bin_start"].iloc[-1].strftime("%H:%M") == "12:55"
    assert bars["bin_end"].iloc[-1].strftime("%H:%M") == "13:00"


def test_raw_input_not_modified(base_cfg, sessions):
    raw = make_minutes(["2024-03-08"], sessions, seed=4)
    before = raw.copy()
    validate_minutes(raw, sessions, base_cfg, "TST")
    pd.testing.assert_frame_equal(raw, before)


@pytest.mark.parametrize("ts", ["2024-03-08 09:29:00", "2024-03-08 16:00:00"])
def test_rth_boundaries(base_cfg, sessions, ts):
    raw = pd.DataFrame([[ts, 10, 10, 10, 10, 1, "iex"]],
                       columns=["datetime", "Open", "High", "Low", "Close", "Volume", "source"])
    _, excl, *_ = validate_minutes(raw, sessions, base_cfg, "TST")
    assert excl["reason"].tolist() == ["outside_regular_hours"]


def test_off_grid_timestamp_excluded(base_cfg, sessions):
    raw = pd.DataFrame([["2024-03-08 10:00:30", 10, 10, 10, 10, 1, "iex"]],
                       columns=["datetime", "Open", "High", "Low", "Close", "Volume", "source"])
    clean, excl, *_ = validate_minutes(raw, sessions, base_cfg, "TST")
    assert excl["reason"].tolist() == ["off_minute_grid"] and clean.empty
