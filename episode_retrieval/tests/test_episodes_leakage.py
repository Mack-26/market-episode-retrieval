"""Features, episode boundaries, splits/embargo, scaler fitting and future-information leakage."""
import numpy as np
import pandas as pd
import pytest

from src.build_episodes import (FEATURE_CHANNELS, build, eligible_starts, future_targets, load_features,
                                target_columns, window_features)
from src.build_relevance_labels import SPLIT_ORDER, generate_pairs

L, H = 12, 12


def _arrays(b):
    return (b["ticker"].to_numpy(), pd.to_datetime(b["session_date"]).to_numpy(), b["bin_index"].to_numpy(),
            b["quality_ok"].to_numpy(bool))


def test_windows_never_cross_sessions_or_gaps(synthetic_bars):
    b = synthetic_bars
    starts = eligible_starts(*_arrays(b), L + H)
    assert len(starts) > 0
    for s in starts:
        w = b.iloc[s:s + L + H]
        assert w["ticker"].nunique() == 1 and w["session_date"].nunique() == 1
        assert (np.diff(w["bin_index"]) == 1).all() and w["quality_ok"].all()
    # the AAA 2024-03-08 gap (bin 6 = 10:00) is absent and never inside a window
    fri = pd.Timestamp("2024-03-08").date()
    aaa = b[(b.ticker == "AAA") & (b.session_date == fri)]
    assert 6 not in set(aaa["bin_index"])
    for s in starts:
        w = b.iloc[s:s + L + H]
        if w["ticker"].iat[0] == "AAA" and w["session_date"].iat[0] == fri:
            assert w["bin_index"].min() > 6 or w["bin_index"].max() < 6
    # a 78-bin full session yields 78 - 24 + 1 = 55 windows; an early close (42 bins) yields 19
    per = pd.Series(b.iloc[starts]["session_date"].to_numpy()).value_counts()
    assert per[pd.Timestamp("2024-03-11").date()] == 2 * 55
    assert per[pd.Timestamp("2023-11-24").date()] == 2 * 19


def test_low_quality_bin_blocks_windows():
    tk = np.array(["A"] * 30)
    sess = np.array([np.datetime64("2024-01-02")] * 30)
    bi = np.arange(30)
    good = np.ones(30, bool)
    good[15] = False
    starts = eligible_starts(tk, sess, bi, good, 10)
    assert list(starts) == [0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 20]


def test_features_definition_and_first_return(synthetic_bars):
    b = synthetic_bars
    starts = eligible_starts(*_arrays(b), L + H)[:50]
    f = window_features(b, starts, L, rv_window=6)
    assert f.shape == (50, L, len(FEATURE_CHANNELS)) and np.isfinite(f).all()
    s = starts[0]
    c, o = b["close"].to_numpy(), b["open"].to_numpy()
    assert np.isclose(f[0, 0, 0], np.log(c[s] / o[s]))                    # first return: open-to-close
    assert np.isclose(f[0, 1, 0], np.log(c[s + 1] / c[s]))
    assert np.isclose(f[0, 3, 3], np.sqrt(np.mean(f[0, :4, 0] ** 2)))     # rvol uses returns up to k only
    assert np.isclose(f[0, 2, 1], np.log(b["high"].iat[s + 2] / b["low"].iat[s + 2]))


def test_degenerate_bars_are_safe():
    bars = pd.DataFrame({"open": [10.0] * 4, "high": [10.0] * 4, "low": [10.0] * 4, "close": [10.0] * 4,
                         "volume": [0, 0, 5, 0]})
    f = window_features(bars, np.array([0]), 4, rv_window=2)
    assert np.isfinite(f).all()
    assert (f[0, :, FEATURE_CHANNELS.index("clv")] == 0.5).all()
    assert (f[0, :, FEATURE_CHANNELS.index("ret")] == 0).all()


def test_future_bars_cannot_change_features(synthetic_bars):
    """Perturbing every bar after (and just before) the observed window leaves features unchanged."""
    b = synthetic_bars
    s = eligible_starts(*_arrays(b), L + H)[10:11]
    f0 = window_features(b, s, L, 6)
    y0 = future_targets(b, s, L, H)
    b2 = b.copy()
    fut = slice(int(s[0]) + L, int(s[0]) + L + H)
    for col in ["open", "high", "low", "close"]:
        b2.iloc[fut, b2.columns.get_loc(col)] *= 1.5
    b2.iloc[fut, b2.columns.get_loc("volume")] *= 100
    pre = slice(max(0, int(s[0]) - 5), int(s[0]))
    b2.iloc[pre, b2.columns.get_loc("close")] *= 0.5
    np.testing.assert_array_equal(window_features(b2, s, L, 6), f0)
    assert not np.allclose(future_targets(b2, s, L, H), y0)


def test_future_target_convention(synthetic_bars):
    b = synthetic_bars
    s = eligible_starts(*_arrays(b), L + H)[:5]
    y = future_targets(b, s, L, H)
    c = b["close"].to_numpy()
    e = s + L - 1
    assert y.shape == (5, H)
    np.testing.assert_allclose(y[:, 0], np.log(c[e + 1] / c[e]))
    np.testing.assert_allclose(y[:, -1], np.log(c[e + H] / c[e]))


def test_targets_never_enter_feature_matrix(base_cfg, sessions, synthetic_bars, tmp_path):
    out = build(base_cfg, synthetic_bars, sessions, L, H, ["AAA", "BBB"], write=False)
    tcols = target_columns(H)
    assert not set(tcols) & set(FEATURE_CHANNELS)
    assert out["features"].shape[2] == len(FEATURE_CHANNELS)
    assert not set(tcols) & set(out["episodes"].columns)                 # episode table carries no targets
    for fs in base_cfg["features"]["feature_sets"].values():
        assert set(fs) <= set(FEATURE_CHANNELS)
    np.save(tmp_path / "features_scaled.npy", out["scaled"])
    with pytest.raises(ValueError):
        load_features(tmp_path, ["ret", tcols[-1]])
    assert load_features(tmp_path, "returns_volume", base_cfg).shape[2] == 2
    np.testing.assert_allclose(out["features"][:3], window_features(
        synthetic_bars, eligible_starts(*_arrays(synthetic_bars), L + H)[:3], L, 6))


def test_splits_embargo_and_separation(base_cfg, sessions, synthetic_bars):
    out = build(base_cfg, synthetic_bars, sessions, L, H, ["AAA", "BBB"], write=False)
    ep = out["episodes"]
    by_day = ep.groupby("session_date")["split"].unique().map(list)
    assert by_day[pd.Timestamp("2024-12-31").date()] == ["train"]
    assert by_day[pd.Timestamp("2025-01-02").date()] == ["embargo"]       # first val session purged
    assert by_day[pd.Timestamp("2025-01-03").date()] == ["val"]
    assert by_day[pd.Timestamp("2025-01-06").date()] == ["embargo"]       # first test session purged
    assert by_day[pd.Timestamp("2025-01-07").date()] == ["test"]
    for a, b in [("train", "val"), ("val", "test")]:
        assert ep[ep.split == a]["future_end"].max() < ep[ep.split == b]["obs_start"].min()
    assert (ep["obs_end"] <= ep["future_start"]).all()
    assert all(v["ok"] for v in out["info"]["split_separation_check"].values())
    assert ep["episode_id"].is_unique


def test_scaler_fit_on_train_only(base_cfg, sessions, synthetic_bars):
    out1 = build(base_cfg, synthetic_bars, sessions, L, H, ["AAA", "BBB"], write=False)
    b2 = synthetic_bars.copy()
    late = pd.to_datetime(b2["session_date"]) >= "2025-01-01"
    b2.loc[late, "volume"] = b2.loc[late, "volume"] * 1000                # change only val/test data
    out2 = build(base_cfg, b2, sessions, L, H, ["AAA", "BBB"], write=False)
    assert out1["scaler"] == out2["scaler"]
    assert out1["scaler"]["n_train_episodes"] == int((out1["episodes"].split == "train").sum())


def test_label_candidates_are_available_at_query_time(base_cfg, sessions, synthetic_bars):
    out = build(base_cfg, synthetic_bars, sessions, L, H, ["AAA", "BBB"], write=False)
    ep = out["episodes"]
    cfg = {**base_cfg, "labels": {**base_cfg["labels"], "queries_per_split": 5, "candidates_per_query": 10}}
    pairs = generate_pairs(ep, cfg)
    assert len(pairs)
    q, c = pairs["q_row"].to_numpy(), pairs["c_row"].to_numpy()
    assert (ep["future_end"].to_numpy()[c] <= ep["obs_end"].to_numpy()[q]).all()
    qs, cs = ep["split"].to_numpy()[q], ep["split"].to_numpy()[c]
    assert all(SPLIT_ORDER[y] <= SPLIT_ORDER[x] for x, y in zip(qs, cs))
    same = (ep["ticker"].to_numpy()[q] == ep["ticker"].to_numpy()[c]) & \
           (ep["session_date"].to_numpy()[q] == ep["session_date"].to_numpy()[c])
    assert not same.any()
    pd.testing.assert_frame_equal(pairs, generate_pairs(ep, cfg))       # deterministic given the seed
