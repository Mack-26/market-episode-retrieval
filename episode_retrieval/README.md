# SI 650 — Intraday episode retrieval: data pipeline

Reproducible acquisition, validation, preprocessing, episode construction, relevance-label
generation and data analysis for the project *"Can supervision based on future-outcome
similarity improve the ranking of historical intraday episodes beyond conventional
similarity-based retrieval?"*

The numbers quoted in `reports/` were produced by running this pipeline on Great Lakes
(`~/SI650_intraday_retrieval`, 2026-10-09). The data lives there; this local copy holds
code, configuration, metadata and reports.

## Data source

* **HF Data Library** (https://hfdatalibrary.com), version `clean`, 1-minute OHLCV built from
  **IEX Exchange HIST**. CC BY 4.0; cite DOI 10.5281/zenodo.19501604; IEX Historical Data Terms apply.
* Access: documented REST API, `GET https://api.hfdatalibrary.com/v1/bars/{TICKER}?version=clean`
  with header `X-API-Key` (free key, register at https://hfdatalibrary.com/pages/download; keys
  expire every 30 days). `GET /v1/symbols/{TICKER}` is public.
* **Volume is observed IEX volume only** (~2–3% of consolidated US volume per the provider), not
  consolidated-tape volume. Prices/volumes are split-adjusted only (no dividends).
* 19 of the 20 requested tickers are available; **META is not listed** (only the legacy `FB`
  symbol), and it is not substituted. See `data/metadata/failed_tickers.csv`.
* AAPL is the pre-existing browser export (`AAPL_clean_1min.csv`, copied unmodified, sha256
  `2dc74d17…7869`). A fresh API download matched it exactly (0 row or value differences; see
  `data/metadata/download_manifest.json → existing_file_verification`).

## Layout

```
configs/config.yaml          all paths, tickers, dates, bar interval, windows, splits, label settings
src/common.py                config, calendar, validation and 5-min aggregation helpers
src/download_data.py         stage 1  download / register raw files (retries, 429 handling, resumable)
src/validate_data.py         stage 2  validation reports
src/preprocess_data.py       stage 3  1-min -> 5-min bars
src/build_episodes.py        stage 4  episodes, observed features, separate future targets, splits
src/build_relevance_labels.py stage 5 (optional) future-outcome relevance labels
src/analyze_data.py          stage 6  statistics, tables, data_analysis.md
src/plot_data.py             stage 7  figures
tests/                       synthetic-fixture unit tests (no network, no real data)
scripts/run_pipeline.sh      runs tests + all stages;  scripts/run_pipeline.sbatch = Slurm wrapper
data/raw/hfdatalibrary/clean_1min/   immutable raw files (read-only)       [Great Lakes only]
data/raw/_verification/              AAPL API copy used for the consistency check [Great Lakes only]
data/processed/bars_5min/            5-minute bars per ticker              [Great Lakes only]
data/processed/episodes/qXX_h12/     episodes.parquet, features_*.npy, targets.parquet, scaler.json
data/processed/labels/q12_h12/       labels.parquet, label_config.json     [Great Lakes only]
data/metadata/                       download manifest, failures, validation + preprocessing reports
reports/                             data_analysis.md, dataset_statistics.json, tables/, figures/
```

## Setup and exact commands

On Great Lakes (or any machine with Python ≥ 3.11):

```bash
cd ~/SI650_intraday_retrieval
module load python/3.12.1
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# API key (never committed; the downloader reads either of these)
umask 077; mkdir -p ~/.config/hfdatalibrary
echo "<your key>" > ~/.config/hfdatalibrary/api_key          # or: export HFDATALIBRARY_API_KEY=...

# Existing AAPL export goes in the raw directory unmodified
mkdir -p data/raw/hfdatalibrary/clean_1min
cp /path/to/AAPL_clean_1min.csv data/raw/hfdatalibrary/clean_1min/ && chmod 444 data/raw/hfdatalibrary/clean_1min/AAPL_clean_1min.csv

python -m pytest                                    # 19 tests, synthetic data only
python -m src.download_data --verify-existing       # downloads missing tickers only
python -m src.validate_data
python -m src.preprocess_data
python -m src.build_episodes                        # q = 6, 12, 24 bars (30/60/120 min), h = 12 bars
python -m src.build_relevance_labels                # optional
python -m src.analyze_data
python -m src.plot_data
```

Or all at once: `PYTHON=.venv/bin/python bash scripts/run_pipeline.sh`, or as a batch job:
`sbatch scripts/run_pipeline.sbatch` (account `si650f26_class`; stages 4–7 need ~16–24 GB RAM, so
use a compute node rather than a login node). Every stage takes `--config`; most take `--tickers`.
Re-running is idempotent: raw files are skipped if present and never modified; processed outputs
are rewritten deterministically (label sampling uses `labels.seed`).

## Conventions (explicit)

**Timestamps.** Source timestamps are naive US/Eastern wall-clock times labelling the *start* of each
1-minute bar (09:30 … 15:59). They are localised to `America/New_York`; regular hours never fall in the
02:00 DST transition, so localisation is unambiguous, and stored tz-aware values carry the correct
EST/EDT offset. Sessions, holidays and early closes come from the `exchange_calendars` XNYS calendar.

**Validation** (`data/metadata/validation/`). Every raw row is either kept or excluded with one reason
(priority order): unparseable timestamp, outside the configured date range, non-session day, outside
09:30–close (13:00 on early-close days), non-finite value, non-positive price, negative volume, OHLC
inconsistency, timestamp not on the minute grid, zero volume (only if `zero_volume_policy: drop`),
identical duplicate (later copies dropped), conflicting duplicate (all copies dropped). Missing minutes
and bins are counted against the calendar grid within each ticker's coverage window. Weekends and
holidays are never "missing". Extreme moves are **flagged only** (`outliers.csv`), never removed.
Zero-volume minutes are counted separately from missing minutes.

**5-minute bars.** Bin *k* of a session covers `[open + 5k, open + 5k + 5)` and is labelled by its start.
OHLCV = first open, max high, min low, last close, and sum of observed volume over the observed minutes.
`source` is retained.

**Incomplete 5-minute bins.** Configurable through `bars.min_minutes_per_bin` (default 1):
* a bin with **no** observed minute does not exist (no synthetic bar, no forward fill);
* a bin with fewer than `min_minutes_per_bin` observed minutes is stored with `quality_ok = False`
  and cannot be part of an episode;
* `data/metadata/preprocess/min_minutes_sensitivity.csv` shows how many bins survive each threshold
  k = 1…5.

Default 1 is used because the provider's clean data drops zero-volume minutes: a missing minute mostly
means no IEX trade, and the bar is then the exact OHLCV of all observed trades in the interval.

**Episodes.** L + H consecutive `quality_ok` bins in one ticker-session (primary L = H = 12, i.e. 60 + 60
minutes; ablations L = 6 and 24 with H = 12), stride 1 bar. Windows never cross a missing bin, an
overnight gap or a session boundary. `episode_id = {TICKER}_{YYYYMMDD}_{HHMM obs start}_q{L}h{H}`.
`obs_end` (end of the last observed bin) is the decision time *t*.

**Observed features** (only bars inside the observed window; `features_raw.npy` / `features_scaled.npy`,
shape `(N, L, 5)`, channels `ret, log_range, log_volume, rvol, clv`):
`ret` = log(C_k/C_{k-1}), with the first bar using log(C_0/O_0) so no pre-window price is used;
`log_range` = log(H_k/L_k); `log_volume` = log1p(V_k); `rvol` = trailing RMS of the last ≤ 6 window
returns; `clv` = (C−L)/(H−L), or 0.5 if H = L. The z-score scaler is fit on **train episodes only**
(log-volume per ticker) and stored in `scaler.json`. Feature sets: `returns_only`, `returns_volume`, `all`
(use `build_episodes.load_features(dir, "all", cfg)`).

**Future targets** (separate `targets.parquet`, never in the feature tensor):
`fut_cum_ret_hXX = log(C_{e+h}/C_e)`, h = 1…12, where e is the last observed bar.

**Splits.** Chronological by session date: train 2022-03-07–2024-12-31, val 2025-01-01–2025-12-31,
test 2026-01-01–2026-10-07. Episodes lie within one session and splits are whole sessions, so no observed
or future window of one split overlaps another. As an additional purge, episodes in the **first session
of val and test** are labelled `embargo` and excluded from all three splits (`splits.embargo_sessions`).
The build asserts that the latest `future_end` of each split precedes the earliest `obs_start` of the next.

**Relevance labels** (experimental operational definition, not ground truth). For sampled queries
(1,000 per split, seed 650) and 500 candidates each, d = RMSE between the two 12-step future
cumulative-return trajectories. Grades 3/2/1/0 use thresholds at the 5/15/35% quantiles of
**train-query × train-candidate** distances; score = exp(−d/T) with T = median train distance. Candidates
are drawn uniformly from episodes whose outcome is complete by the query's decision time
(`candidate.future_end ≤ query.obs_end`), excluding the query's own ticker-session. Train queries
therefore see only train candidates, and val/test queries see only earlier history. Future outcomes
are used to compute labels, never to select candidates.

## Results snapshot (see `reports/data_analysis.md` for everything)

* 19 tickers; 2022-03-07 to 2026-10-07 (1,152 sessions); 8,147,421 raw 1-minute rows.
* 1,693,238 valid 5-minute bars (0.46% of expected bars missing).
* 1,109,454 primary 60/60-minute episodes: train 682,408 / val 239,942 / test 185,063 / embargo 2,041.
* Ablations: 30-min query 1,254,766; 120-min query 833,529 episodes.
