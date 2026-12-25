# TS-RAG on SI650 stock bars — data preprocessing

How the SI650 intraday bars are turned into a dataset that the TS-RAG zero-shot pipeline
(UConn-DSIS/TS-RAG, Chronos-Bolt backbone) can consume, and what that implies for the
numbers. Code: `prepare_stocks.py` (dataset), `build_stocks_db.py` (retrieval database),
`run_stocks.sbatch` (end-to-end job), `eval_compare.py` (scoring), `stocks.patch`
(changes to the TS-RAG code, in `~/TS-RAG-repo` on Great Lakes).

## 1. Source data

Input is the SI650 pipeline's 5-minute bars, `~/SI650_intraday_retrieval/data/processed/bars_5min/<TICKER>.parquet`
(see that repo's README for acquisition and 1-min → 5-min aggregation).

| Property | Value |
|---|---|
| Venue | IEX only (HF Data Library "clean" 1-min bars) — not consolidated tape |
| Adjustment | split-adjusted, no dividend adjustment |
| Tickers | 19: AAPL AMD AMZN AVGO BAC COST GOOGL INTC IWM JPM MSFT NFLX NVDA ORCL QQQ SPY TSLA WMT XOM (META unavailable on the source, not substituted) |
| Range | 2022-03-07 → 2026-10-07, 1,152 NYSE sessions |
| Bar | 5 min, labelled by bar start, America/New_York, regular session 09:30–16:00 (78 bars; 42 on early-close days) |

A 5-minute bin exists for a ticker only if IEX printed at least one 1-minute bar inside it;
the SI650 pipeline never synthesises empty bins. Because IEX carries a small share of volume,
each ticker is missing a few hundred bins.

## 2. Series construction (`prepare_stocks.py`)

1. **Variable.** One series per ticker: the bar's `close` price (raw level, not returns, not
   logged). This mirrors TS-RAG's Exchange Rate benchmark, which forecasts price levels.
2. **Common time grid.** TS-RAG needs one table in which every row is the same timestamp for all
   variables. The grid is the union of bins observed for at least one ticker: **89,475 rows**.
   Against the full XNYS calendar (89,532 bins) the only bins absent for *every* ticker are
   57 bins on 2024-12-23 (train period); there the series steps directly over the gap.
3. **Filling missing bins.** A ticker with no bar in a grid bin gets its **previous close carried
   forward** (`ffill`), i.e. "no IEX trade ⇒ price unchanged", which appears as a short flat
   segment. A backward fill (`bfill`) is applied afterwards only to cover a missing first bar.
4. **Output.** `datasets/stocks/stocks.csv` (`date` + 19 ticker columns, naive New York
   timestamps) and `datasets/stocks/borders.json` (split row indices, below).

### Filled bins

| Ticker | Filled | | Ticker | Filled | | Ticker | Filled |
|---|---|---|---|---|---|---|---|
| AAPL | 339 | | INTC | 375 | | QQQ | 307 |
| AMD | 314 | | IWM | 308 | | SPY | 291 |
| AMZN | 381 | | JPM | 355 | | TSLA | 347 |
| AVGO | 385 | | MSFT | 313 | | WMT | 334 |
| BAC | 489 | | NFLX | 381 | | XOM | 323 |
| COST | 492 | | NVDA | 334 | | | |
| GOOGL | 338 | | ORCL | 381 | | | |

At most 0.55% of any ticker's bins are filled. 5,327 of 89,475 rows have at least one ticker
filled; no row has all 19 filled.

- **Where:** concentrated at the open (09:30: 779 ticker-bins, 09:35: 355) and the final bar
  (15:55: 254).
- **How long:** almost all gaps are 1–3 bars. Notable longer gaps:
  - 2024-12-23 (train): 10 grid rows from 12:05 for 15 tickers (IWM: 11 from 10:20), on the
    same day as the 57 globally missing bins above.
  - BAC 2024-06-03 (train): 46 bars from 12:10.
  - **BAC 2026-05-04 (test): an entire session (78 bars) filled flat.**
- **By split:** 4,216 filled ticker-bins in train, 1,384 in val, **1,187 in test**
  (0.42% of the 284,544 test ticker-bins).

## 3. Splits

The SI650 project's chronological splits (`configs/config.yaml`), not TS-RAG's default 70/10/20,
so results are comparable with the rest of the project.

| Split | Dates | Rows | Sessions |
|---|---|---|---|
| Train | 2022-03-07 → 2024-12-31 | 55,107 | 710 |
| Val | 2025-01-01 → 2025-12-31 | 19,392 | 250 |
| Test | 2026-01-01 → 2026-10-07 | 14,976 | 192 |

Following TS-RAG's convention, the val/test slices start 512 rows (one context length) before
the split date, so the first test window has a full context while every forecast target lies
inside the test period. The SI650 one-session embargo is not applied: TS-RAG is zero-shot (no
training on our data), and retrieval only draws from train windows (§5), so no target can
leak into a context or a retrieved sequence.

## 4. Windows and normalisation

- **Context 512 bars, horizon 64 bars** — TS-RAG's settings, kept so the released checkpoint is
  used as trained. 512 bars ≈ 6.6 sessions; 64 bars = 5 h 20 min. Metrics are also reported on
  the first **12 bars** (60 min, the SI650 project horizon).
- **Sessions are concatenated.** Bar 15:55 is followed directly by the next session's 09:30,
  so overnight (and weekend/holiday) gaps are not represented as elapsed time. A 64-bar horizon
  stays within one session only if its first forecast bar is at or before 10:40; a 12-bar
  horizon only if its first forecast bar is at or before 15:00. Later horizons span the close.
- **Stride 1, channel-independent:** every ticker is forecast univariately at every start
  position: 14,913 test windows per ticker, 283,347 in total.
- **Scaling:** each ticker is z-scored with mean/std from the **train rows only**
  (TS-RAG's loader); MSE/MAE are computed on this scale, i.e. the paper's "normalised" metrics.
  Retrieved sequences are z-scored separately with mean/std from the full series — that is
  TS-RAG's own `zeroshot.py` behaviour, kept unchanged for fidelity.

## 5. Retrieval database (`build_stocks_db.py`)

- Mode `only_self_train`: each ticker retrieves only from its own history, restricted to
  windows that **start in the train split**.
- Key: the EOS embedding of `amazon/chronos-t5-base` over a raw (unscaled) 512-bar window;
  index: exact L2 (faiss `IndexFlatL2`); top-k = 10 neighbours per query.
- Value: the neighbour's 512-bar context plus its following 64 bars.
- The database embeds only train-start windows. TS-RAG's own builder embeds every window but
  then searches only `[0, n_train)`, so the retrieval results are identical; the change only
  saves GPU time. The futures of the last train windows reach into early 2025 (val), never
  into test.

## 6. Changes to the TS-RAG code (`stocks.patch`)

1. `retrieve.py`: register `stocks` with frequency `5minutes`.
2. `utils/tools.py::get_borders`: `stocks` branch that reads `borders.json`.
3. `data_provider/data_loader.py`: period 78 / 19 channels for `stocks`, and
   `Dataset_Custom_retrieve` uses the date-based borders when the dataset is `stocks`.
   Model, retrieval and scoring code are untouched.

## 7. Known limitations

- **Forward-filled bins favour the last-value baseline.** A flat segment in the target is exactly
  what "repeat the last price" predicts. This affects 0.42% of test ticker-bins, but BAC's
  2026-05-04 session is entirely synthetic. *Open option:* exclude from scoring every test
  window whose context or horizon contains a filled bin (the series stays continuous; only
  `eval_compare.py` changes).
- IEX-only prices are noisier than consolidated-tape prices, especially at the open, where
  most gaps are.
- Price levels are non-stationary: test-period prices (e.g. NVDA) can sit far outside the train
  range, so the z-scored test values are large. This does not bias the errors, which are
  differences, but it makes MSE scale with each ticker's train-period volatility.
- No dividend adjustment: ex-dividend days produce small price drops that are not market moves.

## 8. Reproduce

```bash
# on Great Lakes
~/SI650_intraday_retrieval/.venv/bin/python ~/TS-RAG-repo/prepare_stocks.py \
    ~/SI650_intraday_retrieval ~/TS-RAG-repo/datasets/stocks
cd ~/TS-RAG-repo && git apply stocks.patch   # if starting from a clean clone
sbatch run_stocks.sbatch                      # account si650f26_class, 1 GPU, <= 8 h
```
