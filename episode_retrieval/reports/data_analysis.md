# Data analysis: intraday episode retrieval (SI 650)

## A. Dataset summary

| ticker | first_valid_ts | last_valid_ts | n_raw_rows | n_valid_5min_bars | n_missing_5min_bars | missing_5min_pct | n_duplicate_timestamps | n_excluded_invalid_rows | n_complete_sessions | n_sessions | n_episodes_60min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AAPL | 2022-03-07 09:30 | 2026-10-07 15:59 | 434,285 | 89,136 | 396 | 0.44 | 0 | 19 | 880 | 1,152 | 58,372 |
| MSFT | 2022-03-07 09:30 | 2026-10-07 15:59 | 434,155 | 89,162 | 370 | 0.41 | 0 | 16 | 891 | 1,152 | 58,647 |
| NVDA | 2022-03-07 09:30 | 2026-10-07 15:50 | 434,527 | 89,141 | 391 | 0.44 | 0 | 30 | 876 | 1,152 | 58,494 |
| AMZN | 2022-03-07 09:30 | 2026-10-07 15:59 | 434,106 | 89,094 | 438 | 0.49 | 0 | 13 | 862 | 1,152 | 58,332 |
| GOOGL | 2022-03-07 09:32 | 2026-10-07 15:59 | 432,952 | 89,137 | 395 | 0.44 | 0 | 9 | 884 | 1,152 | 58,296 |
| TSLA | 2022-03-07 09:30 | 2026-10-07 15:59 | 434,610 | 89,128 | 404 | 0.45 | 0 | 44 | 880 | 1,152 | 58,310 |
| AMD | 2022-03-07 09:30 | 2026-10-07 15:59 | 434,324 | 89,161 | 371 | 0.41 | 0 | 25 | 901 | 1,152 | 59,201 |
| AVGO | 2022-03-07 09:30 | 2026-10-07 15:53 | 421,056 | 89,090 | 442 | 0.49 | 0 | 18 | 845 | 1,152 | 57,639 |
| NFLX | 2022-03-07 09:30 | 2026-10-07 15:59 | 420,491 | 89,094 | 438 | 0.49 | 0 | 22 | 855 | 1,152 | 58,037 |
| JPM | 2022-03-07 09:30 | 2026-10-07 15:59 | 424,639 | 89,120 | 412 | 0.46 | 0 | 1 | 867 | 1,152 | 58,212 |
| BAC | 2022-03-07 09:30 | 2026-10-07 15:59 | 431,301 | 88,986 | 546 | 0.61 | 0 | 0 | 862 | 1,152 | 58,314 |
| XOM | 2022-03-07 09:30 | 2026-10-07 15:58 | 430,530 | 89,152 | 380 | 0.42 | 0 | 0 | 891 | 1,152 | 58,319 |
| WMT | 2022-03-07 09:30 | 2026-10-07 15:59 | 426,821 | 89,141 | 391 | 0.44 | 0 | 0 | 889 | 1,152 | 58,465 |
| COST | 2022-03-07 09:31 | 2026-10-07 15:59 | 396,777 | 88,983 | 549 | 0.61 | 0 | 8 | 788 | 1,152 | 56,054 |
| ORCL | 2022-03-07 09:32 | 2026-10-07 15:59 | 424,702 | 89,094 | 438 | 0.49 | 0 | 16 | 851 | 1,152 | 57,917 |
| INTC | 2022-03-07 09:34 | 2026-10-07 15:58 | 433,100 | 89,100 | 432 | 0.48 | 0 | 22 | 851 | 1,152 | 58,038 |
| QQQ | 2022-03-07 09:30 | 2026-10-07 15:59 | 432,879 | 89,168 | 364 | 0.41 | 0 | 63 | 909 | 1,152 | 58,921 |
| SPY | 2022-03-07 09:32 | 2026-10-07 15:59 | 436,151 | 89,184 | 348 | 0.39 | 0 | 36 | 911 | 1,152 | 58,898 |
| IWM | 2022-03-07 09:30 | 2026-10-07 15:59 | 430,015 | 89,167 | 365 | 0.41 | 0 | 19 | 905 | 1,152 | 58,947 |
| ALL | 2022-03-07 09:30 | 2026-10-07 15:59 | 8,147,421 | 1,693,238 | 7,870 | 0.46 | 0 | 361 | 16,598 | 21,888 | 1,107,413 |

## B. Dataset characteristics

Query-window ablation (future horizon fixed at 60 minutes):

| query_minutes | query_bars | horizon_minutes | n_windows_theoretical_full_calendar | n_windows_all_bins_observed | n_episodes_after_quality_policy | train | val | test | embargo_purged |
|---|---|---|---|---|---|---|---|---|---|
| 30 | 6 | 60 | 1,329,012 | 1,254,766 | 1,254,766 | 771,979 | 271,378 | 209,134 | 2,275 |
| 60 | 12 | 60 | 1,197,684 | 1,109,454 | 1,109,454 | 682,408 | 239,942 | 185,063 | 2,041 |
| 120 | 24 | 60 | 935,028 | 833,529 | 833,529 | 512,335 | 180,301 | 139,310 | 1,583 |

Episodes by ticker and split (primary 60-minute query):

| ticker | train | val | test | embargo |
|---|---|---|---|---|
| AAPL | 36,112 | 12,631 | 9,629 | 110 |
| AMD | 36,597 | 12,704 | 9,900 | 110 |
| AMZN | 36,075 | 12,637 | 9,620 | 110 |
| AVGO | 35,254 | 12,509 | 9,876 | 86 |
| BAC | 35,876 | 12,639 | 9,799 | 110 |
| COST | 34,442 | 12,140 | 9,472 | 108 |
| GOOGL | 35,926 | 12,657 | 9,713 | 110 |
| INTC | 36,137 | 12,358 | 9,543 | 110 |
| IWM | 36,274 | 12,776 | 9,897 | 110 |
| JPM | 35,710 | 12,671 | 9,831 | 103 |
| MSFT | 36,261 | 12,551 | 9,835 | 110 |
| NFLX | 35,718 | 12,672 | 9,647 | 110 |
| NVDA | 35,978 | 12,760 | 9,756 | 110 |
| ORCL | 35,657 | 12,610 | 9,650 | 110 |
| QQQ | 36,172 | 12,837 | 9,912 | 110 |
| SPY | 36,121 | 12,780 | 9,997 | 110 |
| TSLA | 35,929 | 12,631 | 9,750 | 106 |
| WMT | 35,874 | 12,813 | 9,778 | 110 |
| XOM | 36,295 | 12,566 | 9,458 | 98 |
| ALL | 682,408 | 239,942 | 185,063 | 2,041 |

## C. Descriptive statistics (pooled across tickers)

Per-ticker rows are in `reports/tables/descriptive_stats.csv`. Future 60-minute returns come from overlapping episodes (stride 1 bar), so observations are strongly dependent.

| variable | count | mean | std | min | q01 | q05 | q25 | q50 | q75 | q95 | q99 | max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ret_5m | 1,666,388 | 3.864e-06 | 0.001845 | -0.04624 | -0.005354 | -0.002701 | -0.0007511 | 0 | 0.0007691 | 0.002654 | 0.005274 | 0.04899 |
| abs_ret_5m | 1,666,388 | 0.001185 | 0.001414 | 0 | 0 | 6.266e-05 | 0.000332 | 0.00076 | 0.001516 | 0.003708 | 0.006744 | 0.04899 |
| log_range | 1,693,238 | 0.002218 | 0.00207 | 0 | 0.0003023 | 0.0005037 | 0.0009979 | 0.001624 | 0.002703 | 0.005888 | 0.01037 | 0.05629 |
| range_over_prev_close | 1,666,388 | 0.002147 | 0.001894 | 0 | 0.0003018 | 0.0005019 | 0.0009906 | 0.001606 | 0.002649 | 0.005592 | 0.009484 | 0.05748 |
| volume | 1,693,238 | 1.507e+04 | 3.218e+04 | 1 | 203 | 705 | 3185 | 7076 | 1.531e+04 | 5.238e+04 | 1.347e+05 | 4.754e+06 |
| log_volume | 1,693,238 | 8.816 | 1.301 | 0.6931 | 5.318 | 6.56 | 8.067 | 8.865 | 9.637 | 10.87 | 11.81 | 15.37 |
| rolling_vol | 1,534,318 | 0.001379 | 0.001076 | 0 | 0.0002335 | 0.0003732 | 0.0006995 | 0.001085 | 0.001708 | 0.00336 | 0.005461 | 0.02718 |
| fut_cum_ret_60m | 1,107,413 | 4.144e-05 | 0.005401 | -0.0791 | -0.01535 | -0.008097 | -0.002397 | 0.0001256 | 0.002527 | 0.007874 | 0.01477 | 0.1266 |

## E. Proposal-ready table

| Item | Value |
|---|---|
| Data source | HF Data Library (hfdatalibrary.com), 'clean' 1-minute OHLCV built from IEX Exchange HIST; CC BY 4.0, DOI 10.5281/zenodo.19501604 |
| Ticker universe | 19 of 20 requested: AAPL, MSFT, NVDA, AMZN, GOOGL, TSLA, AMD, AVGO, NFLX, JPM, BAC, XOM, WMT, COST, ORCL, INTC, QQQ, SPY, IWM (unavailable: META) |
| Date range | 2022-03-07 to 2026-10-07 (1152 NYSE sessions) |
| Bar interval | 5-minute bars aggregated from 1-minute bars, 09:30-16:00 ET regular hours |
| Valid 5-minute bars | 1,693,238 (99.54% of expected bars) |
| Complete episodes (60-min query + 60-min future) | 1,109,454 |
| Split counts (train / val / test) | 682,408 / 239,942 / 185,063 (+2,041 embargo-purged) |
| Split dates | train: 2022-03-07 to 2024-12-31; val: 2025-01-01 to 2025-12-31; test: 2026-01-01 to 2026-10-07 |
| Relevance label (planned) | RMSE between query and candidate 12-step future cumulative log-return trajectories; grades 3/2/1/0 at train-only distance quantiles [0.05, 0.15, 0.35]; candidates restricted to episodes whose outcome is known at query time |
| Relevance-label distribution (sampled pairs) | train queries: grade 3 = 5.0%, grade 2 = 10.0%, grade 1 = 20.0%, grade 0 = 65.0%; val queries: grade 3 = 7.2%, grade 2 = 12.2%, grade 1 = 22.2%, grade 0 = 58.4%; test queries: grade 3 = 7.3%, grade 2 = 12.1%, grade 1 = 21.9%, grade 0 = 58.6% |
