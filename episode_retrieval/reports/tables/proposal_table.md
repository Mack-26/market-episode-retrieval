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
