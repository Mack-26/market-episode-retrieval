# Learned retriever and next-hour forecasting

Code, final result tables and report figures for the learned episode retriever, and for the follow-up question
of whether retrieved episodes help forecast the next hour. Data stays on Great Lakes; everything here reads it
from `~/SI650_intraday_retrieval/data/processed/` and writes run outputs under `~/learned_retriever/runs/`.

All model choices were made on the 2025 validation split. The 2026 test split was scored twice in total, once
for the retrieval finalists and once for the forecasting finalists, with the configurations fixed beforehand.

## Main results (test, 2026)

**Ranking (nDCG@10).** The learned retriever beats BM25, TS-RAG and Cross-RAG under the original labels
(0.271 vs 0.218 / 0.199 / 0.171), but a ranker that ignores the query and puts candidates with a flat
already-known next hour first scores 0.384. Under the scale-free labels a "typical shape" ordering does the
same (0.265). Both label sets reward a fixed candidate ordering more than query matching
(`figures/fig_ndcg_priors.png`, `figures/fig_label_volatility.png`).

**Forecasting the next hour** (energy-score skill against a 1,000-path climatology, 8,000 test queries):

| Forecaster | All | Most volatile quarter |
|---|---|---|
| Vol forecast + Gaussian/mixture path | +0.042 | +0.048 |
| Retrieved futures rescaled by the vol forecast, mixed 50/50 with the above | +0.041 | +0.048 |
| Random past futures rescaled by the vol forecast | +0.038 | +0.046 |
| Learned retriever, rescaled | +0.036 | +0.043 |
| Learned retriever, raw top-50 futures | +0.021 | +0.028 |
| TS-RAG retriever, raw | -0.008 | -0.000 |
| Cross-RAG retriever, raw | -0.024 | -0.007 |

- The size of the next hour's move is predictable (rank correlation 0.81 for the best vol model, 0.80 for the
  learned retriever's top 50, 0.39 for TS-RAG, 0.04 for Cross-RAG).
- Once retrieved futures are rescaled by a vol forecast, which retriever produced them stops mattering, and
  they are no better than random past futures. The useful ingredient is the volatility forecast.
- No method predicts direction better than always guessing "up".

## Files

Retriever (ranking):
- `train.py`: MLP encoder over the 12 observed bars plus decision-time context features; listwise loss on graded
  future-path relevance; early stopping on a train-dev split; `--score-from` re-scores a saved model on new pools.
- `evaluate.py`: nDCG@k / Recall@k on the fixed 1,000-query pools, by volatility quartile, with paired CIs.
- `forecast_eval.py`, `retrieval_metrics.py`, `make_es_pool.py`: retrieved futures as a forecast (energy
  score, CRPS, coverage, point metrics) on a separate pool of 8,000 queries per split.
- `r4_common.py`, `r4_confirm.py`, `make_final_tables.py`: the comparisons and tables for the retrieval test run.

Forecasting:
- `vol_baselines.py`, `vol_online.py`: realised-vol, EWMA, HAR, time-of-day and gradient-boosted vol forecasts,
  fitted on train only.
- `law_common.py`, `law_eval.py`, `weighted_eval.py`: parametric and retrieval-based path forecasts scored as
  whole distributions.
- `make_frozen.py`, `phase2_final.py`, `p2_refs.py`: the fixed configurations (`results/phase2_frozen.json`) and
  the single test scoring with the reference rows.
- `direction_eval.py`: the direction tests.

Labels:
- `label_qc.py`, `label_shift.py`: what the relevance labels reward (share of relevant candidates by query and
  candidate volatility) and why val/test pools have more relevant candidates than train pools.

Slurm: `run_experiments.sbatch` and `run_round4.sbatch` (training), `run_final_*.sbatch` (retrieval test run),
`run_r5_vol.sbatch` (vol models), `run_r7_test.sbatch` (forecasting test run). They use the course account and
assume the Great Lakes layout above.

Results and figures: `results/` holds the final tables (no market data); `make_report_figures.py` rebuilds
`figures/` from them.
