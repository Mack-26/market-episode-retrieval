# SI 650: Intraday market episode retrieval

Does a retriever trained on future-outcome similarity rank historical 60-minute stock episodes better than conventional similarity?

| Folder | Contents | How to run |
|---|---|---|
| `episode_retrieval/` | data pipeline, episodes, labels, baselines, evaluation code | `episode_retrieval/README.md` |
| `crossrag_reproduction/` | Cross-RAG training and zero-shot evaluation | `crossrag_reproduction/README.md` |
| `tsrag_reproduction/` | TS-RAG reproduction, stock baselines, ablations | `tsrag_reproduction/RESULTS.md` (§17) |
| `learned_retriever/` | learned retriever, forecasting, final tables | `learned_retriever/README.md` |

All code runs on Great Lakes (account `si650f26_class`). Data and model weights are not in the repo.
`episode_retrieval/README.md` covers getting an interactive session and running the pipeline. 
## Data

The raw 1-minute bars come from HF Data Library and are not included in this repository (license terms), and neither are the 5-minute bars and labels derived from them. To reproduce the results, put your own key in `HFDATALIBRARY_API_KEY` (or in `~/.config/hfdatalibrary/api_key`), run `data_processing/src/download_data.py`, then follow `episode_retrieval/README.md` to build the bars, episodes and labels. Per-query metrics and figures for every reported run are included under each folder's `results/` and `figures/`.
