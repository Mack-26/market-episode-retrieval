# Cross-RAG reproduction

Reproduces the zero-shot results of **Cross-RAG** (Lee et al., 2026, arXiv:2603.14709) on the seven benchmarks in the paper,
using the authors' code (`seunghan96/cross-rag`, pinned to commit `193b28410b7524685e851d65f3f91874d8fc45b7`).
In the main project, its retrieval rule (min-max scaled path, cosine) is a ranking baseline; see `episode_retrieval/baselines/`.

**The authors released no trained weights** (the Drive link in their README points to TS-RAG's folder), so we pretrained the model
ourselves with their settings. Pipeline: prepare neighbours for the pretraining data, pretrain, then zero-shot per dataset.

## Results

Zero-shot, context 512, horizon 64, normalized MSE / MAE, top-k = 15, one run (seed 2021).

| Dataset | MSE ours | MSE paper | MAE ours | MAE paper |
|---|---|---|---|---|
| ETTh1 | 0.3400 | 0.341 | 0.3677 | 0.367 |
| ETTh2 | 0.2460 | 0.243 | 0.3037 | 0.299 |
| ETTm1 | 0.2891 | 0.290 | 0.3203 | 0.319 |
| ETTm2 | 0.1460 | 0.143 | 0.2274 | 0.224 |
| Weather | 0.1448 | 0.144 | 0.1823 | 0.178 |
| Electricity | 0.1128 | 0.112 | 0.2054 | 0.200 |
| Exchange Rate | 0.0712 | 0.064 | 0.1878 | 0.175 |

Six of seven are within 0.003 MSE of the paper (average MSE over the seven: 0.1928 vs 0.191).
**Exchange Rate does not reproduce** (about 11% worse; worse than Chronos-Bolt at 0.0671 and last value at 0.0543). We have not confirmed the cause.
It is the smallest test set, and the weights come from our own training run.
Raw outputs are in `results/` (`zeroshot_crossrag_<dataset>.txt` and `results_<dataset>.json`).
The JSON files also hold the comparison rows from `eval_compare.py`: Chronos-Bolt without retrieval (matches the paper on all seven),
last value, and TS-RAG's mixer on Cross-RAG's neighbours.

## Files

| File | Purpose |
|---|---|
| `setup_env.sh` | clones the authors' code, builds the Python 3.9 environment, downloads base checkpoints and the raw datasets |
| `prep_pretrain.py`, `prep_pretrain.sbatch` | finds 20 nearest neighbours for every pretraining example (the notebook step, run one file at a time to fit in memory) |
| `pretrain.sbatch` | trains Cross-RAG's added layers on a frozen Chronos-Bolt-base (20,000 steps, batch 256, lr 3e-5, AdamW) |
| `run_zeroshot.sbatch` | zero-shot evaluation on one dataset; `EVAL=1` also runs `eval_compare.py` |
| `eval_compare.py` | Cross-RAG vs Chronos-Bolt vs last value vs TS-RAG's mixer on the same test windows |
| `requirements-lock.txt` | exact package versions of our run |
| `results/` | outputs for all seven datasets |

## How to run (Great Lakes, account `si650f26_class`)

Model weights (`*.pth`) and data are not in the repo. Large files go to
`/scratch/si650f26_class_root/si650f26_class/<uniqname>/crossrag`.

**1. Setup (once).** From your home folder:
```bash
cd ~ && bash <path-to-this-folder>/setup_env.sh
```
This creates `~/CROSSRAG-repo` with the environment and copies our scripts into it. It takes a while and about 5 GB of scratch space.

**2. Prepare neighbours (about 3 h on a V100, peak memory about 64 GiB).**
```bash
cd ~/CROSSRAG-repo && sbatch prep_pretrain.sbatch
```
If it runs out of time, submit it again; downloaded and finished files are skipped.

**3. Pretrain (about 1.5 h on an A40, peak memory about 86 GB).** Must finish within one job (no resume).
```bash
sbatch --export=ALL,TRAIN_STEPS=200 --time=00:30:00 pretrain.sbatch   # quick test of speed and memory
sbatch pretrain.sbatch                                                # full run, 20,000 steps
```
The final checkpoint is copied to `cross-rag/checkpoints/pretrain_Chronos_lb512_k15_CrossRAG/best.pth`.

**4. Zero-shot, one dataset at a time.** Batch:
```bash
sbatch --export=ALL,DATASET=ETTh1,EVAL=1 run_zeroshot.sbatch
```
Interactively (ETTh1 takes about 3 minutes; GPU node, see "Running interactively" in `episode_retrieval/README.md`):
```bash
cd ~/CROSSRAG-repo
module load python/3.9.12 cuda/12.1.1 && source .venv/bin/activate
DATASET=ETTh1 EVAL=1 bash run_zeroshot.sbatch
```
`DATASET` is one of `ETTh1 ETTh2 ETTm1 ETTm2 weather exchange_rate electricity`.
Electricity is much larger: `sbatch --mem=128G --time=08:00:00 --export=ALL,DATASET=electricity run_zeroshot.sbatch`.
The first run of each dataset also builds its retrieval database (slower); later runs reuse it.
Copy `cross-rag/results/forecast_evaluation/zeroshot_crossrag_*.txt` and `~/CROSSRAG-repo/results_*.json` into `results/` afterwards.

## Differences from the authors' setup

- **Pretrained ourselves** with the authors' settings (their released data and script arguments); no weights were available.
- **Raw CSVs for Weather, Exchange Rate and Electricity** are rebuilt from TS-RAG's Hugging Face `*_retrieve_*.csv` files by removing the
  neighbour columns (values kept to about 9 significant digits), because the authors' repo does not include them.
- Their notebook is a script that processes one parquet file at a time (identical output); we added the missing `import gc` in `sim_utils`.
- Only `autogluon.timeseries` is installed (their `requirements.txt` fails building spacy); `requirements-lock.txt` lists the versions.
- Their script has two cosmetic bugs: an undefined `lookback_length` (affects only a checkpoint name) and a `model_id` that grows inside a loop.
- Pretraining and evaluation use TS-RAG's pretraining data. Its own 20 neighbours are replaced with Cross-RAG's raw-value retrieval, and zero-shot retrieval searches only the training split (no leakage).

## Caveats

- The learning-rate schedule barely decays: the scheduler steps only at the two save points (`tmax=20`). We kept the authors' behaviour.
- The best checkpoint is simply the final step (20,000); no selection was done. The average loss over steps 10,000-20,000 contained rare large spikes.
- `std: 0.0000` in the result files comes from a single run, not real variance.
- The "TS-RAG mixer on Cross-RAG neighbours" row is **not** TS-RAG as published; it separates better neighbours from better use of neighbours.
- Our Chronos-Bolt and last-value numbers match the TS-RAG reproduction's `baselines_*.json`, which confirms both use the same test windows.
