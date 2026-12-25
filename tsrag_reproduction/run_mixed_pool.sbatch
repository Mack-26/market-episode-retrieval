#!/bin/bash
# Mixed-duration pool: SI650 episodes for several query lengths from one bar size (horizon = query
# length each), then mixed_pool.py (labels, rankers, evaluation). Data stays on $TMPDIR; results
# go to ~/TS-RAG-repo/results_mixed/b<BAR>m/.
# Usage: sbatch --export=ALL,BAR=5,QS="3 6 12 24" run_mixed_pool.sbatch
#SBATCH --job-name=mixed
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
BAR=${BAR:?set BAR (minutes per bar)}
QS=${QS:?set QS (query lengths in bars, space-separated)}
SI=$HOME/SI650_intraday_retrieval
REPO=$HOME/TS-RAG-repo
WORK=${TMPDIR:-/tmp}/mixed_${SLURM_JOB_ID}
OUT=$REPO/results_mixed/b${BAR}m
SIPY=$SI/.venv/bin/python
mkdir -p $WORK $OUT
echo "mixed pool: ${BAR}-min bars, query lengths (bars): $QS"

$SIPY - <<EOF
import yaml
cfg = yaml.safe_load(open("$SI/configs/config.yaml"))
cfg["paths"].update(processed_dir="$WORK/processed", metadata_dir="$WORK/metadata", reports_dir="$WORK/reports")
cfg["bars"]["interval_minutes"] = $BAR
yaml.safe_dump(cfg, open("$WORK/config.yaml", "w"), sort_keys=False)
EOF

cd $SI
$SIPY -m src.preprocess_data --config $WORK/config.yaml
for Q in $QS; do
    $SIPY -m src.build_episodes --config $WORK/config.yaml --query-bars $Q --horizon-bars $Q
done

module load python/3.9.12 cuda/12.1.1
export HF_HOME=$WORK/hf_cache
nvidia-smi --query-gpu=name,memory.total --format=csv
time $REPO/.venv/bin/python $REPO/mixed_pool.py $WORK/processed $WORK/res --bar $BAR --q $QS

cp $WORK/res/{per_query_mixed.csv,mixed_summary.json} $OUT/
rm -rf $WORK
