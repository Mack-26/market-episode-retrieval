#!/bin/bash
# One bar-size x query-length configuration of the SI650 episode task, end to end:
#   SI650 pipeline (preprocess -> episodes -> labels) rebuilt from the raw 1-min data with
#   bars.interval_minutes = BAR and query = horizon = Q bars, then scale/time-free labels,
#   TS-RAG + BM25 scores, evaluate_rankings.py, and the full ablation suite (context features +
#   feature screen, candidate age, retrieval as forecast, classic IR models). All data stays on node-local $TMPDIR; only the
#   small result files are copied to ~/TS-RAG-repo/results_agg/b<BAR>m_q<Q>/.
# Usage: sbatch --export=ALL,BAR=1,Q=5 run_agg_config.sbatch
#SBATCH --job-name=agg
#SBATCH --account=si650f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/TS-RAG-repo/logs/%x-%j.out

set -euo pipefail
BAR=${BAR:?set BAR (minutes per bar)}
Q=${Q:?set Q (bars per query; horizon = Q bars)}
SI=$HOME/SI650_intraday_retrieval
REPO=$HOME/TS-RAG-repo
WORK=${TMPDIR:-/tmp}/agg_${SLURM_JOB_ID}
TAG=$(printf "q%02d_h%02d" $Q $Q)
OUT=$REPO/results_agg/b${BAR}m_q${Q}
SIPY=$SI/.venv/bin/python
mkdir -p $WORK/res $OUT
echo "config: ${BAR}-min bars, ${Q}-bar query and horizon ($((BAR * Q)) min each), tag $TAG"

# Config copy: same settings as the project config except bar size / lengths, and every
# output path (processed data, metadata, reports) redirected to $WORK.
$SIPY - <<EOF
import yaml
cfg = yaml.safe_load(open("$SI/configs/config.yaml"))
cfg["paths"].update(processed_dir="$WORK/processed", metadata_dir="$WORK/metadata", reports_dir="$WORK/reports")
cfg["bars"]["interval_minutes"] = $BAR
cfg["episodes"].update(primary_query_bars=$Q, horizon_bars=$Q, ablation_query_bars=[$Q])
cfg["labels"]["query_bars"] = $Q
yaml.safe_dump(cfg, open("$WORK/config.yaml", "w"), sort_keys=False)
EOF

cd $SI
$SIPY -m src.preprocess_data --config $WORK/config.yaml
$SIPY -m src.build_episodes --config $WORK/config.yaml --query-bars $Q --horizon-bars $Q
$SIPY -m src.build_relevance_labels --config $WORK/config.yaml
$SIPY $REPO/scalefree_labels.py $SI --processed-dir $WORK/processed --tag $TAG

if [ "$BAR" = 5 ] && [ "$Q" = 12 ]; then  # the project's own config: the rebuild must match it
    $SIPY - <<EOF
import pandas as pd
for s in ["q12_h12", "q12_h12_scalefree"]:
    a = pd.read_parquet("$SI/data/processed/labels/" + s + "/labels.parquet")
    b = pd.read_parquet("$WORK/processed/labels/" + s + "/labels.parquet")
    assert a[["query_id", "candidate_id", "grade"]].equals(b[["query_id", "candidate_id", "grade"]]), s
    print("rebuild matches existing labels:", s)
EOF
fi

module load python/3.9.12 cuda/12.1.1
export HF_HOME=$WORK/hf_cache
nvidia-smi --query-gpu=name,memory.total --format=csv
$REPO/.venv/bin/python $REPO/tsrag_episode_retrieval.py $SI $WORK/res --processed-dir $WORK/processed --tag $TAG
$SIPY $REPO/bm25_episode_retrieval.py $SI $WORK/res --processed-dir $WORK/processed --tag $TAG
$SIPY $REPO/evaluate_rankings.py $SI $WORK/res --processed-dir $WORK/processed --tag $TAG

# full ablation suite on this configuration
$SIPY $REPO/build_context_features.py $SI --processed-dir $WORK/processed --tag $TAG --bar $BAR
$SIPY $REPO/screen_features.py $SI $WORK/res --processed-dir $WORK/processed --tag $TAG
for s in candidate_age retrieval_forecast retrieval_models; do
    $SIPY $REPO/$s.py $SI $WORK/res --processed-dir $WORK/processed --tag $TAG
done

cp $WORK/res/{per_query_original.csv,per_query_scalefree.csv,ranking_summary.json} $OUT/
cp $WORK/res/{feature_screen_original.csv,feature_screen_scalefree.csv} $OUT/
cp $WORK/res/{candidate_age_relevance.csv,candidate_age_ranking.csv,retrieval_forecast.csv} $OUT/
cp $WORK/res/{retrieval_models_per_query_original.csv,retrieval_models_per_query_scalefree.csv} $OUT/
cp $WORK/processed/episodes/$TAG/build_info.json $OUT/episodes_build_info.json
cp $WORK/processed/labels/$TAG/label_config.json $OUT/label_config.json
cp $WORK/processed/labels/${TAG}_scalefree/label_config.json $OUT/label_config_scalefree.json
cp $WORK/metadata/preprocess/bars_summary.csv $OUT/
rm -rf $WORK
