#!/usr/bin/env bash
# Rebuild demo/data/ (demo_data.npz, demo_meta.json). The files hold episode data, so they are not in git.
#
# Usage:  demo/rebuild_data.sh [ssh-host]        (default host: greatlakes)
#
# Needs, on the host: the SI650 data (~/SI650_intraday_retrieval), the TS-RAG episode scores
# (~/TS-RAG-repo/results_episode), the final learned-retriever run, and a copy of learned_retriever/.
# The export needs ~32 GB RAM, so it runs as a Slurm job; this script waits for it, then copies the files down.
set -euo pipefail

HOST="${1:-greatlakes}"
ACCOUNT="${SLURM_ACCOUNT:-si650f26_class}"
RUN="${RUN_DIR:-~/learned_retriever/runs/final/r4_symctx_orglv_original_s0}"
OUT="~/learned_retriever/demo_export"
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "Submitting the export job on $HOST ..."
JOB=$(ssh "$HOST" "cd ~/learned_retriever && sbatch --parsable -A $ACCOUNT -p standard -c 4 --mem=32G -t 01:00:00 \
  -J demo_export -o demo_export_%j.out \
  --wrap='~/SI650_intraday_retrieval/.venv/bin/python demo_export.py ~/SI650_intraday_retrieval \
          ~/TS-RAG-repo/results_episode $RUN $OUT'")
echo "Job $JOB submitted; waiting for it to finish ..."

while ssh "$HOST" "squeue -h -j $JOB" | grep -q .; do sleep 60; done
STATE=$(ssh "$HOST" "sacct -n -X -j $JOB -o State" | tr -d ' ')
[ "$STATE" = "COMPLETED" ] || { echo "Export job ended as $STATE; see ~/learned_retriever/demo_export_$JOB.out"; exit 1; }

mkdir -p "$HERE/data"
scp "$HOST:$OUT/demo_data.npz" "$HOST:$OUT/demo_meta.json" "$HERE/data/"
echo "Done: $HERE/data/ rebuilt. Run the demo with: streamlit run demo/app.py"
