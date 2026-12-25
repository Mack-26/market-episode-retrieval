#!/bin/bash
# The single frozen test pass (configs in runs/rr/frozen_test.json, chosen on val only). Run once from the login node:
#   bash run_test_pass.sh
# 1. LambdaMART: refit the 6 frozen val-A picks on the fit pool, score the test pools      (CPU)
# 2. Cross-encoder: score the test pools with the 6 saved checkpoints                     (GPU)
# 3. facets.py --split test with the rerankers as extras (after 1 and 2)                  (CPU)
# 4. TS-RAG plug-in variants on test                                                       (GPU, independent)
# Refuses to start if any sha256 in the frozen file no longer matches, or if test outputs already exist.
set -euo pipefail
cd ~/learned_retriever
FZ=runs/rr/frozen_test.json
FD=runs/rr/final_test
[ -e "$FD" ] && { echo "refusing: $FD exists (the test pass runs once)"; exit 1; }
[ -e ~/TS-RAG-repo/results_plugin/summary_test.txt ] && { echo "refusing: plug-in test summary exists"; exit 1; }
~/SI650_intraday_retrieval/.venv/bin/python - "$FZ" <<'EOF'
import hashlib, json, sys
from pathlib import Path
fz = json.loads(Path(sys.argv[1]).read_text())
bad = [f for f, h in fz["sha256"].items() if hashlib.sha256(Path(f).expanduser().read_bytes()).hexdigest() != h]
assert not bad, f"changed since freeze: {bad}"
print("frozen hashes OK:", len(fz["sha256"]), "files")
EOF
mkdir -p logs
export I_AM_ALLOWED_TO_SCORE_TEST=yes

J1=$(sbatch --parsable --export=ALL -A si650f26_class -p standard -c 12 --mem=120G -t 04:00:00 -J test-lmart \
  -o logs/test-lmart-%j.out --wrap "cd ~/learned_retriever; OMP_NUM_THREADS=2 ~/venvs/rr/bin/python -u \
  rr_lambdamart.py runs/rr/features runs/rr/lmart --frozen $FZ --final-dir $FD")

J2=$(sbatch --parsable --export=ALL -A si650f26_class -p gpu --gpus=1 -c 4 --mem=48G -t 03:00:00 -J test-xenc \
  -o logs/test-xenc-%j.out --wrap "module load python/3.9.12; cd ~/learned_retriever; \
  for r in \$(~/SI650_intraday_retrieval/.venv/bin/python -c 'import json;print(\" \".join(json.load(open(\"$FZ\"))[\"crossencoder_runs\"]))'); do \
  ~/TS-RAG-repo/.venv/bin/python -u rr_crossenc.py ~/SI650_intraday_retrieval runs/rr/features runs/rr/xenc \
  --score-from \$r --final-dir $FD || exit 1; done")

J3=$(sbatch --parsable --export=ALL --dependency=afterok:$J1:$J2 -A si650f26_class -p standard -c 2 --mem=48G \
  -t 02:00:00 -J test-facets -o logs/test-facets-%j.out --wrap "cd ~/learned_retriever; \
  ~/SI650_intraday_retrieval/.venv/bin/python -u facets.py ~/SI650_intraday_retrieval ~/TS-RAG-repo/results_episode \
  runs $FD/facets --split test \
  --extra 'LambdaMART aware=$FD/rr_lmart_aware_original_s0/scores.parquet' \
  --extra 'LambdaMART blind=$FD/rr_lmart_blind_original_s0/scores.parquet' \
  --extra 'Cross-encoder=$FD/rr_xenc_original_s0/scores.parquet'")

J4=$(SPLIT=test sbatch --parsable --export=ALL /tmp/run_plugin_gpu.sbatch)

echo "lmart $J1 | xenc $J2 | facets $J3 (after $J1,$J2) | tsrag-plugin $J4"
echo "lmart $J1 | xenc $J2 | facets $J3 | tsrag-plugin $J4 | $(date)" >> runs/rr/test_pass_jobs.txt
