#!/bin/bash
# Round 5: several hybrid_eval.py tasks inside one job (the class account runs only ~2 jobs at a time).
# Usage: IDX="2 3 4 5 6" [SET=e23] NS="50 100 200" sbatch run_r5_hybrid_par.sbatch
#SBATCH --job-name=lr-r5-hybp
#SBATCH --account=si650f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/learned_retriever/logs/%x-%j.out

set -uo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for i in ${IDX}; do
  SLURM_ARRAY_TASK_ID=$i bash ~/learned_retriever/run_r5_hybrid.sbatch > ~/learned_retriever/logs/lr-r5-hybp-${SET:-e22}-$i.out 2>&1 &
done
wait
echo all done
