#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
# One array task = one line of a list file in configs/lists/ (a command relative to the repository root).
# usage (from the repository root, with KWW_DATA_ROOT / KWW_FRAGSET / KWW_SETTING exported, see configs/env.sh):
#   sbatch --array=0-$(( $(wc -l < configs/lists/LIST.txt) - 1 )) slurm/array_job.sbatch configs/lists/LIST.txt
# CPU-only lists (baselines, tree building): add  --gres=gpu:0 --mem=64G  to the sbatch call.
cd "$SLURM_SUBMIT_DIR"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$1")
echo "task ${SLURM_ARRAY_TASK_ID}: $LINE"
eval "${KWW_PYTHON:-python} -u $LINE"
