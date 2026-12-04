#!/bin/bash
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=48:00:00
# Language-editor supervised stage: 4 GPUs, data parallel. One array task = one line of configs/lists/train_sft_qwen.txt (arguments of train/train_sft_qwen.py).
cd "$SLURM_SUBMIT_DIR"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$1")
echo "task ${SLURM_ARRAY_TASK_ID}: $LINE"
eval "${KWW_TORCHRUN:-torchrun} --standalone --nproc_per_node=4 train/train_sft_qwen.py $LINE"
