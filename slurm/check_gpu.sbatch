#!/bin/bash
# Environment check + golden outputs on one GPU.
#   RTX 2080 Ti: sbatch --constraint=2080ti slurm/check_gpu.sbatch
#   GTX 1080 Ti: sbatch --nodelist=<untagged node> slurm/check_gpu.sbatch
# Optional: MODEL=Qwen/Qwen2.5-1.5B REVISION=8faed761d45a263340a0528343f099c05c9a4323 sbatch ...
#SBATCH --job-name=relaylm-check
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/ada_env.sh

echo "node $(hostname), job $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python scripts/check_env.py
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B}
REVISION=${REVISION:-main}
scripts/download_model.sh "$MODEL" "$REVISION" > /dev/null   # cached on this node's /scratch
python scripts/make_golden.py --model "$MODEL" --revision "$REVISION" --device cuda
