#!/bin/bash
# Phase 0 gate on Ada: coordinator, 3 stages and the standby on one 4-GPU node,
# exchanging heartbeats for 20 seconds.
#   sbatch slurm/one_node.sbatch                      # any 4-GPU node
#   sbatch --constraint=2080ti slurm/one_node.sbatch  # a 2080 Ti node
#SBATCH --job-name=relaylm-1node
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/ada_env.sh

echo "node $(hostname), job $SLURM_JOB_ID, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, ports from $RELAYLM_PORT_BASE"
nvidia-smi --query-gpu=index,name --format=csv,noheader
python -m relaylm.launch --config configs/local.toml --duration "${DURATION:-20}" --check \
  --log-dir "logs/slurm/1node-$SLURM_JOB_ID"
