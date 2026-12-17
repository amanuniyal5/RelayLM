#!/bin/bash
# Phase 4 experiments on one 4-GPU node (results/experiments/<exp>/<host>_<gpu>.csv).
#   sbatch --constraint=2080ti slurm/experiment.sbatch e1
#   sbatch --constraint=2080ti --time=03:00:00 slurm/experiment.sbatch e2 --contexts 256,4096
#   CONFIG=configs/local.toml sbatch ... e4                            # Qwen2.5-0.5B
# Arguments after the experiment name go to scripts/experiments.py.
#SBATCH --job-name=relaylm-exp
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/ada_env.sh
trap 'rm -rf "$RELAYLM_CHECKPOINT_DIR" "$RELAYLM_WAL_DIR"' EXIT

echo "node $(hostname), job $SLURM_JOB_ID, ports from $RELAYLM_PORT_BASE"
nvidia-smi --query-gpu=index,name --format=csv,noheader
CONFIG=${CONFIG:-configs/qwen1.5b.toml}
scripts/download_for_config.sh "$CONFIG" > /dev/null
python scripts/experiments.py "$@" --config "$CONFIG"
