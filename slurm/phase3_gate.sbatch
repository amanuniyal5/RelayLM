#!/bin/bash
# Phase 3 gate on one 4-GPU node: strategies A, B and C under kill -9, coordinator kill -9
# with the write-ahead log, and a run behind the delay/drop proxy.
#   sbatch --constraint=2080ti slurm/phase3_gate.sbatch
#   sbatch --nodelist=<untagged 4-GPU node> slurm/phase3_gate.sbatch   # GTX 1080 Ti
#   CONFIG=configs/local.toml sbatch ...                               # Qwen2.5-0.5B
# Extra arguments go to the gate, e.g. sbatch slurm/phase3_gate.sbatch --seed 2
#SBATCH --job-name=relaylm-phase3
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/ada_env.sh
trap 'rm -rf "$RELAYLM_CHECKPOINT_DIR" "$RELAYLM_WAL_DIR"' EXIT

echo "node $(hostname), job $SLURM_JOB_ID, ports from $RELAYLM_PORT_BASE"
nvidia-smi --query-gpu=index,name --format=csv,noheader
CONFIG=${CONFIG:-configs/qwen1.5b.toml}
scripts/download_for_config.sh "$CONFIG" > /dev/null
python scripts/phase3_gate.py --config "$CONFIG" "$@"
