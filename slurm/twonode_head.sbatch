#!/bin/bash
# Head of a two-node experiment: the coordinator, its share of the workers and the
# experiment itself. Submitted by slurm/twonode.sh, which sets TWONODE_DIR and the GPUs.
#SBATCH --job-name=relaylm-2n-head
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/ada_env.sh
trap 'rm -rf "$RELAYLM_CHECKPOINT_DIR" "$RELAYLM_WAL_DIR"' EXIT
: "${TWONODE_DIR:?run this through slurm/twonode.sh}"

echo "head on $(hostname), job $SLURM_JOB_ID, ports from $RELAYLM_PORT_BASE, meeting in $TWONODE_DIR"
gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>&1)
echo "$gpus"
if grep -qi "error" <<< "$gpus"; then    # a broken GPU on this node: fail now, not later
  echo "GPU error on $(hostname); exclude it and submit again" >&2
  exit 1
fi
CONFIG=${CONFIG:-configs/qwen1.5b.toml}
scripts/download_for_config.sh "$CONFIG" > /dev/null
python scripts/experiments.py "$@" --config "$CONFIG" --peer-dir "$TWONODE_DIR"
