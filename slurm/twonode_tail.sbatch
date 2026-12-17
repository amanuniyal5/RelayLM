#!/bin/bash
# Tail of a two-node experiment: an agent that starts and stops this node's share of each
# cluster when the head asks (relaylm/twonode.py), and profiles this node for E6. It
# exits when the head disconnects or goes quiet. Submitted by slurm/twonode.sh.
#SBATCH --job-name=relaylm-2n-tail
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/ada_env.sh
trap 'rm -rf "$RELAYLM_CHECKPOINT_DIR" "$RELAYLM_WAL_DIR"' EXIT
: "${TWONODE_DIR:?run this through slurm/twonode.sh}"

echo "tail on $(hostname), job $SLURM_JOB_ID, meeting in $TWONODE_DIR"
gpus=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>&1)
echo "$gpus"
if grep -qi "error" <<< "$gpus"; then    # a broken GPU on this node: fail now, not later
  echo "GPU error on $(hostname); exclude it and submit again" >&2
  exit 1
fi
CONFIG=${CONFIG:-configs/qwen1.5b.toml}
scripts/download_for_config.sh "$CONFIG" > /dev/null
python -m relaylm.twonode agent --dir "$TWONODE_DIR" --profile-config "$CONFIG"
