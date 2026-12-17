#!/bin/bash
# The live demo as a batch job (output in the job log): one long generation streamed while
# a stage and then the coordinator are killed, checked against a fault-free run.
#   sbatch --constraint=2080ti slurm/demo.sbatch
#   sbatch --constraint=2080ti slurm/demo.sbatch --strategy A --kill stage2 --at 40
# Arguments go to scripts/demo.py (default: strategy C, stage1 at token 20, coordinator at 60).
#SBATCH --job-name=relaylm-demo
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/ada_env.sh
trap 'rm -rf "$RELAYLM_CHECKPOINT_DIR" "$RELAYLM_WAL_DIR"' EXIT

echo "node $(hostname), job $SLURM_JOB_ID, ports from $RELAYLM_PORT_BASE"
nvidia-smi --query-gpu=index,name --format=csv,noheader
CONFIG=${CONFIG:-configs/qwen1.5b.toml}
scripts/download_for_config.sh "$CONFIG" > /dev/null
if [[ $# -eq 0 ]]; then
  set -- --strategy C --kill stage1 --at 20 --kill coordinator --at 60
fi
python scripts/demo.py --config "$CONFIG" "$@"
