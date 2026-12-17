# Source this on Ada (login or compute node) to get the RelayLM environment:
#   source scripts/ada_env.sh
# The conda env lives in home (on every node). Model weights don't fit in home's quota:
# compute nodes cache them on node-local /scratch (they have internet; /share1 is not
# mounted there), the login node on /share1.
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate relaylm
export PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1          # job logs show progress as it happens
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export HF_HOME="/scratch/$USER/hf_cache"
  export RELAYLM_PORT_BASE=$((20000 + SLURM_JOB_ID % 20000))
  # Strategy B checkpoints and the coordinator's log go on node-local disk: home is NFS,
  # where fsync is slow and "local disk" would not mean local.
  export RELAYLM_CHECKPOINT_DIR="/scratch/$USER/relaylm-ckpt/$SLURM_JOB_ID"
  export RELAYLM_WAL_DIR="/scratch/$USER/relaylm-wal/$SLURM_JOB_ID"
else
  export HF_HOME="/share1/$USER/hf_cache"
fi
mkdir -p "$HF_HOME"
