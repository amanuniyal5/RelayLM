#!/usr/bin/env bash
# Create or update the `relaylm` conda env.
#   scripts/setup_env.sh cu118   # Ada (GTX 1080 Ti / RTX 2080 Ti, CUDA 11.8)
#   scripts/setup_env.sh cpu     # laptop without a GPU
set -euo pipefail

VARIANT=${1:-cu118}
case "$VARIANT" in
  cu118|cpu) ;;
  *) echo "usage: $0 [cu118|cpu]" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Load it first, e.g. 'source ~/miniforge3/etc/profile.d/conda.sh'." >&2
  exit 1
fi
eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx relaylm; then
  conda env update -n relaylm -f environment.yml
else
  conda env create -f environment.yml
fi
conda activate relaylm

pip install "torch==2.4.1" --index-url "https://download.pytorch.org/whl/${VARIANT}"
pip install -e . --no-deps

python - <<'EOF'
import grpc, torch, transformers
print(f"torch {torch.__version__} (cuda {torch.version.cuda}), "
      f"transformers {transformers.__version__}, grpcio {grpc.__version__}")
EOF
echo "Done. Activate with: conda activate relaylm"
