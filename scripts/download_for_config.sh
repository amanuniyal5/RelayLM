#!/usr/bin/env bash
# Download the model a config names, at its pinned revision, into $HF_HOME.
#   scripts/download_for_config.sh configs/qwen1.5b.toml
set -euo pipefail
read -r MODEL REVISION < <(python -c "
import sys; from relaylm import config as c
m = c.load(sys.argv[1]).model; print(m.name, m.revision)" "$1")
exec "$(dirname "$0")/download_model.sh" "$MODEL" "$REVISION"
