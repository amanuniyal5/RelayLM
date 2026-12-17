#!/usr/bin/env bash
# Regenerate relaylm/rpc/*_pb2*.py from proto/. Run after editing the .proto file and
# commit the generated files with it.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m grpc_tools.protoc -I proto \
  --python_out=. --grpc_python_out=. --pyi_out=. \
  proto/relaylm/rpc/relaylm.proto
echo "generated relaylm/rpc/relaylm_pb2.py, relaylm_pb2_grpc.py, relaylm_pb2.pyi"
