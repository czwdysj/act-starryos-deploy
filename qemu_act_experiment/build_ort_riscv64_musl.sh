#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/proj57-work/proj57"
. .venv/bin/activate

export PATH="$HOME/proj57-work/proj57/.venv/bin:$HOME/ort-work/riscv64-musl-as-unknown/bin:$PATH"

cd "$HOME/ort-work/onnxruntime"

./build.sh \
  --config MinSizeRel \
  --parallel \
  --build_shared_lib \
  --rv64 \
  --riscv_toolchain_root="$HOME/ort-work/riscv64-musl-as-unknown" \
  --skip_tests \
  --compile_no_warning_as_error \
  --cmake_extra_defines \
    CMAKE_POSITION_INDEPENDENT_CODE=ON
