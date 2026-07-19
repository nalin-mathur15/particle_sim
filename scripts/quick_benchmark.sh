#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${ROOT}/build"

cmake -S "${ROOT}" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD}" -j

python3 "${ROOT}/scripts/benchmark.py" \
  --binary "${BUILD}/particle_sim" \
  --output-dir "${ROOT}/benchmark_results" \
  --n 256,1024 \
  --workloads uniform,clustered,two-temperature,jet \
  --horizons 0.0005,0.001,0.002,0.004 \
  --heap-arities 2,4,8 \
  --cell-factors 0.75,1.0,1.5 \
  --events 20000 \
  --repeats 5 \
  --validate
