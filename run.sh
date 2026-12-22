#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
out="${OUT:-runs}"
mkdir -p "$out"
python -u train.py --out "$out" "$@" 2>&1 | tee -a "$out/train.log"
python -u evaluate.py --out "$out" | tee -a "$out/train.log"
