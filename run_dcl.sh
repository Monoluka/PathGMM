#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[0-9]+$ || ! ${2:-0} =~ ^[0-9]+$ || $1 == "${2:-none}" ]]; then
    echo "Usage: bash run_dcl.sh GPU [SECOND_GPU]" >&2
    exit 2
fi
ds=${DATASET:-HandWritten}
root=${DCL_OUT:-results/dcl_scratch}
common=(--dataset "$ds" --out "$root")
run() {
    local gpu="$1"
    shift
    python -u dcl_scratch.py "${common[@]}" --gpu "$gpu" --arms "$@" --smoke
    python -u dcl_scratch.py "${common[@]}" --gpu "$gpu" --arms "$@"
}
if [[ $# == 2 ]]; then
    run "$1" gmm gmm_noins &
    a=$!
    run "$2" path path_noins &
    b=$!
    failed=0
    wait "$a" || failed=1
    wait "$b" || failed=1
    if ((failed)); then exit 1; fi
else
    run "$1" gmm path gmm_noins path_noins
fi
python dcl_scratch.py "${common[@]}" --evaluate
