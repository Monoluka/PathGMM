#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="${C_OUT:-results/c_variants}"
case "${1:-variants}" in
    smoke) arms=(E7_C1 E8_C2 E9_BC1 E10_BC2)
           extra=(--smoke --datasets UCI6 --seeds 0) ;;
    variants) arms=(E7_C1 E8_C2 E9_BC1 E10_BC2)
              extra=() ;;
    controls) arms=(E0 E2 E4 E6_BC E11_F E12_BF)
              extra=() ;;
    all) arms=(E7_C1 E8_C2 E9_BC1 E10_BC2 E0 E2 E4 E6_BC E11_F E12_BF)
         extra=() ;;
    *) echo "Usage: bash experiments_v2/run_c.sh {smoke|variants|controls|all} [runner flags]" >&2
       exit 2 ;;
esac
mode=${1:-variants}
if (( $# )); then shift; fi
for arg in "$@"; do
    case "$arg" in
        --out|--out=*|--smoke|--experiments|--experiments=*)
            echo "Set C_OUT or use the appropriate mode instead of $arg" >&2
            exit 2 ;;
    esac
done
python -u experiments_v2/run_all.py --out "$out" --experiments "${arms[@]}" "${extra[@]}" "$@"
for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then exit 0; fi
done
if [[ "$mode" == smoke ]]; then out="$out/smoke"; fi
python experiments_v2/summarize.py --out "$out"
echo "Results: $out/summary.csv"
