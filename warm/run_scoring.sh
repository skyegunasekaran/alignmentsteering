#!/usr/bin/env bash
# Score a set of corpus posts with a warm state, one shard per GPU, then merge and check completeness.
# usage: run_scoring.sh <model> <state.pt> <questions A|all> <ids.npy> <out prefix> <gpus e.g. 0,1,2,3,4,5,6> [warm-hash prefix]
# Shards start together; the first one computes and caches the 16 directions (dirs/ next to the state) under a file
# lock, the others wait and load them. Logs: <out prefix>.shard<i>of<n>.log
# Optional env: PROJ_DTYPE=fp32|bf16 (projection GEMM operands; default fp32), P_BUDGET_GIB (default 40).
set -euo pipefail
ROOT=${AS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PYTHON=${PYTHON:-python3}
k=$1; state=$2; q=$3; ids=$4; out=$5; gpus=$6; wh=${7:-}
here=$(cd "$(dirname "$0")" && pwd)
IFS=, read -ra G <<< "$gpus"; n=${#G[@]}
mkdir -p "$(dirname "$out")"
extra=(); [ -n "$wh" ] && extra=(--warm-hash "$wh")
opts=(--proj-dtype "${PROJ_DTYPE:-fp32}" --p-budget-gib "${P_BUDGET_GIB:-40}")
pids=()
for s in $(seq 0 $((n-1))); do
  CUDA_VISIBLE_DEVICES=${G[$s]} PYTORCH_ALLOC_CONF=expandable_segments:True $PYTHON -u "$here/warm_score.py" \
    --model "$k" --state "$state" --questions "$q" --ids "$ids" --out "$out" --shard "$s" --shards "$n" "${extra[@]}" "${opts[@]}" \
    > "$out.shard${s}of${n}.log" 2>&1 &
  pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
if ((bad)); then echo "a shard failed; see $out.shard*of$n.log"; exit 1; fi
$PYTHON "$here/merge_warm.py" --prefix "$out" --shards "$n" --ids "$ids" --state "$state" "${extra[@]}"
