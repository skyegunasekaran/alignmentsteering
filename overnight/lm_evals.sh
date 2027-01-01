#!/bin/bash
# PREREG3 Part B LM cost: run eval_lm.py on the held-out posts for both base models and every finished
# screening fit that lacks lm_eval.npz. Each run goes to the GPU with the least memory in use at that moment.
ROOT=${AS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PYTHON=${PYTHON:-python3}
cd $ROOT/overnight; P=$PYTHON; H=$ROOT/overnight/heldout_ids.npy
pick() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1; }
for k in q35 sm3; do o=$ROOT/fits/out/base_lm_$k; [ -e $o/lm_eval.npz ] || CUDA_VISIBLE_DEVICES=$(pick) $P eval_lm.py --model $k --ids $H --out $o 2>&1 | grep -E "posts|Error|Traceback"; done
for d in $ROOT/fits/out/scr__*; do f=$(basename $d); { [ -e $d/eval.npz ] && [ -e $d/lora.pt ] && [ ! -e $d/lm_eval.npz ]; } || continue
  k=$(echo $f | cut -d_ -f3); echo "$(date -u +%H:%M:%S) $f"; CUDA_VISIBLE_DEVICES=$(pick) $P eval_lm.py --model $k --ids $H --out $d --lora $d/lora.pt 2>&1 | grep -E "posts|Error|Traceback"; done
echo "$(date -u +%H:%M:%S) lm_evals done"
