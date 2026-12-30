#!/bin/bash
# Run every Chapter 8 experiment in checks/ch08_box_runs.py, one after another, on the box.
# Each run goes to whichever GPU has the most free memory at that moment; finished runs are skipped.
#   cd ~/companions-scratch/lambert-rlhf-ch08 && nohup bash ch08_box_launch.sh > launch.log 2>&1 &
set -u
cd "$(dirname "$0")/rlhf-book/code"
export WANDB_MODE=disabled HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=../../runs
mkdir -p $OUT
pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1; }
for r in ${RUNS:-$(.venv/bin/python ../../ch08_box_runs.py --list)}; do
  [ -f $OUT/$r.json ] && continue
  for try in 1 2 3 4 5 6 7 8 9 10; do                        # the GPUs are shared: on a failure (usually OOM) wait and retry
    g=$(pick)
    echo "$(date +%T) $r on GPU $g (try $try)"
    CUDA_VISIBLE_DEVICES=$g .venv/bin/python ../../ch08_box_runs.py $r $OUT > $OUT/$r.log 2>&1 && break
    echo "$(date +%T) $r failed: $(grep -m1 -o 'OutOfMemoryError\|Error[^:]*' $OUT/$r.log)"; sleep 90
  done
done
if [ ! -f $OUT/memory.json ]; then
  g=$(pick); echo "$(date +%T) memory on GPU $g"
  CUDA_VISIBLE_DEVICES=$g .venv/bin/python ../../ch08_box_runs.py --memory $OUT > $OUT/memory.log 2>&1 || echo "memory FAILED"
fi
echo "$(date +%T) ALLDONE"
