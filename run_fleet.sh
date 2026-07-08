#!/bin/bash
PY=/home/remy/Code/tiny-tessarachnid/.venv/bin/python
cd /home/remy/Code/dual-projection-mnist
COMMON="--iters 8000 --k 64 --batch 256 --commit-every 0 --fixed-reward-batch 256 --cw 1.0 --pw-alpha 0.35 --c 0.005 --node-cap 40000 --eval-every 400"
pids=()
for s in $(seq 0 23); do
  if [ $s -lt 12 ]; then dev=cuda:1; else dev=cuda:0; fi
  viz=""; [ $s -eq 0 ] && viz="--viz-port 8777"
  $PY mcts_mutants.py $COMMON --seed $s --device $dev $viz --out model_mcts_p$s.npz > mcts_p$s.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
grep -H FINAL mcts_p*.log
