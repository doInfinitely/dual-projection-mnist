#!/bin/bash
PY=/home/remy/Code/tiny-tessarachnid/.venv/bin/python
cd /home/remy/Code/dual-projection-mnist
COMMON="--iters 6000 --k 64 --batch 256 --commit-every 0 --fixed-reward-batch 256 --cw 1.0 --pw-alpha 0.35 --c 0.005 --node-cap 60000 --eval-every 250"
pids=()
for s in 0 1 2 3 4 5 6 7; do
  if [ $s -lt 4 ]; then dev=cuda:1; else dev=cuda:0; fi
  viz=""; [ $s -eq 0 ] && viz="--viz-port 8777"
  $PY mcts_mutants.py $COMMON --seed $s --device $dev $viz --out model_mcts_p$s.npz > mcts_p$s.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
grep -H FINAL mcts_p*.log
