#!/bin/bash
PY=/home/remy/Code/tiny-tessarachnid/.venv/bin/python
cd /home/remy/Code/dual-projection-mnist
echo "=== B: receding horizon (commit-every 5) ==="
$PY mcts_mutants.py --iters 15000 --k 32 --batch 128 --commit-every 5 --eval-every 750 --viz-port 8777 --device cuda:1 --out model_mcts_rh.npz 2>&1 | grep -E "iter|FINAL|dashboard"
echo "=== C: global tree (commit-every 0, max-backup) ==="
$PY mcts_mutants.py --iters 4000 --k 32 --commit-every 0 --fixed-reward-batch 512 --eval-every 200 --viz-port 8777 --device cuda:1 --out model_mcts_global.npz 2>&1 | grep -E "iter|FINAL|dashboard"
