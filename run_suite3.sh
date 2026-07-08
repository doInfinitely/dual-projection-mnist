#!/bin/bash
PY=/home/remy/Code/tiny-tessarachnid/.venv/bin/python
cd /home/remy/Code/dual-projection-mnist
COMMON="--steps 60000 --eval-every 1000 --hidden 64 --T0 0.02 --T1 0.0005 --batch 256 --batch-final 2048 --device cuda:1"
$PY train_anneal.py $COMMON --moves ACDDD  --blob-mode mult --out model_dheavy_mult.npz > anneal_dheavy_mult.log 2>&1
$PY train_anneal.py $COMMON --moves ACDDD  --blob-mode add  --out model_dheavy_add.npz  > anneal_dheavy_add.log 2>&1
$PY train_anneal.py $COMMON --moves ACDDFF --blob-mode add  --out model_topo.npz        > anneal_topo.log 2>&1
$PY train_anneal.py $COMMON --moves ACDDEE --blob-mode add  --out model_func.npz        > anneal_func.log 2>&1
echo DONE
