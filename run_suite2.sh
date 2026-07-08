#!/bin/bash
PY=/home/remy/Code/tiny-tessarachnid/.venv/bin/python
cd /home/remy/Code/dual-projection-mnist
$PY train_anneal.py --steps 60000 --eval-every 1000 --hidden 64 --moves ABC --T0 0.02 --T1 0.0005 --batch 256 --batch-final 2048 --device cuda:1 --out model_anneal_main.npz > anneal_main.log 2>&1
$PY train_anneal.py --steps 30000 --eval-every 1000 --hidden 64 --moves A  --T0 0.02 --device cuda:1 --out model_anneal_A.npz  > anneal_A.log 2>&1
$PY train_anneal.py --steps 30000 --eval-every 1000 --hidden 64 --moves BC --T0 0.02 --device cuda:1 --out model_anneal_BC.npz > anneal_BC.log 2>&1
$PY train_anneal.py --steps 30000 --eval-every 1000 --hidden 64 --moves AB --T0 0.02 --device cuda:1 --out model_anneal_AB.npz > anneal_AB.log 2>&1
$PY train_anneal.py --steps 30000 --eval-every 1000 --hidden 64 --moves AC --T0 0.02 --device cuda:1 --out model_anneal_AC.npz > anneal_AC.log 2>&1
echo DONE > suite_done.marker
