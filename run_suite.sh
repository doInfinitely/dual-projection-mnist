#!/bin/bash
PY=/home/remy/Code/tiny-tessarachnid/.venv/bin/python
cd /home/remy/Code/dual-projection-mnist
$PY train_backprop.py --epochs 12 --hidden 64 --logit-scale 60 --lr 0.05 --l1-n 0.01 --device cuda:1 --out model_bp64.npz > bp64.log 2>&1
$PY train_backprop.py --epochs 12 --hidden 256 --logit-scale 100 --lr 0.05 --l1-n 0.01 --device cuda:1 --out model_bp256.npz > bp256.log 2>&1
$PY train_anneal.py --steps 200000 --eval-every 2000 --hidden 64 --moves ABC --device cuda:1 --out model_anneal_main.npz > anneal_main.log 2>&1
$PY train_anneal.py --steps 50000 --eval-every 2000 --hidden 64 --moves A  --device cuda:1 --out model_anneal_A.npz  > anneal_A.log 2>&1
$PY train_anneal.py --steps 50000 --eval-every 2000 --hidden 64 --moves BC --device cuda:1 --out model_anneal_BC.npz > anneal_BC.log 2>&1
$PY train_anneal.py --steps 50000 --eval-every 2000 --hidden 64 --moves AB --device cuda:1 --out model_anneal_AB.npz > anneal_AB.log 2>&1
$PY train_anneal.py --steps 50000 --eval-every 2000 --hidden 64 --moves AC --device cuda:1 --out model_anneal_AC.npz > anneal_AC.log 2>&1
echo DONE > suite_done.marker
