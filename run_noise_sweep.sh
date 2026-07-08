#!/bin/bash
PY=/home/remy/Code/tiny-tessarachnid/.venv/bin/python
cd /home/remy/Code/dual-projection-mnist
for W in 0 0.05 0.1 0.2 0.4; do
  r=$($PY train_eg.py --epochs 24 --eta-p 0.5 --eta-n 0.01 --write-noise $W --read-noise 0.05 --device cuda:0 --out /tmp/eg_w$W.npz 2>&1 | grep FINAL)
  echo "GRAD  w=$W :: $r"
  r=$($PY train_anneal_delta.py --steps 15000 --eval-every 3000 --batch 256 --batch-final 1024 --T0 0.02 --moves ACG --lattice 0.05 --dN 0.05 --dN-final 0.05 --write-noise $W --read-noise 0.05 --device cuda:1 --out /tmp/lat_w$W.npz 2>&1 | grep FINAL)
  echo "ANNEAL w=$W :: $r"
done
