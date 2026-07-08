#!/bin/bash
cd /home/remy/Code/dual-projection-mnist
until grep -q FINAL anneal_func.log 2>/dev/null; do sleep 10; done
/home/remy/Code/tiny-tessarachnid/.venv/bin/python train_anneal.py --steps 60000 --eval-every 1000 --hidden 64 --T0 0.02 --T1 0.0005 --batch 256 --batch-final 2048 --device cuda:1 --moves ADDDDD --moves-late ACCCCC --blob-mode mult --out model_mix.npz > anneal_mix.log 2>&1
tail -1 anneal_mix.log
