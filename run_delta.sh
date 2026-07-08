#!/bin/bash
cd /home/remy/Code/dual-projection-mnist
until grep -q FINAL anneal_mix.log 2>/dev/null; do sleep 10; done
/home/remy/Code/tiny-tessarachnid/.venv/bin/python train_anneal_delta.py --steps 60000 --eval-every 1000 --batch 256 --batch-final 2048 --moves ACDDFF --device cuda:1 --out model_delta.npz > anneal_delta.log 2>&1
tail -1 anneal_delta.log
