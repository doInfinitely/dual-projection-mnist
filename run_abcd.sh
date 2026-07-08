#!/bin/bash
cd /home/remy/Code/dual-projection-mnist
until [ -f suite_done.marker ]; do sleep 5; done
mv suite_done.marker suite2_done.marker
/home/remy/Code/tiny-tessarachnid/.venv/bin/python train_anneal.py --steps 60000 --eval-every 1000 --hidden 64 --moves ABCD --T0 0.02 --T1 0.0005 --batch 256 --batch-final 2048 --device cuda:1 --out model_anneal_abcd.npz > anneal_abcd.log 2>&1
tail -1 anneal_abcd.log
