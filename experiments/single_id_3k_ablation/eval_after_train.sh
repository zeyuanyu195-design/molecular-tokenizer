#!/bin/bash
# Wait for run2 training to finish, then run the full evaluation automatically.
cd /root/rivermind-data/mol/stage0
while ! grep -q '^done' train2.out 2>/dev/null; do sleep 300; done
sleep 60
python sample.py --run run2 --mode denovo --n 1000 --steps 32 --temperature 1.0 > eval2_denovo.out 2>&1
python sample.py --run run2 --mode inpaint  --n 500 --k 1 --steps 32 --temperature 1.0 > eval2_k1.out 2>&1
python sample.py --run run2 --mode inpaint  --n 500 --k 2 --steps 32 --temperature 1.0 > eval2_k2.out 2>&1
echo "ALL_EVAL_DONE $(date)" >> eval2_status.out
