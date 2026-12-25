#!/bin/bash

cd "$(dirname "$0")"
for r in $(seq 0 10); do
  [ -f results/predictions/rope$r.json ] || python train.py --rope $r --gpu $((r % 2)) &
  if (( (r + 1) % 4 == 0 )); then wait; fi
done
wait
python evaluate.py              # results and related work, saves the results figures
python inference.py             # stage, total life, maintenance reports
python comparison_statistics.py     # image-free predictors and statistics of Table 3
python fig_architecture_drawio.py  # architecture diagram (draw.io)
