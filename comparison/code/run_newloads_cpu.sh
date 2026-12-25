#!/bin/bash
# The CPU comparison methods, with the loads of this study.
cd "$(dirname "$0")"
export ROPE_LOADS=whatif CUDA_VISIBLE_DEVICES=""
R=""  # or: R="conda run --no-capture-output -n <your-env>"
$R python model_tests.py
$R python paper_scarce_models.py li
$R python paper_scarce_models.py hbm
echo CPU_DONE
