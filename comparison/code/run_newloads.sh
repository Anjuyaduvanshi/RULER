#!/bin/bash
# Comparison methods retrained with the loads of this study (NewRope1 60 kN, NewRope6 200 kN). GPU $1 runs shard $1.
cd "$(dirname "$0")"
export ROPE_LOADS=whatif CUDA_VISIBLE_DEVICES=$1
R=""  # or: R="conda run --no-capture-output -n <your-env>"
$R python model_tests_gpu.py --shard $1
$R python paper_sequence_models.py --shard $1
$R python paper_scarce_models.py psr --shard $1
$R python fatiguecv_cnns.py --shard $1
echo SHARD_DONE $1
