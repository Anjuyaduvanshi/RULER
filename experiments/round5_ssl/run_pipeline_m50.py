"""Round-5 add-on: the same MAE pretraining with 50% instead of 75% masking (11 folds, 2 per GPU), the variants
'ssl_m50' and 'ssl_delta_m50' (11 folds x 3 seeds, 3 jobs per GPU), then scoring of all four variants.
The 75% results (cache/ssl_tokens_fold{K}.npy, out/ssl, out/ssl_delta, evaluate_ssl.json) are not touched.
  python run_pipeline_m50.py"""
import os, subprocess
from pathlib import Path
from run_pipeline import PY, queue  # noqa: E402  (importing runs nothing: run_pipeline's work is under __main__)
HERE = Path(__file__).resolve().parent

queue([(HERE / f"logs/mae_fold{k}_m50.json", ["mae_pretrain.py", "--fold", str(k), "--mask", "0.5"], HERE / f"logs/mae_{k}_m50.log") for k in range(11)], 2)
print("pretraining done", flush=True)
queue([(HERE / "out" / v / f"{k}.json", ["variants_ssl.py", "--variant", v, "--fold", str(k)], HERE / f"logs/{v}_{k}.log")
       for v in ("ssl_m50", "ssl_delta_m50") for k in range(11)], 3)
print("variants done", flush=True)
subprocess.run([PY, "evaluate_ssl.py", "--with-m50"], cwd=HERE, env={"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin"})
print("all done", flush=True)
