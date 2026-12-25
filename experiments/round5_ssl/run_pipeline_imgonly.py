"""Round-5 add-on: images-only variants 'imgonly' and 'imgonly_ssl_delta' (11 folds x 3 seeds, 3 jobs per GPU),
then evaluate_imgonly.py.   python run_pipeline_imgonly.py"""
import subprocess
from pathlib import Path
from run_pipeline import PY, queue
HERE = Path(__file__).resolve().parent

queue([(HERE / "out" / v / f"{k}.json", ["variants_ssl.py", "--variant", v, "--fold", str(k)], HERE / f"logs/{v}_{k}.log")
       for v in ("imgonly", "imgonly_ssl_delta") for k in range(11)], 3)
print("variants done", flush=True)
subprocess.run([PY, "evaluate_imgonly.py"], cwd=HERE, env={"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin"})
print("all done", flush=True)
