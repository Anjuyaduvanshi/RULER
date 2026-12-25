import sys
"""Round-5 pipeline: waits for crop_band.py, pretrains the 11 per-fold MAEs (2 per GPU), retrains the variants
'ssl' and 'ssl_delta' (11 folds x 3 seeds, 3 jobs per GPU), then scores them.   python run_pipeline.py"""
import subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; PY = sys.executable


def queue(cmds, per_gpu):
    slots = {k: None for k in range(2 * per_gpu)}
    cmds = list(cmds)
    while cmds or any(slots.values()):
        for k, p in slots.items():
            if p is not None and p.poll() is not None:
                slots[k] = None
            if slots[k] is None and cmds:
                done, args, log = cmds.pop(0)
                if done.exists():
                    continue
                slots[k] = subprocess.Popen([PY] + args + ["--gpu", str(k % 2)], stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=HERE)
        time.sleep(15)


if __name__ == "__main__":
    while "done" not in (HERE / "logs/crop.log").read_text():
        time.sleep(60)
    print("crops ready", flush=True)
    queue([(HERE / f"logs/mae_fold{k}.json", ["mae_pretrain.py", "--fold", str(k)], HERE / f"logs/mae_{k}.log") for k in range(11)], 2)
    print("pretraining done", flush=True)
    queue([(HERE / "out" / v / f"{k}.json", ["variants_ssl.py", "--variant", v, "--fold", str(k)], HERE / f"logs/{v}_{k}.log")
           for v in ("ssl", "ssl_delta") for k in range(11)], 3)
    print("variants done", flush=True)
    subprocess.run([PY, "evaluate_ssl.py"], cwd=HERE, env={"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin"})
    print("all done", flush=True)
