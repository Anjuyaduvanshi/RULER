"""Retrains the final model without the earlier configuration's load-classifier loss term (variant 'noloadcls' of ../round4/variants.py:
11 folds x 3 seeds, 3 jobs per GPU), then scores it with evaluate.py.   python run.py"""
import subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; R4 = HERE.parent / "round4"; PY = sys.executable
cmds = [(R4 / "out/noloadcls" / f"{k}.json", ["variants.py", "--variant", "noloadcls", "--fold", str(k)], HERE / f"logs/noloadcls_{k}.log") for k in range(11)]
slots = {k: None for k in range(6)}
while cmds or any(slots.values()):
    for k, p in slots.items():
        if p is not None and p.poll() is not None:
            slots[k] = None
        if slots[k] is None and cmds:
            done, args, log = cmds.pop(0)
            if done.exists():
                continue
            slots[k] = subprocess.Popen([PY] + args + ["--gpu", str(k % 2)], stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=R4)
    time.sleep(15)
print("variants done", flush=True)
subprocess.run([PY, "evaluate.py"], cwd=HERE, env={"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin"})
print("all done", flush=True)
