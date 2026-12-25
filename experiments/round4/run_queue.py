"""Run the round-4 retraining jobs, 3 at a time on each of the two GPUs.  python run_queue.py jobs.txt
jobs.txt: one 'variant fold' per line; finished jobs (out/<variant>/<fold>.json present) are skipped."""
import subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; PY = sys.executable
jobs = [l.split() for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
jobs = [j for j in jobs if not (HERE / "out" / j[0] / f"{j[1]}.json").exists()]
slots = {k: None for k in range(6)}
while jobs or any(slots.values()):
    for k, p in slots.items():
        if p is not None and p.poll() is not None:
            slots[k] = None
        if slots[k] is None and jobs:
            v, f = jobs.pop(0)
            log = open(HERE / "logs" / f"{v}_{f}.log", "w")
            slots[k] = subprocess.Popen([PY, str(HERE / "variants.py"), "--variant", v, "--fold", f, "--gpu", str(k % 2)], stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    time.sleep(10)
print("all done", flush=True)
