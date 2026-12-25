"""Run round-8 jobs, SLOTS per GPU on both GPUs.   python run_queue8.py jobs.txt [slots_per_gpu]
jobs.txt: one 'variant fold seeds' per line; a job whose out/<variant>/<fold>.json exists is skipped."""
import subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; PY = sys.executable
per_gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 3
jobs = [l.split() for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
jobs = [j for j in jobs if not (HERE / "out" / j[0] / f"{j[1]}.json").exists()]
print(len(jobs), "jobs to run", flush=True)
slots = {k: None for k in range(2 * per_gpu)}
done = 0
while jobs or any(slots.values()):
    for k, p in slots.items():
        if p is not None and p.poll() is not None:
            slots[k] = None; done += 1
            if done % 20 == 0: print(done, "finished", time.strftime("%H:%M"), flush=True)
        if slots[k] is None and jobs:
            v, f, s = jobs.pop(0)
            log = open(HERE / "logs" / f"{v}_{f}.log", "w")
            slots[k] = subprocess.Popen([PY, str(HERE / "variants8.py"), "--variant", v, "--fold", f, "--seeds", s, "--gpu", str(k % 2)],
                                        stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    time.sleep(10)
print("all done", time.strftime("%H:%M"), flush=True)
