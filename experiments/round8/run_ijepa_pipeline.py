import sys
"""I-JEPA pipeline (round 8): waits until the variant queues (queue.log, queue2.log, queue_sslc_now.log) are done,
pretrains the 11 per-fold I-JEPA encoders (one per GPU), then trains the 'ijepac' variant (11 folds x 3 seeds) and its
110 nested inner runs with run_queue8.py (2 per GPU).   python run_ijepa_pipeline.py"""
import subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; PY = sys.executable


def done(log):
    f = HERE / "logs" / log
    return f.exists() and "all done" in f.read_text()


while not (done("queue.log") and done("queue2.log") and done("queue_sslc_now.log")):
    time.sleep(120)
print("variant queues done", time.strftime("%H:%M"), flush=True)
folds = [k for k in range(11) if not (HERE / f"logs/ijepa_fold{k}.json").exists()]
slots = {0: None, 1: None}
while folds or any(slots.values()):
    for g, p in slots.items():
        if p is not None and p.poll() is not None:
            slots[g] = None
        if slots[g] is None and folds:
            k = folds.pop(0)
            slots[g] = subprocess.Popen([PY, "ijepa_pretrain.py", "--fold", str(k), "--gpu", str(g)],
                                        stdout=open(HERE / f"logs/ijepa_pretrain_{k}.log", "w"), stderr=subprocess.STDOUT, cwd=HERE)
    time.sleep(30)
missing = [k for k in range(11) if not (HERE / f"logs/ijepa_fold{k}.json").exists()]
print("pretraining done", time.strftime("%H:%M"), "missing folds:", missing, flush=True)
jobs = [f"ijepac {k} 3" for k in range(11)] + [f"ijepac n{o}_{i} 1" for o in range(11) for i in range(11) if i != o]
(HERE / "jobs3.txt").write_text("\n".join(jobs) + "\n")
subprocess.run([PY, "run_queue8.py", "jobs3.txt", "2"], cwd=HERE, stdout=open(HERE / "logs/queue3.log", "w"), stderr=subprocess.STDOUT)
print("all done", time.strftime("%H:%M"), flush=True)
