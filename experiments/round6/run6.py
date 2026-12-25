import sys
"""Round-6 retraining queue: the variants of variants6.py, 11 LORO folds x 3 seeds each, 4 jobs per GPU on both GPUs
(skips folds whose output exists).   nohup python run6.py > logs/run6.log &"""
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
VARIANTS = ["imgonly_bg", "imgonly_band", "imgonly_vit_delta_bg", "imgonly_vit_delta_band", "imgonly_vit_delta",
            "vit_delta", "vit_delta_bg", "vit_delta_band", "ssl_delta_meanpool", "ssl_maxpool", "imgonly_ssl_delta_m50"]


def queue(cmds, per_gpu):
    slots = {k: None for k in range(2 * per_gpu)}
    cmds = list(cmds)
    while cmds or any(p is not None for p in slots.values()):
        for k, p in slots.items():
            if p is not None and p.poll() is not None:
                slots[k] = None
            if slots[k] is None and cmds:
                done, args, log = cmds.pop(0)
                if done.exists():
                    continue
                slots[k] = subprocess.Popen([PY] + args + ["--gpu", str(k % 2)], stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=HERE)
        time.sleep(10)


if __name__ == "__main__":
    t0 = time.time()
    queue([(HERE / "out" / v / f"{k}.json", ["variants6.py", "--variant", v, "--fold", str(k)], HERE / f"logs/{v}_{k}.log")
           for v in VARIANTS for k in range(11)], 4)
    print(f"variants done, {(time.time() - t0) / 60:.1f} min", flush=True)
