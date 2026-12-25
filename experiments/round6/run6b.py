"""Round-6 add-on: pixel-masked encodings (extract_masked.py, one per GPU), then the variants imgonly_pixbg,
imgonly_pixrope and vit_delta_pixbg (11 folds x 3 seeds, 3 jobs per GPU).   nohup python run6b.py > logs/run6b.log &"""
import subprocess
from run6 import HERE, PY, queue

ps = [subprocess.Popen([PY, "extract_masked.py", "--mode", m, "--gpu", str(g)], stdout=open(HERE / f"logs/extract_{m}.log", "w"),
                       stderr=subprocess.STDOUT, cwd=HERE) for g, m in enumerate(("bg", "rope"))]
for p in ps:
    p.wait()
print("extraction done", flush=True)
queue([(HERE / "out" / v / f"{k}.json", ["variants6.py", "--variant", v, "--fold", str(k)], HERE / f"logs/{v}_{k}.log")
       for v in ("imgonly_pixbg", "imgonly_pixrope", "vit_delta_pixbg") for k in range(11)], 3)
print("variants done", flush=True)
