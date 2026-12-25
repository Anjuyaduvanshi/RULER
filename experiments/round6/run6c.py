"""Round-6 add-on: extra workers (2 per GPU) for vit_delta_pixbg in reverse fold order, started when run6.py has
finished, to share the work with run6b.py (a fold already written is skipped).   nohup python run6c.py &"""
import subprocess
import time
from run6 import HERE, queue

while subprocess.run(["pgrep", "-f", "run6.py"], capture_output=True).returncode == 0:
    time.sleep(20)
queue([(HERE / "out" / "vit_delta_pixbg" / f"{k}.json", ["variants6.py", "--variant", "vit_delta_pixbg", "--fold", str(k)],
        HERE / f"logs/vit_delta_pixbg_{k}_c.log") for k in range(10, 4, -1)], 2)
print("done", flush=True)
