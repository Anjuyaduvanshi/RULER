"""Queue for the corrupted-records experiment: 4 record-error levels x 2 arms (images / constant image) x 11 folds,
3 seeds each, 3 jobs per GPU on both GPUs; then evaluate7.py.   nohup python run7.py > logs/run7.log &"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "round6"))
from run6 import PY, queue  # noqa: E402

HERE = Path(__file__).resolve().parent
import run6  # noqa: E402
run6.HERE = HERE  # jobs run in this folder

if __name__ == "__main__":
    jobs = [(HERE / "out" / f"rec_{lv}_{arm}" / f"{k}.json", ["variants7.py", "--variant", f"rec_{lv}_{arm}", "--fold", str(k)],
             HERE / f"logs/rec_{lv}_{arm}_{k}.log")
            for lv in ("c20", "c50", "l10", "l25") for k in range(11) for arm in ("img", "const")]
    queue(jobs, 3)
    print("variants done", flush=True)
    subprocess.run([PY, "evaluate7.py"], cwd=HERE, env={"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin"})
    print("all done", flush=True)
