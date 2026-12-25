"""Shared helpers for the round-6 analyses: re-exports ../round4/common.py (metric code of Rope_RUL_v2/evaluate.py,
lookup, Holm, t-CI, paired tests) and adds loaders for the stored per-seed variant outputs."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
sys.path.insert(0, str(REVIEW / "round4"))
from common import (ACC, CURVES, GROUPS, LIVES, LOADS, N, RES, V2, acc_from_life, acc_from_pred, holm,  # noqa: E402,F401
                    lookup_life, measures, paired, powerlaw_life, tci, versus)

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
TRUE_REM = [np.array(CURVES[j]["true"], float) for j in range(N)]
CYC = [np.array(CURVES[j]["x"], float) for j in range(N)]
TRUE_USED = [CYC[j] / LIVES[j] for j in range(N)]
OUT_DIRS = {"r4": REVIEW / "round4/out", "r5": REVIEW / "round5_ssl/out", "r6": HERE / "out"}


def find_variant(name):
    for d in (HERE / "out", REVIEW / "round5_ssl/out", REVIEW / "round4/out"):
        if (d / name / "0.json").exists():
            return d / name
    return None


def load_ens(name, need_all=True):
    """Three-seed ensemble (mean over seeds) of a stored variant: lists of remaining-cycle and life-used arrays, plus
    the per-seed remaining cycles. Asserts the true RUL equals that of the final model (same inspections)."""
    d = find_variant(name)
    rem, used, seeds = [], [], []
    for j in range(N):
        f = d / f"{j}.json" if d else None
        if f is None or not f.exists():
            if need_all:
                raise FileNotFoundError(f"{name} fold {j}")
            return None
        o = json.loads(f.read_text())
        assert np.array_equal(np.array(o["true_rem"]), TRUE_REM[j]), (name, j)
        r = np.array(o["rem_per_seed"]); u = np.array(o["used_per_seed"])
        rem.append(r.mean(0)); used.append(u.mean(0)); seeds.append(r)
    return rem, used, seeds


def used_acc(j, used):
    return float(100 - 100 * np.mean(np.abs(np.clip(used, 0, 1) - TRUE_USED[j])))


def rul_acc(j, rem):
    return float(acc_from_pred(j, rem)["accuracy"])


def dump(name, obj):
    (HERE / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print("wrote", HERE / f"{name}.json")
