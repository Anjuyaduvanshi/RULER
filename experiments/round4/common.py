"""Shared helpers for the round-4 analyses (stored results only; same metric code as Rope_RUL_v2/evaluate.py)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

V2 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V2))
from evaluate import measures, versus  # noqa: E402,F401

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
RES = json.loads((V2 / "results/results.json").read_text())
LOADS = np.array(RES["loads"], float)
LIVES = np.array(RES["lives"], float)
N = len(LIVES)
CURVES = RES["model"]["curves"]
ACC = np.array(RES["model"]["per_rope_accuracy"])
GROUPS = {"60": [0, 1, 6], "150": [3, 4, 8], "200": [2, 5], "220-280": [10, 7, 9]}


def lookup_life(j, train=None, loads=LOADS, lives=LIVES, space="log"):
    """Image-free load-life lookup of the manuscript; space='lin' interpolates in linear load and life."""
    tr = [i for i in range(N) if i != j] if train is None else list(train)
    L = np.array(sorted(set(loads[tr])))
    Nl = np.array([lives[[i for i in tr if loads[i] == l]].mean() for l in L])
    x = np.clip(loads[j], L.min(), L.max())
    if space == "lin":
        return float(np.interp(x, L, Nl))
    return float(np.exp(np.interp(np.log(x), np.log(L), np.log(Nl))))


def powerlaw_life(j, train=None, deg=1):
    tr = [i for i in range(N) if i != j] if train is None else list(train)
    coef = np.polyfit(np.log(LOADS[tr]), np.log(LIVES[tr]), deg)
    x = np.clip(LOADS[j], LOADS[tr].min(), LOADS[tr].max())
    return float(np.exp(np.polyval(coef, np.log(x))))


def acc_from_life(j, life):
    c = np.array(CURVES[j]["x"]); rem = np.array(CURVES[j]["true"])
    return measures(rem, np.clip(life - c, 0, None), LIVES[j])


def acc_from_pred(j, pred):
    return measures(np.array(CURVES[j]["true"]), np.clip(np.asarray(pred), 0, None), LIVES[j])


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
    return adj


def tci(x):
    x = np.asarray(x, float); m = x.mean(); s = x.std(ddof=1) / np.sqrt(len(x)); q = tdist.ppf(0.975, len(x) - 1)
    return float(m), float(m - q * s), float(m + q * s)


def paired(a, b):
    """a minus b: mean difference with t-CI, better/worse counts (>0.5 points), exact Wilcoxon p."""
    m, lo, hi = tci(np.asarray(a) - np.asarray(b)); v = versus(a, b)
    return {"diff": m, "lo": lo, "hi": hi, "better_on": v["better_on"], "worse_on": v["worse_on"], "p": v["p"]}


def dump(name, obj):
    (HERE / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print("wrote", HERE / f"{name}.json")
