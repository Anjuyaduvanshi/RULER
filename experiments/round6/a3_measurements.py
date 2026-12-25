"""R6-M1(a)3: images only with the 167 interpretable image measurements (CPU).

  ROPE_LOADS=whatif MPLBACKEND=Agg python a3_measurements.py

The 167 per-inspection measurements of the comparison methods (comparison/code/rope_features.py, unchanged; the load
is not used): 15 measurements per image (width, centre, edge roughness, fraying, protrusion, blue/dark/white
fractions, grey mean and std, sharpness, blue excess, darkest block, braid strength, braid pitch) pooled over the
inspection's images (mean, std, min, max: 60), their change from the rope's stops 1-5 per position (mean, min, max:
45), the rate of this change over 20 inspections (45), the novelty of ViT tile features against stops 1-5 (13) and
the sideways drift of each position (4).
Target: the fraction of life used, from the measurements alone (no load, no cycles run). Regularised linear model,
leave-one-rope-out, penalty by inner leave-one-rope-out, ropes weighted equally (as ../round4/m2_probes.py).
Feature sets: all 167; current appearance only (60; needs no earlier record); change + rate (90; needs the rope's
early inspections); each of the 15 measurements (its 4 + 3 + 3 = 10 columns); novelty; drift.
Writes a3_measurements.json and figures/a3_measurements.png.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common6 import CYC, FIG, N, TRUE_USED, V2, dump, paired

sys.path.insert(0, str(V2 / "comparison/code"))
import stops  # noqa: E402
from pathlib import Path  # noqa: E402
stops.FEATURES = Path(__file__).resolve().parents[2] / "data" / "prepared" / "features.h5"  # the comparison code's own path is relative
from measurements import MEASURES  # noqa: E402
from rope_features import build  # noqa: E402

d = build()
s_rope = d["rope"].astype(int)
for j in range(N):
    assert (s_rope == j).sum() == len(TRUE_USED[j]), j
f_true = np.concatenate([TRUE_USED[j] for j in range(N)])
for j in range(N):
    assert np.allclose(d["elapsed"][s_rope == j], CYC[j])  # same inspections and cycle counts as the final model
X_all = np.hstack([d[k] for k in ("measures", "change", "rate", "novelty", "drift")])
assert X_all.shape[1] == 167
M = len(MEASURES)
cols = lambda m: [s * M + m for s in range(4)] + [60 + s * M + m for s in range(3)] + [105 + s * M + m for s in range(3)]
sets = {"all 167": list(range(167)), "current appearance (60)": list(range(60)), "change + rate (90)": list(range(60, 150)),
        "novelty (13)": list(range(150, 163)), "drift (4)": list(range(163, 167))}
for m, name in enumerate(MEASURES):
    sets[name] = cols(m)
w_rope = 1.0 / np.bincount(s_rope)[s_rope]
ALPHAS = (1e-1, 1e0, 1e1, 1e2, 1e3, 1e4)


def fitpred(Xtr, ytr, wtr, Xte, a):
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=a).fit(sc.transform(Xtr), ytr, sample_weight=wtr).predict(sc.transform(Xte))


def fold(X, j):
    tr = s_rope != j
    best = None
    for a in ALPHAS:
        e = np.mean([np.abs(fitpred(X[tr & (s_rope != k)], f_true[tr & (s_rope != k)], w_rope[tr & (s_rope != k)], X[s_rope == k], a) - f_true[s_rope == k]).mean()
                     for k in np.unique(s_rope[tr])])
        if best is None or e < best[0]:
            best = (e, a)
    p = fitpred(X[tr], f_true[tr], w_rope[tr], X[s_rope == j], best[1])
    return float(100 - 100 * np.abs(np.clip(p, 0, 1) - f_true[s_rope == j]).mean())


out = {"measures": list(MEASURES)}
for name, c in sets.items():
    X = np.nan_to_num(X_all[:, c])
    acc = np.array(Parallel(n_jobs=11)(delayed(fold)(X, j) for j in range(N)))
    out[name] = {"per_rope": acc.tolist(), "mean": float(acc.mean())}
    print(f"{name:26s} {acc.mean():5.1f}  {np.round(acc, 1).tolist()}", flush=True)
out["current_minus_change"] = paired(np.array(out["current appearance (60)"]["per_rope"]), np.array(out["change + rate (90)"]["per_rope"]))
dump("a3_measurements", out)

names = list(sets)
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(range(len(names)), [out[k]["mean"] for k in names], color=["#2a63c4"] * 5 + ["#888"] * M)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
ax.set_ylabel("Life-used accuracy (%)"); ax.set_ylim(50, 100)
ax.set_title("Images only, 167 measurements: linear model of the fraction of life used (LORO)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "a3_measurements.png", dpi=150)
print("wrote", FIG / "a3_measurements.png")
