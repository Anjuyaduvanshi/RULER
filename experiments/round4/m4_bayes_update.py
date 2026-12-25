"""R4-M4(d): Bayesian updating of the load-life lookup with a degradation indicator (population prior, unit-specific
posterior), leave-one-rope-out, CPU only. Settings fixed before the run; no choice uses the test rope.

  MPLBACKEND=Agg python m4_bayes_update.py

Indicator: the worst-section change from the stored image measurements (the health indicator of the Li et al. and
Jia et al. comparison rows, comparison/code/model_tests.indicators; rolling mean over 10 inspections), scaled by its
SD over the training ropes.
Prior for the test rope j: log N_j ~ Normal(log N_lookup(L_j), s^2 (1 + 1/2)), s = pooled within-load SD of log life of
the training ropes; truncated at N_j >= c_t (the rope is intact at inspection t).
Degradation model: HI(c) = h(c / N) + e, e ~ Normal(0, sigma^2); h = mean HI of the training ropes in 25 bins of the
fraction of life used (linear interpolation, held constant beyond 1), sigma = SD of their residuals.
Posterior over a grid of N from all inspections up to t, with the log-likelihood tempered by 1/10 because the
indicator is a 10-inspection rolling mean (neighbouring values are not independent). Prediction: posterior median N
minus c_t. Sensitivity: no tempering. Writes m4_bayes_update.json and figures/m4_bayes_update.png.
"""
import contextlib
import io
import math
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np

from common import ACC, CURVES, FIG, LIVES, LOADS, N, V2, acc_from_pred, dump, lookup_life, paired

os.environ["ROPE_LOADS"] = "whatif"  # the loads of Table 1 of the manuscript in the comparison code
sys.path.insert(0, str(V2 / "comparison/code"))
warnings.filterwarnings("ignore")
import stops  # noqa: E402
from pathlib import Path  # noqa: E402
stops.FEATURES = Path(__file__).resolve().parents[2] / "data" / "prepared" / "features.h5"
with contextlib.redirect_stdout(io.StringIO()):
    import model_tests as mt  # noqa: E402
    d = mt.load_data()
assert np.array_equal(d["lives"], LIVES) and np.array_equal(np.asarray(d["loads"], float), LOADS)
raw = mt.indicators(d, "worst section change")
rope, el = d["rope"], d["elapsed"].astype(float)
for j in range(N):
    assert np.array_equal(d["rem"][rope == j], np.array(CURVES[j]["true"]))


def pooled_sd(tr):
    ss, dof = 0.0, 0
    for l in set(LOADS[tr]):
        g = [i for i in tr if LOADS[i] == l]
        if len(g) > 1:
            x = np.log(LIVES[g]); ss += ((x - x.mean()) ** 2).sum(); dof += len(g) - 1
    return math.sqrt(ss / dof)


def fold(j, temper):
    tr = [i for i in range(N) if i != j]
    trm = np.isin(rope, tr)
    hi = raw / raw[trm].std()
    f = el / LIVES[rope]
    bins = np.linspace(0, 1, 26); cen = 0.5 * (bins[1:] + bins[:-1])
    b = np.clip(np.digitize(f[trm], bins) - 1, 0, 24)
    h = np.array([hi[trm][b == k].mean() for k in range(25)])
    sigma = np.std(hi[trm] - np.interp(f[trm], cen, h))
    mu, s = math.log(lookup_life(j)), pooled_sd(tr) * math.sqrt(1.5)
    grid = np.exp(np.linspace(math.log(LIVES.min() / 4), math.log(LIVES.max() * 4), 1500))
    logprior = -0.5 * ((np.log(grid) - mu) / s) ** 2
    m = rope == j
    cj, hj = el[m], hi[m]
    ll = np.zeros_like(grid); pred = np.empty(len(cj))
    for t in range(len(cj)):
        ll += -0.5 * ((hj[t] - np.interp(np.minimum(cj[t] / grid, 1.0), cen, h)) / sigma) ** 2 / temper
        lp = logprior + ll
        lp[grid < cj[t]] = -np.inf
        w = np.exp(lp - lp.max()); w /= w.sum()
        pred[t] = grid[np.searchsorted(np.cumsum(w), 0.5)] - cj[t]
    return pred


out = {}
lk = np.array([acc_from_pred(j, lookup_life(j) - np.array(CURVES[j]["x"]))["accuracy"] for j in range(N)])
for name, temper in (("tempered 1/10", 10.0), ("untempered", 1.0)):
    preds = [fold(j, temper) for j in range(N)]
    acc = np.array([acc_from_pred(j, preds[j])["accuracy"] for j in range(N)])
    implied = [np.array(CURVES[j]["x"]) + preds[j] for j in range(N)]
    out[name] = {"per_rope": acc.tolist(), "mean": float(acc.mean()), "vs_lookup": paired(acc, lk), "vs_model": paired(ACC, acc),
                 "implied_life_last_over_first": [float(implied[j][-1] / implied[j][0]) for j in range(N)]}
    print(f"{name:14s} {acc.mean():5.1f} per rope {np.round(acc, 1).tolist()}  vs lookup {out[name]['vs_lookup']['diff']:+.2f} "
          f"({out[name]['vs_lookup']['lo']:.2f}, {out[name]['vs_lookup']['hi']:.2f}) p={out[name]['vs_lookup']['p']:.3f}")
    out[name]["curves"] = [p.tolist() for p in preds]
out["lookup_per_rope"] = lk.tolist()
dump("m4_bayes_update", out)

fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.8)); axes = axes.ravel()
for j in range(N):
    c = np.array(CURVES[j]["x"]) / 1000
    axes[j].plot(c, np.array(CURVES[j]["true"]) / 1000, "k", lw=0.8)
    axes[j].plot(c, np.array(CURVES[j]["pred"]) / 1000, color="#2a63c4", lw=0.8)
    axes[j].plot(c, np.array(out["tempered 1/10"]["curves"][j]) / 1000, color="#d0702a", lw=0.8)
    axes[j].set_title(f"Rope {j + 1}", fontsize=6); axes[j].tick_params(labelsize=5)
axes[-1].axis("off"); axes[-1].legend(["true", "proposed", "Bayes update"], [], frameon=False, fontsize=6) if False else axes[-1].text(0, 0.5, "black: true\nblue: proposed\norange: Bayesian update\n(RUL, 10^3 cycles)", fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "m4_bayes_update.png", dpi=200)
print("figure", FIG / "m4_bayes_update.png")
