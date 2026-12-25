"""R4-M7(a), step 2: Falconer-style comparison (random forest and support vector regression, the model classes of
Falconer et al. 2021) on rope-specific indicators measured on the full-resolution frames, plus log L and log(1 + c),
leave-one-rope-out, same metric as the proposed model. Settings fixed before the run.

  MPLBACKEND=Agg python m7_falconer.py      (needs cache/fullres_measurements.npz from m7_fullres_measurements.py)

Inspection features: mean over the inspection's images of width, edge roughness and sub-pixel strand pitch, and the
relative change of each from the mean of the rope's first five inspections (local length / elongation and width-change
proxies), plus log L and log(1 + c). Target: remaining cycles. Ropes weighted equally.
  RF : 500 trees, min_samples_leaf 5, max_features 1/3, seed 0.
  SVR: RBF kernel on standardised inputs and standardised target, epsilon 0.1, C from {1, 10, 100} by inner
       leave-one-rope-out on the training ropes.
References with the same learners on log L and log(1 + c) only (no indicators) are reported to show what the indicators add.
Writes m7_falconer.json and figures/m7_falconer.png.
"""
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from common import ACC, CURVES, FIG, HERE, N, V2, acc_from_pred, dump, lookup_life, paired
import sys
sys.path.insert(0, str(V2))
from data import load_labels  # noqa: E402

L = load_labels(); keep = L["keep"]; rope = L["rope"]; stop = L["stop"]
M = np.load(HERE / "cache/fullres_measurements.npz"); V = M["values"][:, :3].astype(float)
key = rope.astype(np.int64) * 100000 + stop
uk, inv = np.unique(key[keep], return_inverse=True)
S = len(uk); s_rope = (uk // 100000).astype(int); s_stop = uk % 100000
feat = np.full((S, 3), np.nan)
for k in range(3):
    v = V[keep, k]; ok = ~np.isnan(v)
    feat[:, k] = np.bincount(inv[ok], v[ok], minlength=S) / np.maximum(np.bincount(inv[ok], minlength=S), 1)
    feat[np.bincount(inv[ok], minlength=S) == 0, k] = np.nan
for r in range(N):  # fill inspections without a reading from the previous inspection of the rope
    idx = np.flatnonzero(s_rope == r)
    for k in range(3):
        col = feat[idx, k]
        for t in range(len(col)):
            if np.isnan(col[t]):
                col[t] = col[t - 1] if t else np.nanmean(col[:10])
        feat[idx, k] = col
change = np.zeros_like(feat)
for r in range(N):
    idx = np.flatnonzero(s_rope == r)
    change[idx] = feat[idx] / feat[idx[:5]].mean(0) - 1
cyc = L["cycles"][s_rope] * s_stop.astype(float); rem = L["lives"][s_rope] - cyc
logL = np.log(L["loads"][s_rope].astype(float))
for j in range(N):
    assert np.array_equal(rem[s_rope == j], np.array(CURVES[j]["true"]))
w = 1.0 / np.bincount(s_rope)[s_rope]
X_full = np.column_stack([feat, change, logL, np.log1p(cyc)])
X_base = np.column_stack([logL, np.log1p(cyc)])


def rf(Xtr, ytr, wtr, Xte):
    return RandomForestRegressor(500, min_samples_leaf=5, max_features=1 / 3 if Xtr.shape[1] > 2 else 1.0, random_state=0,
                                 n_jobs=2).fit(Xtr, ytr, sample_weight=wtr).predict(Xte)


def svr(Xtr, ytr, wtr, Xte, C):
    sx = StandardScaler().fit(Xtr); my, sy = ytr.mean(), ytr.std()
    return SVR(C=C, epsilon=0.1).fit(sx.transform(Xtr), (ytr - my) / sy, sample_weight=wtr * len(wtr) / wtr.sum()).predict(sx.transform(Xte)) * sy + my


def fold(X, j, kind):
    tr = s_rope != j
    if kind == "rf":
        return rf(X[tr], rem[tr], w[tr], X[~tr]), None
    best = None
    for C in (1.0, 10.0, 100.0):
        errs = []
        for k in np.unique(s_rope[tr]):
            a, b = tr & (s_rope != k), s_rope == k
            errs.append(np.abs(svr(X[a], rem[a], w[a], X[b], C) - rem[b]).mean() / L["lives"][k])
        if best is None or np.mean(errs) < best[0]:
            best = (np.mean(errs), C)
    return svr(X[tr], rem[tr], w[tr], X[~tr], best[1]), best[1]


out = {"indicator_change_last_vs_first5_per_rope": {}}
for r in range(N):
    idx = np.flatnonzero(s_rope == r)
    out["indicator_change_last_vs_first5_per_rope"][r + 1] = (feat[idx[-5:]].mean(0) / feat[idx[:5]].mean(0) - 1).tolist()
print("relative change (width, roughness, pitch), last 5 vs first 5 inspections:")
for r, v in out["indicator_change_last_vs_first5_per_rope"].items():
    print(f"  rope {r:2d}: " + " ".join(f"{100 * x:+6.1f}%" for x in v))
lk = np.array([acc_from_pred(j, lookup_life(j) - np.array(CURVES[j]["x"]))["accuracy"] for j in range(N)])
for name, X in (("indicators + L + c", X_full), ("L + c only", X_base)):
    for kind in ("rf", "svr"):
        res = Parallel(n_jobs=11)(delayed(fold)(X, j, kind) for j in range(N))
        acc = np.array([acc_from_pred(j, res[j][0])["accuracy"] for j in range(N)])
        unc = np.array([100 - 100 * np.abs(np.clip(res[j][0], 0, None) - rem[s_rope == j]).mean() / L["lives"][j] for j in range(N)])
        k = f"{kind.upper()}, {name}"
        out[k] = {"per_rope": acc.tolist(), "mean": float(acc.mean()), "unclipped_mean": float(unc.mean()),
                  "C": [r[1] for r in res], "vs_model": paired(ACC, acc), "vs_lookup": paired(acc, lk),
                  "within20": float(np.mean([acc_from_pred(j, res[j][0])["within20"] for j in range(N)])),
                  "near_failure": float(np.mean([acc_from_pred(j, res[j][0])["near_failure"] for j in range(N)]))}
        print(f"{k:28s} {acc.mean():5.1f}  per rope {np.round(acc, 1).tolist()}  model - this {out[k]['vs_model']['diff']:.1f} "
              f"({out[k]['vs_model']['lo']:.1f}, {out[k]['vs_model']['hi']:.1f}) p={out[k]['vs_model']['p']:.4f}", flush=True)
dump("m7_falconer", out)
fig, ax = plt.subplots(figsize=(7.2, 2.3))
ks = [k for k in out if k.startswith(("RF", "SVR"))]
for i, k in enumerate(ks):
    ax.bar(np.arange(N) + (i - 1.5) * 0.2, out[k]["per_rope"], 0.2, label=f"{k} ({out[k]['mean']:.1f})")
ax.plot(range(N), ACC, "k_", ms=10, label="proposed model")
ax.set_xticks(range(N)); ax.set_xticklabels([str(j + 1) for j in range(N)]); ax.set_xlabel("Rope"); ax.set_ylabel("RUL accuracy (%)")
ax.legend(frameon=False, fontsize=6, ncol=3); fig.savefig(FIG / "m7_falconer.png", dpi=200, bbox_inches="tight")
