"""R6-M1(a)2: what the background of the images carries (CPU; stored ViT-H/14 tokens and the 256 x 256 images).

  MPLBACKEND=Agg python a2_background.py

Inspection features (mean over the inspection's images), as in ../round4/m2_probes.py:
  back8  the 8 ViT-H/14 tokens of grid rows 0 and 3 (image rows 0-63 and 192-255 of 256: background only; the rope
         lies in rows 88-175 in every rope), band8 the 8 tokens of grid rows 1-2 (rope band), all16 all tokens.
Probes, leave-one-rope-out, penalty chosen by inner leave-one-rope-out on the ten training ropes, ropes weighted equally:
  P1  fraction of life used from the features alone (no load, no cycles run; the round-4 probe B also had log L)
  P2  load group of the rope (60 / 150 / 200 / 220-280 kN; every group has >= 2 ropes, so each held-out rope's group
      occurs in training): multinomial logistic regression; share of the rope's inspections assigned to its group.
      Reference: the share of training ropes in the rope's group (the chance of a guess proportional to group size).
  P3  test order of the rope (rope numbers follow the test dates): linear regression of the rank 1-11; mean absolute
      error in ranks, against predicting the mean rank of the training ropes.
Pixel statistics (no learning): mean grey level of the background rows (0-63, 192-255) and of the rope band (rows
88-175) of each image (images256.npy), averaged per inspection; per rope, its Spearman correlation with the cycles
run and its change from the first to the last 10% of life. P4: P1 with these two grey levels (and their per-channel
means) as the only features.
Writes a2_background.json and figures/a2_background.png.
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from common6 import FIG, HERE, LIVES, N, V2, dump, paired

sys.path.insert(0, str(V2))
from config import IMAGES, TOKENS  # noqa: E402
from data import load_labels  # noqa: E402

L = load_labels()
keep, rope, stop = L["keep"], L["rope"], L["stop"]
key = rope.astype(np.int64) * 100000 + stop
ukeys, inv = np.unique(key[keep], return_inverse=True)
S = len(ukeys)
s_rope = (ukeys // 100000).astype(int); s_stop = ukeys % 100000
cnt = np.bincount(inv, minlength=S).astype(np.float64)
cyc = L["cycles"][s_rope] * s_stop
f_true = cyc / L["lives"][s_rope]
w_rope = 1.0 / np.bincount(s_rope)[s_rope]
GROUP = np.array([0, 0, 2, 1, 1, 2, 0, 3, 1, 3, 3])  # 60, 150, 200, 220-280 kN (Table 4 of the manuscript)


def per_stop(x):
    out = np.zeros((S, x.shape[1]), np.float64)
    np.add.at(out, inv, x[keep].astype(np.float64))
    return out / cnt[:, None]


tok = np.load(TOKENS, mmap_mode="r")
parts = {"all16": [], "band8": [], "back8": []}
for i in range(0, len(tok), 4096):
    g = np.asarray(tok[i:i + 4096], dtype=np.float32).reshape(-1, 4, 4, tok.shape[-1])
    parts["all16"].append(g.mean((1, 2))); parts["band8"].append(g[:, 1:3].mean((1, 2))); parts["back8"].append(g[:, [0, 3]].mean((1, 2)))
feats = {k: per_stop(np.concatenate(v)) for k, v in parts.items()}

img = np.load(IMAGES, mmap_mode="r")
pix = []
for i in range(0, len(img), 2048):
    a = np.asarray(img[i:i + 2048], dtype=np.float32)
    bg = np.concatenate([a[:, :64], a[:, 192:]], 1)
    band = a[:, 88:176]
    pix.append(np.column_stack([bg.mean((1, 2, 3)), band.mean((1, 2, 3)), bg.mean((1, 2)), band.mean((1, 2))]))
pix = per_stop(np.concatenate(pix))  # columns: bg grey, band grey, bg R,G,B, band R,G,B (channel order as stored)

ALPHAS = (1e0, 1e1, 1e2, 1e3, 1e4, 1e5)
CS = (1e-4, 1e-3, 1e-2, 1e-1)


def fit_ridge(x, y, w, a):
    sc = StandardScaler().fit(x)
    return sc, Ridge(alpha=a).fit(sc.transform(x), y, sample_weight=w)


def ridge_fold(X, y, j):
    tr = s_rope != j
    best = None
    for a in ALPHAS:
        e = [np.abs(fit_ridge(X[tr & (s_rope != k)], y[tr & (s_rope != k)], w_rope[tr & (s_rope != k)], a)[1].predict(
            fit_ridge(X[tr & (s_rope != k)], y[tr & (s_rope != k)], w_rope[tr & (s_rope != k)], a)[0].transform(X[s_rope == k])) - y[s_rope == k]).mean()
             for k in np.unique(s_rope[tr])]
        if best is None or np.mean(e) < best[0]:
            best = (np.mean(e), a)
    sc, m = fit_ridge(X[tr], y[tr], w_rope[tr], best[1])
    return m.predict(sc.transform(X[s_rope == j])), best[1]


def logit_fold(X, y, j):
    tr = s_rope != j
    best = None
    for c in CS:
        accs = []
        for k in np.unique(s_rope[tr]):
            i_tr = tr & (s_rope != k)
            if len(np.unique(y[i_tr])) < 4:
                continue
            sc = StandardScaler().fit(X[i_tr])
            m = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(X[i_tr]), y[i_tr], sample_weight=w_rope[i_tr])
            accs.append((m.predict(sc.transform(X[s_rope == k])) == y[s_rope == k]).mean())
        if best is None or np.mean(accs) > best[0]:
            best = (np.mean(accs), c)
    sc = StandardScaler().fit(X[tr])
    m = LogisticRegression(C=best[1], max_iter=3000).fit(sc.transform(X[tr]), y[tr], sample_weight=w_rope[tr])
    return float(100 * (m.predict(sc.transform(X[s_rope == j])) == y[s_rope == j]).mean()), best[1]


out = {"band_rows_256px": [88, 175], "background_rows_256px": [[0, 63], [192, 255]]}
# P1 / P4: fraction of life used, no load, no cycles
sets = dict(feats)
sets["pixel_grey"] = pix
for name, X in sets.items():
    res = Parallel(n_jobs=11)(delayed(ridge_fold)(X, f_true, j) for j in range(N))
    acc = np.array([100 - 100 * np.abs(np.clip(res[j][0], 0, 1) - f_true[s_rope == j]).mean() for j in range(N)])
    out[f"P1_{name}"] = {"per_rope": acc.tolist(), "mean": float(acc.mean()), "alpha": [r[1] for r in res]}
    print(f"P1 life used from {name:10s}: {acc.mean():5.1f}  {np.round(acc, 1).tolist()}", flush=True)
for name in ("band8", "all16", "pixel_grey"):
    out[f"P1_{name}"]["minus_back8"] = paired(np.array(out[f"P1_{name}"]["per_rope"]), np.array(out["P1_back8"]["per_rope"]))
# P2: load group
y_g = GROUP[s_rope]
chance = [float(100 * np.mean(GROUP[[r for r in range(N) if r != j]] == GROUP[j])) for j in range(N)]
out["P2_chance_per_rope"] = chance; out["P2_chance_mean"] = float(np.mean(chance))
for name in ("back8", "band8"):
    res = Parallel(n_jobs=11)(delayed(logit_fold)(feats[name], y_g, j) for j in range(N))
    acc = np.array([r[0] for r in res])
    out[f"P2_{name}"] = {"per_rope": acc.tolist(), "mean": float(acc.mean()), "C": [r[1] for r in res],
                         "vs_chance": paired(acc, np.array(chance))}
    print(f"P2 load group from {name}: {acc.mean():5.1f} (chance {np.mean(chance):.1f})  {np.round(acc, 0).tolist()}", flush=True)
# P3: test order (rank = rope number, which follows the test dates)
ix = np.load(V2 / "data/index.npz")
start = np.array([ix["time"][ix["rope"] == r].min() for r in range(N)])
assert np.array_equal(np.argsort(start), np.arange(N)), "rope numbers do not follow test order"
y_o = (s_rope + 1).astype(float)
for name in ("back8", "band8"):
    res = Parallel(n_jobs=11)(delayed(ridge_fold)(feats[name], y_o, j) for j in range(N))
    err = np.array([np.abs(res[j][0] - (j + 1)).mean() for j in range(N)])
    ref = np.array([abs(np.mean([r + 1 for r in range(N) if r != j]) - (j + 1)) for j in range(N)])
    out[f"P3_{name}"] = {"mae_ranks_per_rope": err.tolist(), "mae_ranks": float(err.mean()), "reference_mae_ranks": float(ref.mean()),
                         "vs_reference": paired(ref, err)}
    print(f"P3 test order from {name}: MAE {err.mean():.2f} ranks (mean-rank guess {ref.mean():.2f})", flush=True)
# pixel drift per rope
out["pixel_drift"] = []
for j in range(N):
    m = s_rope == j; f = f_true[m]
    row = {"rope": j + 1}
    for c, nm in ((0, "background"), (1, "band")):
        v = pix[m, c]
        row[f"{nm}_spearman_vs_cycles"] = float(spearmanr(cyc[m], v)[0])
        row[f"{nm}_first10"] = float(v[f <= 0.1].mean()); row[f"{nm}_last10"] = float(v[f >= 0.9].mean())
        row[f"{nm}_change_pct"] = float(100 * (row[f"{nm}_last10"] / row[f"{nm}_first10"] - 1))
    out["pixel_drift"].append(row)
    print(row, flush=True)
dump("a2_background", out)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for j in range(N):
    m = s_rope == j
    axes[0].plot(f_true[m], pix[m, 0], lw=0.7, label=f"{j + 1}")
    axes[1].plot(f_true[m], pix[m, 1], lw=0.7)
axes[0].set_title("Background grey level (rows 0-63, 192-255)", fontsize=8); axes[1].set_title("Rope-band grey level (rows 88-175)", fontsize=8)
for a in axes[:2]:
    a.set_xlabel("Fraction of life used")
axes[0].legend(fontsize=5, ncol=2, frameon=False, title="rope", title_fontsize=6)
names = ["P1_back8", "P1_band8", "P1_all16", "P1_pixel_grey"]
axes[2].bar(range(4), [out[k]["mean"] for k in names], color=["#888", "#2a63c4", "#2a63c4", "#d9822b"])
axes[2].set_xticks(range(4)); axes[2].set_xticklabels(["background\ntokens", "rope-band\ntokens", "all tokens", "grey levels\n(8 numbers)"], fontsize=7)
axes[2].set_ylim(50, 100); axes[2].set_ylabel("Life-used accuracy (%)", fontsize=8)
axes[2].set_title("Linear probe, images only (no load, no cycles)", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "a2_background.png", dpi=150)
print("wrote", FIG / "a2_background.png")
