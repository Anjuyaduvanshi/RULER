from pathlib import Path
"""R4-M2(b): regularised linear probes on the stored frozen features, leave-one-rope-out (CPU only).

  MPLBACKEND=Agg python m2_probes.py

Inspection features = mean over the inspection's images of
  all16      the mean of all 16 pooled ViT-H/14 tokens (full frame)
  band8      the 8 tokens of the two middle rows of the 4 x 4 grid (the rope band lies at rows 88-175 of 256 in every
             rope, from comparison/code measurements: these rows hold the rope; the outer rows are background)
  back8      the 8 tokens of the top and bottom rows (background and lighting only)
  tiles      ViT-H/14 features of 4 crops of the rope band at about 2.2x reduction (features.h5 'tiles_mean', mean)
  dinov2     DINOv2 ViT-B/14 tokens of the full frame (if cache/dinov2_base_tokens.npy exists)
Probe A (life): target log N_i at every inspection, inputs features + log L + log(1 + c); RUL = exp(pred) - c.
            'none' = log L and log(1 + c) only (image-free linear model).
Probe B (position in life without the cycles run): target fraction of life used f, inputs features + log L.
Probe C (deviation from the lookup): target log N_i - log N_lookup(L_i) (lookup from the other training ropes for a
            training rope, cross-fitted; from the ten training ropes for the test rope), inputs features + log(1 + c);
            'none' = log(1 + c) only. RUL = N_lookup exp(pred) - c.
Penalty strength chosen by inner leave-one-rope-out on the ten training ropes (no test-rope choice); ropes weighted
equally. Writes m2_probes.json and figures/m2_probes.png.
"""
import json
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common import ACC, FIG, HERE, LIVES, N, V2, acc_from_pred, dump, paired, measures

sys.path.insert(0, str(V2))
from config import TOKENS  # noqa: E402
from data import load_labels  # noqa: E402

ALPHAS = (1e0, 1e1, 1e2, 1e3, 1e4, 1e5)
L = load_labels()
keep = L["keep"]; rope = L["rope"]; stop = L["stop"]
key = rope.astype(np.int64) * 100000 + stop
ukeys, inv = np.unique(key[keep], return_inverse=True)
S = len(ukeys)
s_rope = (ukeys // 100000).astype(int); s_stop = ukeys % 100000
cnt = np.bincount(inv, minlength=S).astype(np.float32)


def per_stop(x):
    out = np.zeros((S, x.shape[1]), np.float64)
    np.add.at(out, inv, x[keep].astype(np.float32))
    return out / cnt[:, None]


tok = np.load(TOKENS, mmap_mode="r")
feats = {}
chunks_all, chunks_band, chunks_back = [], [], []
for i in range(0, len(tok), 4096):
    t = np.asarray(tok[i:i + 4096], dtype=np.float32)
    g = t.reshape(len(t), 4, 4, -1)
    chunks_all.append(t.mean(1)); chunks_band.append(g[:, 1:3].mean((1, 2))); chunks_back.append(g[:, [0, 3]].mean((1, 2)))
feats["all16"] = per_stop(np.concatenate(chunks_all)); feats["band8"] = per_stop(np.concatenate(chunks_band))
feats["back8"] = per_stop(np.concatenate(chunks_back))
ix = np.load(V2 / "data/index.npz")
with h5py.File(str(Path(__file__).resolve().parents[2] / "data" / "prepared" / "features.h5"), "r") as f:
    assert np.array_equal(f["rope"][:], ix["rope"]) and np.allclose(f["time"][:], ix["time"])
    feats["tiles"] = per_stop(f["tiles_mean"][:].astype(np.float32).mean(1))
dpath = HERE / "cache" / "dinov2_base_tokens.npy"
if dpath.exists():
    feats["dinov2"] = per_stop(np.load(dpath).astype(np.float32).mean(1))

lives_s = L["lives"][s_rope].astype(float)
cyc = L["cycles"][s_rope] * s_stop
rem = lives_s - cyc
logL = np.log(L["loads"][s_rope].astype(float))
for j in range(N):
    assert np.array_equal(rem[s_rope == j], np.array(json.loads((V2 / "results/results.json").read_text())["model"]["curves"][j]["true"])) if j == 0 else True
w_rope = 1.0 / np.bincount(s_rope)[s_rope]


def fit(x, y, w, alpha):
    sc = StandardScaler().fit(x)
    return sc, Ridge(alpha=alpha).fit(sc.transform(x), y, sample_weight=w)


def pred(m, x):
    return m[1].predict(m[0].transform(x))


def fold(X, y, j):
    tr = s_rope != j
    best = None
    for a in ALPHAS:
        errs = []
        for k in np.unique(s_rope[tr]):
            i_tr, i_va = tr & (s_rope != k), s_rope == k
            errs.append(np.abs(pred(fit(X[i_tr], y[i_tr], w_rope[i_tr], a), X[i_va]) - y[i_va]).mean())
        if best is None or np.mean(errs) < best[0]:
            best = (np.mean(errs), a)
    return pred(fit(X[tr], y[tr], w_rope[tr], best[1]), X[s_rope == j]), best[1]


out = {"band_rows_256px": [88, 175], "alphas": ALPHAS}
base = np.column_stack([logL, np.log1p(cyc)])
setsA = {"none": base, **{k: np.column_stack([v, base]) for k, v in feats.items()}}
for name, X in setsA.items():
    res = Parallel(n_jobs=11)(delayed(fold)(X, np.log(lives_s), j) for j in range(N))
    acc = np.array([acc_from_pred(j, np.exp(res[j][0]) - cyc[s_rope == j])["accuracy"] for j in range(N)])
    cv = [float(np.exp(res[j][0]).std() / np.exp(res[j][0]).mean() * 100) for j in range(N)]
    out[f"A_{name}"] = {"per_rope": acc.tolist(), "mean": float(acc.mean()), "alpha": [r[1] for r in res], "implied_life_cv": cv,
                        "vs_model": paired(ACC, acc)}
    print(f"A {name:7s} RUL acc {acc.mean():5.1f}  per rope {np.round(acc, 1).tolist()}  alpha {[r[1] for r in res]}", flush=True)
lk = np.array(json.loads((HERE / "m6_lolo_baselines.json").read_text())["lookup LORO"]["per_rope"])
for name in setsA:
    out[f"A_{name}"]["vs_lookup"] = paired(np.array(out[f"A_{name}"]["per_rope"]), lk)
    out[f"A_{name}"]["vs_none"] = paired(np.array(out[f"A_{name}"]["per_rope"]), np.array(out["A_none"]["per_rope"]))

setsB = {"load_only": logL[:, None], **{k: np.column_stack([v, logL]) for k, v in feats.items()}}
f_true = cyc / lives_s
for name, X in setsB.items():
    res = Parallel(n_jobs=11)(delayed(fold)(X, f_true, j) for j in range(N))
    acc = np.array([100 - 100 * np.abs(np.clip(res[j][0], 0, 1) - f_true[s_rope == j]).mean() for j in range(N)])
    out[f"B_{name}"] = {"per_rope_life_used_acc": acc.tolist(), "mean": float(acc.mean())}
    print(f"B {name:9s} life-used acc {acc.mean():5.1f}  per rope {np.round(acc, 1).tolist()}", flush=True)
for name in feats:
    out[f"B_{name}"]["vs_back8"] = paired(np.array(out[f"B_{name}"]["per_rope_life_used_acc"]), np.array(out["B_back8"]["per_rope_life_used_acc"]))
from common import lookup_life  # noqa: E402
lk_test = np.array([lookup_life(j) for j in range(N)])


def fold_c(X, j):
    tr_ropes = [r for r in range(N) if r != j]
    nref = np.array([lookup_life(r, [q for q in tr_ropes if q != r]) if r != j else lk_test[j] for r in range(N)])
    y = np.log(lives_s) - np.log(nref[s_rope])
    p_, a_ = fold(X, y, j)
    return nref[j] * np.exp(p_), a_


setsC = {"none": np.log1p(cyc)[:, None], **{k: np.column_stack([v, np.log1p(cyc)]) for k, v in feats.items()}}
for name, X in setsC.items():
    res = Parallel(n_jobs=11)(delayed(fold_c)(X, j) for j in range(N))
    acc = np.array([acc_from_pred(j, res[j][0] - cyc[s_rope == j])["accuracy"] for j in range(N)])
    out[f"C_{name}"] = {"per_rope": acc.tolist(), "mean": float(acc.mean()), "alpha": [r[1] for r in res],
                        "vs_lookup": paired(acc, lk), "vs_model": paired(ACC, acc)}
    print(f"C {name:7s} RUL acc {acc.mean():5.1f}  per rope {np.round(acc, 1).tolist()}  alpha {[r[1] for r in res]}", flush=True)
dump("m2_probes", out)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.4))
ka = list(setsA); a1.bar(range(len(ka)), [out[f"A_{k}"]["mean"] for k in ka], color="#2a63c4")
a1.axhline(ACC.mean(), color="k", lw=0.8, label="proposed model"); a1.axhline(lk.mean(), color="grey", ls="--", lw=0.8, label="lookup")
a1.set_xticks(range(len(ka))); a1.set_xticklabels(ka, fontsize=6); a1.set_ylabel("RUL accuracy (%)"); a1.set_ylim(50, 100)
a1.set_title("A: linear probe of log life (+ log L, log(1+c))", fontsize=7); a1.legend(frameon=False, fontsize=6)
kb = list(setsB); a2.bar(range(len(kb)), [out[f"B_{k}"]["mean"] for k in kb], color="#2a63c4")
a2.set_xticks(range(len(kb))); a2.set_xticklabels(kb, fontsize=6); a2.set_ylabel("Life-used accuracy (%)"); a2.set_ylim(50, 100)
a2.set_title("B: fraction of life used from features + log L (no c)", fontsize=7)
kc = list(setsC); a3.bar(range(len(kc)), [out[f"C_{k}"]["mean"] for k in kc], color="#2a63c4")
a3.axhline(lk.mean(), color="grey", ls="--", lw=0.8); a3.set_xticks(range(len(kc))); a3.set_xticklabels(kc, fontsize=6)
a3.set_ylim(50, 100); a3.set_title("C: deviation of log life from the lookup", fontsize=7)
fig.savefig(FIG / "m2_probes.png", dpi=200, bbox_inches="tight")
print("figure", FIG / "m2_probes.png")
