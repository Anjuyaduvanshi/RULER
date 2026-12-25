from pathlib import Path
"""Scores the round-6 variants (variants6.py) together with the round-4/5 variants they are compared with (CPU).

  MPLBACKEND=Agg python evaluate6.py

A. Images only (R6-M1, R6-M6, R6-m9). Life-used and RUL accuracy per rope of every images-only variant, and three
   references that know nothing about the test rope's images:
     guess        mean remaining cycles / mean fraction of life used of the training inspections (as round 5),
     cycles only  fraction of life used from log(1 + c) alone, without the load: Nadaraya-Watson kernel regression
                  on the ten training ropes (ropes weighted equally, Gaussian kernel, bandwidth from
                  {0.05, 0.1, 0.2, 0.3, 0.5, 1} by inner leave-one-rope-out),
     oracles      midpoint of the true half / quarter of life (a6_checks.json).
   Holm families: each comparison type (life used vs guess, RUL vs guess, life used vs cycles only) is Holm-adjusted
   over all images-only variants listed in IMGONLY; the rope-band-minus-background contrasts form one family.
B. Full model with other image representations (R6-M2): round-6 variants vs the final model, Holm over ROUND6_FULL.
   Per-rope accuracy on ropes 3, 6, 8 and the 200 kN group for these and the round-4/5 variants.
C. Look-ahead of the change reference (R6-m6): accuracy over the inspections from the sixth on, where the baseline
   (first five inspections) lies entirely in the past; the final model on the same inspections.
D. End of life (R6-M2 caveat, R6-M5): predicted RUL at the last inspection for the change variants.
Writes evaluate6.json, figures/e6_imgonly.png, figures/e6_implied_life.png.
"""
import json

import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fig14 import to14  # noqa: E402
import numpy as np

from common6 import ACC, CYC, FIG, HERE, LIVES, N, TRUE_REM, TRUE_USED, acc_from_life, dump, holm, load_ens, lookup_life, paired, rul_acc, used_acc

IMGONLY = {"imgonly": "ViT-H/14, full frame", "imgonly_bg": "ViT-H/14, background tokens", "imgonly_band": "ViT-H/14, rope-band tokens",
           "imgonly_pixbg": "ViT-H/14 of background-only images", "imgonly_pixrope": "ViT-H/14 of rope-only images",
           "imgonly_vit_delta": "ViT-H/14 change, full frame", "imgonly_vit_delta_bg": "ViT-H/14 change, background tokens",
           "imgonly_vit_delta_band": "ViT-H/14 change, rope-band tokens", "imgonly_ssl_delta": "MAE change (75%)",
           "imgonly_ssl_delta_m50": "MAE change (50%)"}
CONTRASTS = [("imgonly_band", "imgonly_bg"), ("imgonly_pixrope", "imgonly_pixbg"), ("imgonly_vit_delta_band", "imgonly_vit_delta_bg")]
ROUND6_FULL = {"vit_delta": "ViT-H/14 change, maximum", "vit_delta_bg": "ViT-H/14 change, background tokens, maximum",
               "vit_delta_band": "ViT-H/14 change, rope-band tokens, maximum", "vit_delta_pixbg": "ViT-H/14 change of background-only images, maximum",
               "ssl_delta_meanpool": "MAE change (75%), mean", "ssl_maxpool": "MAE tokens (75%), maximum"}
EARLIER = {"proposed": "Final model (re-run)", "const": "Constant image", "swap": "Images exchanged", "ssl": "MAE tokens (75%)",
           "ssl_m50": "MAE tokens (50%)", "ssl_delta": "MAE change (75%), maximum", "ssl_delta_m50": "MAE change (50%), maximum",
           "maxpool": "ViT-H/14, maximum", "dinov2": "DINOv2", "tiles": "Rope-band crops"}
res = {}
lk_acc = np.array([acc_from_life(j, lookup_life(j))["accuracy"] for j in range(N)])

# ---------- A. references
guess_rul = np.array([rul_acc(j, np.full(len(TRUE_REM[j]), np.mean(np.concatenate([TRUE_REM[q] for q in range(N) if q != j])))) for j in range(N)])
guess_used = np.array([used_acc(j, np.full(len(TRUE_REM[j]), np.mean(np.concatenate([TRUE_USED[q] for q in range(N) if q != j])))) for j in range(N)])
X = [np.log1p(CYC[j]) for j in range(N)]


def nw(train, x, h):
    xs = np.concatenate([X[q] for q in train]); ys = np.concatenate([TRUE_USED[q] for q in train])
    ws = np.concatenate([np.full(len(X[q]), 1.0 / len(X[q])) for q in train])
    k = np.exp(-0.5 * ((x[:, None] - xs[None]) / h) ** 2) * ws[None]
    return (k * ys).sum(1) / np.maximum(k.sum(1), 1e-300)


H = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
cyc_used, cyc_h = [], []
for j in range(N):
    tr = [q for q in range(N) if q != j]
    err = [np.mean([np.abs(nw([q for q in tr if q != k], X[k], h) - TRUE_USED[k]).mean() for k in tr]) for h in H]
    h = H[int(np.argmin(err))]; cyc_h.append(h)
    cyc_used.append(used_acc(j, nw(tr, X[j], h)))
cyc_used = np.array(cyc_used)
a6 = json.loads((HERE / "a6_checks.json").read_text())
res["references"] = {"guess": {"rul": guess_rul.tolist(), "used": guess_used.tolist(), "rul_mean": float(guess_rul.mean()), "used_mean": float(guess_used.mean())},
                     "cycles_only": {"used": cyc_used.tolist(), "used_mean": float(cyc_used.mean()), "bandwidth": cyc_h},
                     "oracle_half_used_mean": a6["oracle_half"]["mean"], "oracle_quartile_used_mean": a6["oracle_quartile"]["mean"]}
print(f"guess {guess_used.mean():.1f}  cycles-only {cyc_used.mean():.1f} {np.round(cyc_used, 1).tolist()} h {cyc_h}")
const = load_ens("const"); prop = load_ens("proposed")
res["references"]["load_cycles_constant_image"] = {"used_mean": float(np.mean([used_acc(j, const[1][j]) for j in range(N)])),
                                                  "rul_mean": float(np.mean([rul_acc(j, const[0][j]) for j in range(N)]))}
res["references"]["final_model_used_mean"] = float(np.mean([used_acc(j, prop[1][j]) for j in range(N)]))

res["imgonly"] = {}
for v, label in IMGONLY.items():
    e = load_ens(v, need_all=False)
    if e is None:
        print("missing", v); continue
    rul = np.array([rul_acc(j, e[0][j]) for j in range(N)]); u = np.array([used_acc(j, e[1][j]) for j in range(N)])
    res["imgonly"][v] = {"label": label, "rul": rul.tolist(), "used": u.tolist(), "rul_mean": float(rul.mean()), "used_mean": float(u.mean()),
                         "used_vs_guess": paired(u, guess_used), "rul_vs_guess": paired(rul, guess_rul), "used_vs_cycles_only": paired(u, cyc_used),
                         "ropes_worse_than_guess_used": [j + 1 for j in range(N) if u[j] < guess_used[j] - 0.5],
                         "ropes_worse_than_cycles_only_used": [j + 1 for j in range(N) if u[j] < cyc_used[j] - 0.5]}
done = list(res["imgonly"])
for ref in ("used_vs_guess", "rul_vs_guess", "used_vs_cycles_only"):
    for v, a in zip(done, holm([res["imgonly"][v][ref]["p"] for v in done])):
        res["imgonly"][v][ref]["p_holm"] = float(a); res["imgonly"][v][ref]["holm_family_size"] = len(done)
res["band_minus_background"] = {}
cs = [(a, b) for a, b in CONTRASTS if a in res["imgonly"] and b in res["imgonly"]]
for a, b in cs:
    res["band_minus_background"][f"{a}-{b}"] = {"used": paired(np.array(res["imgonly"][a]["used"]), np.array(res["imgonly"][b]["used"])),
                                               "rul": paired(np.array(res["imgonly"][a]["rul"]), np.array(res["imgonly"][b]["rul"]))}
for key in ("used", "rul"):
    ks = list(res["band_minus_background"])
    for k, p in zip(ks, holm([res["band_minus_background"][k][key]["p"] for k in ks])):
        res["band_minus_background"][k][key]["p_holm"] = float(p)
for v, r in res["imgonly"].items():
    print(f"{r['label'][:42]:42s} RUL {r['rul_mean']:5.1f} used {r['used_mean']:5.1f}  vs guess {r['used_vs_guess']['diff']:+.1f} p_h {r['used_vs_guess']['p_holm']:.3f}"
          f"  vs cycles {r['used_vs_cycles_only']['diff']:+.1f} ({r['used_vs_cycles_only']['lo']:+.1f},{r['used_vs_cycles_only']['hi']:+.1f}) p_h {r['used_vs_cycles_only']['p_holm']:.3f}"
          f"  RUL p_h {r['rul_vs_guess']['p_holm']:.3f} worse-than-guess {r['ropes_worse_than_guess_used']}")
for k, d in res["band_minus_background"].items():
    print("band-bg", k, f"used {d['used']['diff']:+.2f} ({d['used']['lo']:+.2f},{d['used']['hi']:+.2f}) p_h {d['used']['p_holm']:.3f}")

# ---------- B. full-model variants
res["full"] = {}
fam = []
for v, label in {**EARLIER, **ROUND6_FULL}.items():
    e = load_ens(v, need_all=False)
    if e is None:
        print("missing", v); continue
    acc = np.array([rul_acc(j, e[0][j]) for j in range(N)])
    r = {"label": label, "per_rope": acc.tolist(), "mean": float(acc.mean()), "group_200": float(acc[[2, 5]].mean()),
         "rope3": float(acc[2]), "rope6": float(acc[5]), "rope8": float(acc[7]),
         "within20": float(np.mean([np.mean(np.abs(e[0][j] - TRUE_REM[j]) <= 0.2 * LIVES[j]) * 100 for j in range(N)])),
         "model_minus": paired(ACC, acc), "minus_lookup": paired(acc, lk_acc),
         "implied_life_mean": [float(np.mean(CYC[j] + e[0][j])) for j in range(N)],
         "last_pred": [float(e[0][j][-1]) for j in range(N)]}
    res["full"][v] = r
    if v in ROUND6_FULL:
        fam.append(v)
for v, a in zip(fam, holm([res["full"][v]["model_minus"]["p"] for v in fam])):
    res["full"][v]["model_minus"]["p_holm"] = float(a); res["full"][v]["model_minus"]["holm_family_size"] = len(fam)
res["lookup"] = {"per_rope": lk_acc.tolist(), "group_200": float(lk_acc[[2, 5]].mean())}
res["ceiling_200kN"] = a6["ceiling_200kN"]
for v, r in res["full"].items():
    mm = r["model_minus"]
    print(f"{r['label'][:44]:44s} {r['mean']:5.1f}  200kN {r['group_200']:5.1f} r3 {r['rope3']:5.1f} r6 {r['rope6']:5.1f} r8 {r['rope8']:5.1f}  "
          f"model-minus {mm['diff']:+.1f} ({mm['lo']:+.1f},{mm['hi']:+.1f}) {mm['better_on']}/{mm['worse_on']} p {mm['p']:.3f} p_h {mm.get('p_holm', float('nan')):.3f}")

# ---------- C. look-ahead: score from the sixth inspection on
res["from_sixth"] = {}
for v in ("proposed", "ssl_delta", "ssl_delta_m50", "vit_delta", "vit_delta_pixbg"):
    e = load_ens(v, need_all=False)
    if e is None:
        continue
    acc = np.array([100 - 100 * np.mean(np.abs(np.clip(e[0][j][5:], 0, None) - TRUE_REM[j][5:])) / LIVES[j] for j in range(N)])
    res["from_sixth"][v] = {"per_rope": acc.tolist(), "mean": float(acc.mean())}
    print("from 6th inspection", v, round(acc.mean(), 2))

# ---------- E. implied life of ropes 3, 6 and 8 over life (R6-M2): median of c + RUL in three parts of life
res["implied_life_parts"] = {}
for v in ("proposed", "ssl_delta", "ssl_delta_m50", "ssl_delta_meanpool", "vit_delta", "vit_delta_pixbg"):
    e = load_ens(v, need_all=False)
    if e is None:
        continue
    res["implied_life_parts"][v] = {}
    for j in (2, 5, 7):
        f = CYC[j] / LIVES[j]; life = CYC[j] + e[0][j]
        res["implied_life_parts"][v][f"rope{j + 1}"] = {"first_5pct": float(np.median(life[f < 0.05])), "f_25_50": float(np.median(life[(f >= 0.25) & (f < 0.5)])),
                                                       "f_50_90": float(np.median(life[(f >= 0.5) & (f < 0.9)])), "last_10pct": float(np.median(life[f >= 0.9]))}
    print("implied life parts", v, {k: {a: round(b) for a, b in d.items()} for k, d in res["implied_life_parts"][v].items()})

# ---------- D. last inspection
for v in ("ssl_delta", "ssl_delta_m50", "vit_delta"):
    if v in res["full"]:
        print("last-inspection RUL", v, np.round(res["full"][v]["last_pred"]).astype(int).tolist())
dump("evaluate6", res)

# ---------- figures
fig, ax = plt.subplots(figsize=(11, 3.2))
names = list(res["imgonly"])
vals = [res["imgonly"][v]["used_mean"] for v in names]
ax.bar(range(len(names)), vals, color="#2a63c4")
for y, lab, st in ((guess_used.mean(), "guess", ":"), (cyc_used.mean(), "cycles only", "--"), (a6["oracle_half"]["mean"], "half oracle", "-."),
                   (res["references"]["load_cycles_constant_image"]["used_mean"], "load + cycles", "-")):
    ax.axhline(y, color="grey", ls=st, lw=0.8); ax.text(len(names) - 0.4, y, f" {lab} {y:.1f}", fontsize=6, va="center")
ax.set_xticks(range(len(names))); ax.set_xticklabels([res["imgonly"][v]["label"] for v in names], rotation=35, ha="right", fontsize=6)
ax.set_ylim(60, 100); ax.set_ylabel("Life-used accuracy (%)"); ax.set_title("Images only (no load, no cycles run), LORO, three-seed ensembles", fontsize=8)
fig.tight_layout(); to14(fig); fig.savefig(FIG / "e6_imgonly.png", dpi=150)

show = [v for v in ("proposed", "ssl_delta", "ssl_delta_m50", "vit_delta", "vit_delta_pixbg") if v in res["full"]]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, j in zip(axes, (2, 5, 7)):
    for v in show:
        e = load_ens(v)
        ax.plot(CYC[j], CYC[j] + e[0][j], lw=0.9, label=res["full"][v]["label"])
    ax.axhline(LIVES[j], color="k", lw=1.2, label="true life"); ax.axhline(lookup_life(j), color="grey", ls="--", lw=0.9, label="lookup life")
    ax.set_title(f"Rope {j + 1}", fontsize=9); ax.set_xlabel("Cycles run"); ax.tick_params(labelsize=7)
axes[0].set_ylabel("Implied total life (cycles)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(); to14(fig); fig.savefig(FIG / "e6_implied_life.png", dpi=150, bbox_inches="tight")
print("wrote figures")
