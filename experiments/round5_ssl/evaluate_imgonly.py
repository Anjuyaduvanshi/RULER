"""Scores the images-only variants (variants_ssl.py --variant imgonly / imgonly_ssl_delta): the final model with the
load input and the cycles run set to one constant for every rope and no load-classifier loss.

  MPLBACKEND=Agg python evaluate_imgonly.py

Measures per left-out rope, then averaged: RUL accuracy (100 - MAE / life, remaining cycles) and life-used accuracy
(100 - mean absolute error of the fraction of life used, in percentage points; from the stage head).
References:
  - no-information guess: every inspection gets the mean remaining cycles (or mean fraction of life used) of the
    training ropes' inspections; it knows nothing about the test rope,
  - the final model (stored RUL predictions; life used from the 3-seed re-run in ../round4/out/proposed),
  - the round-4 constant-image run (load and cycles run, no image information).
Paired comparisons rope by rope (t-CI, exact Wilcoxon), Holm over the two images-only variants for each reference.
Writes evaluate_imgonly.json and figures/imgonly.png.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "round4"
sys.path.insert(0, str(R4))
from common import ACC, CURVES, LIVES, N, acc_from_pred, holm, paired  # noqa: E402

VARS = {"imgonly": "Images only (ImageNet ViT-H/14 features)",
        "imgonly_ssl_delta": "Images only (rope MAE, change from first 5 inspections, worst section)"}
true_rem = [np.array(CURVES[j]["true"], float) for j in range(N)]
true_used = [(LIVES[j] - true_rem[j]) / LIVES[j] for j in range(N)]


def used_acc(j, used):
    return float(100 - 100 * np.mean(np.abs(np.clip(used, 0, 1) - true_used[j])))


def load_ens(folder):
    rem, used = [], []
    for j in range(N):
        o = json.loads((folder / f"{j}.json").read_text())
        assert np.array_equal(np.array(o["true_rem"]), true_rem[j])
        rem.append(np.array(o["rem_per_seed"]).mean(0)); used.append(np.array(o["used_per_seed"]).mean(0))
    return rem, used


# no-information guess, per fold from the training ropes only
guess_rul = np.array([acc_from_pred(j, np.full(len(true_rem[j]), np.mean(np.concatenate([true_rem[q] for q in range(N) if q != j]))))["accuracy"] for j in range(N)])
guess_used = np.array([used_acc(j, np.full(len(true_rem[j]), np.mean(np.concatenate([true_used[q] for q in range(N) if q != j])))) for j in range(N)])
_, prop_used = load_ens(R4 / "out/proposed")
model_used = np.array([used_acc(j, prop_used[j]) for j in range(N)])
r4 = json.loads((R4 / "m1_variants_eval.json").read_text())
const_rul = np.array(r4["const"]["per_rope"])
_, const_u = load_ens(R4 / "out/const")
const_used = np.array([used_acc(j, const_u[j]) for j in range(N)])

res = {"no_information_guess": {"rul": guess_rul.tolist(), "used": guess_used.tolist()},
       "final_model": {"rul": ACC.tolist(), "used": model_used.tolist()},
       "constant_image": {"rul": const_rul.tolist(), "used": const_used.tolist()}}
for v, label in VARS.items():
    rem, used = load_ens(HERE / "out" / v)
    rul = np.array([acc_from_pred(j, rem[j])["accuracy"] for j in range(N)])
    u = np.array([used_acc(j, used[j]) for j in range(N)])
    res[v] = {"label": label, "rul": rul.tolist(), "used": u.tolist(), "rul_mean": float(rul.mean()), "used_mean": float(u.mean()),
              "rul_vs_guess": paired(rul, guess_rul), "used_vs_guess": paired(u, guess_used),
              "rul_model_minus": paired(ACC, rul), "used_model_minus": paired(model_used, u)}
for ref in ("rul_vs_guess", "used_vs_guess", "rul_model_minus", "used_model_minus"):
    for v, a in zip(VARS, holm([res[v][ref]["p"] for v in VARS])):
        res[v][ref]["p_holm"] = float(a)

print(f"{'':52s} RUL acc   life-used acc")
for name, key in (("No-information guess", "no_information_guess"), ("Final model", "final_model"), ("Constant image (load + cycles only)", "constant_image")):
    print(f"{name:52s} {np.mean(res[key]['rul']):6.1f}   {np.mean(res[key]['used']):6.1f}")
for v in VARS:
    r = res[v]
    print(f"{r['label'][:52]:52s} {r['rul_mean']:6.1f}   {r['used_mean']:6.1f}")
    for ref, name in (("rul_vs_guess", "RUL: variant minus guess"), ("used_vs_guess", "life used: variant minus guess"),
                      ("rul_model_minus", "RUL: final model minus variant"), ("used_model_minus", "life used: final model minus variant")):
        d = r[ref]
        print(f"   {name:38s} {d['diff']:+.2f} ({d['lo']:.2f}, {d['hi']:.2f})  better/worse {d['better_on']}/{d['worse_on']}  Holm p {d['p_holm']:.3f}")
    print("   per rope RUL", np.round(r["rul"], 1).tolist(), " used", np.round(r["used"], 1).tolist())
(HERE / "evaluate_imgonly.json").write_text(json.dumps(res, indent=1, default=float))
print("wrote", HERE / "evaluate_imgonly.json")

fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
series = [("No-information guess", "no_information_guess"), ("Final model", "final_model"),
          ("Constant image", "constant_image")] + [(VARS[v], v) for v in VARS]
for ax, key, title in ((axes[0], "rul", "RUL accuracy (%)"), (axes[1], "used", "Life-used accuracy (%)")):
    w = 0.8 / len(series)
    for i, (name, k) in enumerate(series):
        vals = np.array(res[k][key])
        ax.bar(np.arange(N) + (i - (len(series) - 1) / 2) * w, vals, w, label=f"{name} ({vals.mean():.1f})")
    ax.set_xticks(range(N)); ax.set_xticklabels([str(j + 1) for j in range(N)]); ax.set_xlabel("Rope"); ax.set_title(title, fontsize=9)
    ax.set_ylim(0, 105)
axes[0].legend(frameon=False, fontsize=6, loc="lower left")
axes[1].legend(frameon=False, fontsize=6, loc="lower left")
fig.savefig(HERE / "figures/imgonly.png", dpi=200, bbox_inches="tight")
print("wrote", HERE / "figures/imgonly.png")
