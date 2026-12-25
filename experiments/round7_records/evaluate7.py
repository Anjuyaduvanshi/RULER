"""Scores the corrupted-records experiment (variants7.py): for each record-error level, the model with images, the
model with a constant image and the image-free lookup, all given the same wrong records of cycles run or load.

  MPLBACKEND=Agg python evaluate7.py

RUL accuracy per left-out rope (metric code of Rope_RUL_v2 via ../round4/common.py), three-seed ensembles.
Paired comparisons rope by rope (t-CI, exact Wilcoxon): images minus constant image (the question asked) and images
minus lookup, each Holm-adjusted over the four levels. Writes evaluate7.json and figures/records.png.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round4"))
sys.path.insert(0, str(HERE))
from common import ACC, CURVES, LIVES, LOADS, N, acc_from_pred, holm, lookup_life, paired  # noqa: E402
from variants7 import LEVELS, record_factors  # noqa: E402

r4 = json.loads((HERE.parent / "round4" / "m1_variants_eval.json").read_text())
lk0 = np.array([acc_from_pred(j, lookup_life(j) - np.array(CURVES[j]["x"]))["accuracy"] for j in range(N)])
res = {"no_error": {"model": float(ACC.mean()), "const": float(r4["const"]["mean"]), "lookup": float(lk0.mean())}, "levels": {}}


def ens(name):
    out = []
    for j in range(N):
        o = json.loads((HERE / "out" / name / f"{j}.json").read_text())
        assert np.array_equal(np.array(o["true_rem"]), np.array(CURVES[j]["true"]))
        out.append(np.array(o["rem_per_seed"]).mean(0))
    return out


for lv in LEVELS:
    kind, fac = record_factors(lv, N)
    if not all((HERE / "out" / f"rec_{lv}_{a}" / f"{j}.json").exists() for a in ("img", "const") for j in range(N)):
        print("missing", lv); continue
    loads_obs = LOADS * fac if kind == "load" else LOADS
    lk = []
    for j in range(N):
        c_obs = np.array(CURVES[j]["x"], float) * (fac[j] if kind == "cycles" else 1.0)
        lk.append(acc_from_pred(j, lookup_life(j, loads=loads_obs) - c_obs)["accuracy"])
    lk = np.array(lk)
    acc = {a: np.array([acc_from_pred(j, p)["accuracy"] for j, p in enumerate(ens(f"rec_{lv}_{a}"))]) for a in ("img", "const")}
    res["levels"][lv] = {"kind": kind, "max_error": LEVELS[lv][1], "factors": fac.tolist(),
                         "img": acc["img"].tolist(), "const": acc["const"].tolist(), "lookup": lk.tolist(),
                         "img_mean": float(acc["img"].mean()), "const_mean": float(acc["const"].mean()), "lookup_mean": float(lk.mean()),
                         "img_minus_const": paired(acc["img"], acc["const"]), "img_minus_lookup": paired(acc["img"], lk)}
for ref in ("img_minus_const", "img_minus_lookup"):
    lvs = list(res["levels"])
    for lv, a in zip(lvs, holm([res["levels"][lv][ref]["p"] for lv in lvs])):
        res["levels"][lv][ref]["p_holm"] = float(a)

print(f"no record error: model {res['no_error']['model']:.1f}  constant image {res['no_error']['const']:.1f}  lookup {res['no_error']['lookup']:.1f}")
for lv, r in res["levels"].items():
    print(f"{lv} ({r['kind']}, up to +-{r['max_error']:.0%}): images {r['img_mean']:.1f}  constant image {r['const_mean']:.1f}  lookup {r['lookup_mean']:.1f}")
    for ref in ("img_minus_const", "img_minus_lookup"):
        d = r[ref]
        print(f"   {ref:18s} {d['diff']:+.2f} ({d['lo']:.2f}, {d['hi']:.2f})  better/worse {d['better_on']}/{d['worse_on']}  p={d['p']:.3f}  Holm {d['p_holm']:.3f}")
(HERE / "evaluate7.json").write_text(json.dumps(res, indent=1, default=float))
print("wrote", HERE / "evaluate7.json")

lvs = list(res["levels"])
labels = ["no error"] + [f"cycles ±{int(LEVELS[l][1]*100)}%" if LEVELS[l][0] == "cycles" else f"load ±{int(LEVELS[l][1]*100)}%" for l in lvs]
vals = {"Model with images": [res["no_error"]["model"]] + [res["levels"][l]["img_mean"] for l in lvs],
        "Model, constant image": [res["no_error"]["const"]] + [res["levels"][l]["const_mean"] for l in lvs],
        "Image-free lookup": [res["no_error"]["lookup"]] + [res["levels"][l]["lookup_mean"] for l in lvs]}
fig, ax = plt.subplots(figsize=(7.5, 3))
w = 0.26
for i, (name, v) in enumerate(vals.items()):
    ax.bar(np.arange(len(labels)) + (i - 1) * w, v, w, label=name, color=["#1f5fa8", "#8fa9c8", "#b9c0c8"][i])
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Mean RUL accuracy (%)"); ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=7, loc="lower left")
ax.set_title("Wrong records of cycles run or load (same errors for all three)", fontsize=9)
fig.savefig(HERE / "figures/records.png", dpi=200, bbox_inches="tight")
print("wrote", HERE / "figures/records.png")
