"""R4-M6 (a, c): leave-one-load-level-out (LOLO) for the image-free baselines, and the specification sensitivity of the
image-free reference under LORO (post hoc, not a replacement of the pre-specified lookup).

  MPLBACKEND=Agg python m6_lolo_baselines.py

LOLO: all ropes at the load of the test rope are removed from training. Loads outside the training range are clipped
(60 kN when held out -> extrapolation, reported separately; 280 kN -> 250 kN). Writes m6_lolo_baselines.json and
figures/m6_lolo_baselines.png.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import ACC, FIG, GROUPS, LOADS, N, acc_from_life, dump, lookup_life, paired, powerlaw_life

out = {}


def run(name, lifefn):
    a = np.array([acc_from_life(j, lifefn(j))["accuracy"] for j in range(N)])
    out[name] = {"per_rope": a.tolist(), "mean": float(a.mean()),
                 "groups": {g: float(a[ix].mean()) for g, ix in GROUPS.items()},
                 "mean_without_60": float(a[[j for j in range(N) if LOADS[j] != 60]].mean())}
    print(f"{name:40s} {a.mean():5.1f}  w/o 60 kN {out[name]['mean_without_60']:5.1f}  ", {g: round(v, 1) for g, v in out[name]["groups"].items()},
          " per rope", np.round(a, 1).tolist())
    return a


lolo_train = lambda j: [i for i in range(N) if LOADS[i] != LOADS[j]]
lk = run("lookup LORO", lambda j: lookup_life(j))
run("power law LORO", lambda j: powerlaw_life(j))
run("lookup LOLO", lambda j: lookup_life(j, lolo_train(j)))
run("power law LOLO", lambda j: powerlaw_life(j, lolo_train(j)))
# specification sensitivity under LORO (post hoc)
lin = run("lookup LORO, linear load-life interpolation", lambda j: lookup_life(j, space="lin"))
quad = run("quadratic log-log curve LORO", lambda j: powerlaw_life(j, deg=2))
out["sensitivity"] = {k: paired(ACC, np.array(out[k]["per_rope"])) for k in
                      ("lookup LORO", "lookup LORO, linear load-life interpolation", "quadratic log-log curve LORO")}
for k, v in out["sensitivity"].items():
    print(f"  model minus {k}: {v['diff']:.2f} ({v['lo']:.2f}, {v['hi']:.2f}) p={v['p']:.3f}")
out["model_LORO"] = {"per_rope": ACC.tolist(), "mean": float(ACC.mean()), "groups": {g: float(ACC[ix].mean()) for g, ix in GROUPS.items()}}
dump("m6_lolo_baselines", out)

fig, ax = plt.subplots(figsize=(7.2, 2.4))
keys = ["lookup LORO", "lookup LOLO", "power law LOLO", "quadratic log-log curve LORO"]
for k, nm in enumerate(keys):
    ax.bar(np.arange(N) + (k - 1.5) * 0.2, out[nm]["per_rope"], 0.2, label=nm)
ax.plot(np.arange(N), ACC, "k_", ms=10, label="proposed model (LORO)")
ax.set_xticks(range(N)); ax.set_xticklabels([f"{j + 1}\n{int(LOADS[j])}" for j in range(N)]); ax.set_xlabel("Rope / load (kN)")
ax.set_ylabel("RUL accuracy (%)"); ax.legend(frameon=False, fontsize=6, ncol=3); ax.set_ylim(0, 105)
fig.savefig(FIG / "m6_lolo_baselines.png", dpi=200, bbox_inches="tight")
print("figure", FIG / "m6_lolo_baselines.png")
