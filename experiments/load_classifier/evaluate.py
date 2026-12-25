"""Scores the final model retrained without the load-classifier loss term (../round4/out/noloadcls) against the
stored final model, the image-free lookup and the round-4 re-run of the final model ('proposed', same code path).
Three-seed ensemble, metric code of Rope_RUL_v2/evaluate.py (via ../round4/common.py), t-CI and exact Wilcoxon.
Writes evaluate.json and figures/noloadcls.png.   MPLBACKEND=Agg python evaluate.py
"""
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent; R4 = HERE.parent / "round4"
sys.path.insert(0, str(R4))
from common import ACC, CURVES, LIVES, N, acc_from_pred, lookup_life, paired  # noqa: E402


def ensemble(v):
    ens, seeds = [], []
    for j in range(N):
        o = json.loads((R4 / "out" / v / f"{j}.json").read_text())
        assert np.array_equal(np.array(o["true_rem"]), np.array(CURVES[j]["true"]))
        rs = np.array(o["rem_per_seed"]); ens.append(rs.mean(0)); seeds.append(rs)
    m = [acc_from_pred(j, ens[j]) for j in range(N)]
    per_seed = [float(np.mean([acc_from_pred(j, seeds[j][k])["accuracy"] for j in range(N)])) for k in range(seeds[0].shape[0])]
    return {k: np.array([x[k] for x in m]) for k in ("accuracy", "within20", "near_failure")}, per_seed


lk = np.array([acc_from_pred(j, lookup_life(j) - np.array(CURVES[j]["x"]))["accuracy"] for j in range(N)])
nl, nl_seeds = ensemble("noloadcls")
res = {"per_rope": {"stored_model": ACC.tolist(), "noloadcls": nl["accuracy"].tolist(), "lookup": lk.tolist()},
       "noloadcls": {"accuracy": float(nl["accuracy"].mean()), "within20": float(nl["within20"].mean()),
                     "near_failure": float(nl["near_failure"].mean()), "seed_means": nl_seeds},
       "model_minus_noloadcls": paired(ACC, nl["accuracy"]), "noloadcls_minus_lookup": paired(nl["accuracy"], lk)}
if all((R4 / "out/proposed" / f"{j}.json").exists() for j in range(N)):
    pr, _ = ensemble("proposed")
    res["rerun_model_minus_noloadcls"] = paired(pr["accuracy"], nl["accuracy"])
print(f"final model {ACC.mean():.2f}   without load classifier {nl['accuracy'].mean():.2f}   lookup {lk.mean():.2f}")
for k in ("model_minus_noloadcls", "rerun_model_minus_noloadcls", "noloadcls_minus_lookup"):
    if k in res:
        d = res[k]; print(f"{k:30s} {d['diff']:+.2f} ({d['lo']:.2f}, {d['hi']:.2f})  better/worse {d['better_on']}/{d['worse_on']}  p={d['p']:.3f}")
print("per rope without load classifier", np.round(nl["accuracy"], 1).tolist())
(HERE / "evaluate.json").write_text(json.dumps(res, indent=1, default=float))
(HERE / "figures").mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(7.2, 2.4)); x = np.arange(N); w = 0.38
ax.bar(x - w / 2, ACC, w, label=f"Final model ({ACC.mean():.1f})")
ax.bar(x + w / 2, nl["accuracy"], w, label=f"Without load-classifier loss ({nl['accuracy'].mean():.1f})")
ax.plot(x, lk, "k_", ms=10, label=f"Image-free lookup ({lk.mean():.1f})")
ax.set_xticks(x); ax.set_xticklabels([str(j + 1) for j in range(N)]); ax.set_xlabel("Rope"); ax.set_ylabel("RUL accuracy (%)")
ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=7, loc="lower left", ncol=3)
fig.savefig(HERE / "figures/noloadcls.png", dpi=200, bbox_inches="tight"); print("wrote", HERE / "evaluate.json", HERE / "figures/noloadcls.png")
