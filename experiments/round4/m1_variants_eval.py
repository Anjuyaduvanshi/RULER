"""Scores the round-4 retraining variants (variants.py, out/<variant>/<fold>.json): R4-M1, R4-M2c, R4-M4c, R4-M6b.

  MPLBACKEND=Agg python m1_variants_eval.py

For each variant: the three-seed ensemble (mean of the seeds' remaining cycles, as for the final model) and each single
seed, scored with the metric code of Rope_RUL_v2/evaluate.py; paired comparison (t-CI, exact Wilcoxon) against the stored
final model and against the image-free lookup. Holm adjustment over the seven variants (R4-M1, M2, M4, m1) against the final model.
Seed variability: per-rope SD of the single-seed accuracies of the re-run final model ('proposed'), whose ensemble must
reproduce the stored predictions. LOLO: the final model with all ropes of a load held out (60, 150, 200 kN); ropes 8, 10,
11 are alone at their load, so their LOLO fold equals the LORO fold and the stored predictions are used.
Writes m1_variants_eval.json and figures/m1_variants.png, figures/m1_seeds.png.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from common import ACC, CURVES, FIG, GROUPS, HERE, LIVES, N, acc_from_pred, dump, holm, lookup_life, paired

OUT = HERE / "out"
lk = np.array([acc_from_pred(j, lookup_life(j) - np.array(CURVES[j]["x"]))["accuracy"] for j in range(N)])
res = {"lookup": lk.tolist(), "stored_model": ACC.tolist()}


def load_variant(v):
    per_seed, ens, info = [], [], {}
    for j in range(N):
        o = json.loads((OUT / v / f"{j}.json").read_text())
        rs = np.array(o["rem_per_seed"])
        assert np.array_equal(np.array(o["true_rem"]), np.array(CURVES[j]["true"]))
        ens.append(rs.mean(0)); per_seed.append(rs)
        info[j] = o.get("minutes")
    return ens, per_seed, info


def score(preds):
    m = [acc_from_pred(j, preds[j]) for j in range(N)]
    return {k: np.array([x[k] for x in m]) for k in ("accuracy", "within20", "near_failure")}


VARS = ["proposed", "const", "swap", "catload", "residual", "tiles", "dinov2", "maxpool"]
minutes = 0.0
for v in VARS:
    if not all((OUT / v / f"{j}.json").exists() for j in range(N)):
        print("missing folds for", v); continue
    ens, ps, info = load_variant(v)
    minutes += sum(info.values())
    s = score(ens)
    seeds = np.array([score([ps[j][k] for j in range(N)])["accuracy"] for k in range(3)])  # (3 seeds, 11 ropes)
    implied = [np.array(CURVES[j]["x"]) + np.clip(ens[j], 0, None) for j in range(N)]
    res[v] = {"per_rope": s["accuracy"].tolist(), "mean": float(s["accuracy"].mean()), "within20": float(s["within20"].mean()),
              "near_failure": float(s["near_failure"].mean()), "groups": {g: float(s["accuracy"][ix].mean()) for g, ix in GROUPS.items()},
              "seed_means": seeds.mean(1).tolist(), "seed_per_rope": seeds.tolist(), "seed_sd_per_rope": seeds.std(0, ddof=1).tolist(),
              "implied_cv_per_rope": [float(x.std() / x.mean() * 100) for x in implied],
              "implied_mean_per_rope": [float(x.mean()) for x in implied],
              "vs_model": paired(ACC, s["accuracy"]), "vs_lookup": paired(s["accuracy"], lk)}
    r = res[v]
    print(f"{v:9s} {r['mean']:5.1f} w20 {r['within20']:4.0f} near {r['near_failure']:4.0f} | seeds {np.round(r['seed_means'], 1).tolist()} | "
          f"model-this {r['vs_model']['diff']:+.2f} ({r['vs_model']['lo']:.2f},{r['vs_model']['hi']:.2f}) p={r['vs_model']['p']:.3f} worse on {r['vs_model']['better_on']} | "
          f"this-lookup {r['vs_lookup']['diff']:+.2f} ({r['vs_lookup']['lo']:.2f},{r['vs_lookup']['hi']:.2f}) p={r['vs_lookup']['p']:.3f}")
    print("          per rope", np.round(s["accuracy"], 1).tolist(), " groups", {g: round(x, 1) for g, x in r["groups"].items()})

if "proposed" in res:
    ens, _, _ = load_variant("proposed")
    res["proposed"]["max_abs_diff_to_stored_cycles"] = float(max(np.abs(np.clip(ens[j], 0, None) - np.array(CURVES[j]["pred"])).max() for j in range(N)))
    print("re-run vs stored predictions, max |diff| (cycles):", res["proposed"]["max_abs_diff_to_stored_cycles"])
    sd = np.array(res["proposed"]["seed_sd_per_rope"]); print("seed SD per rope", np.round(sd, 2).tolist(), "mean", sd.mean())
    sp = np.array(res["proposed"]["seed_per_rope"])
    res["proposed"]["single_seed_vs_lookup"] = [paired(sp[k], lk) for k in range(3)]
    res["proposed"]["seed_range_per_rope"] = (sp.max(0) - sp.min(0)).tolist()

fam = [v for v in VARS[1:] if v in res]
adj = holm([res[v]["vs_model"]["p"] for v in fam])
for v, a in zip(fam, adj):
    res[v]["vs_model"]["p_holm"] = float(a)
adj2 = holm([res[v]["vs_lookup"]["p"] for v in fam])
for v, a in zip(fam, adj2):
    res[v]["vs_lookup"]["p_holm"] = float(a)
print("Holm vs model:", {v: round(float(a), 3) for v, a in zip(fam, adj)})
print("Holm vs lookup:", {v: round(float(a), 3) for v, a in zip(fam, adj2)})

# LOLO of the final model
lolo_folds = {"lolo60": [0, 1, 6], "lolo150": [3, 4, 8], "lolo200": [2, 5]}
if all((OUT / "lolo" / f"{f}.json").exists() for f in lolo_folds):
    acc = ACC.copy(); seed_acc = None
    preds = {}
    for f in lolo_folds:
        o = json.loads((OUT / "lolo" / f"{f}.json").read_text())
        tr = np.array(o["test_rope"]); rs = np.array(o["rem_per_seed"]).mean(0)
        minutes += o["minutes"]
        for j in lolo_folds[f]:
            preds[j] = rs[tr == j]
            assert np.array_equal(np.array(o["true_rem"])[tr == j], np.array(CURVES[j]["true"]))
            acc[j] = acc_from_pred(j, preds[j])["accuracy"]
    lolo_lk = np.array(json.loads((HERE / "m6_lolo_baselines.json").read_text())["lookup LOLO"]["per_rope"])
    interior = [j for j in range(N) if j not in (0, 1, 6)]
    res["lolo"] = {"per_rope": acc.tolist(), "mean": float(acc.mean()), "mean_without_60": float(acc[interior].mean()),
                   "groups": {g: float(acc[ix].mean()) for g, ix in GROUPS.items()},
                   "vs_lookup_lolo": paired(acc, lolo_lk), "vs_lookup_lolo_without_60": paired(acc[interior], lolo_lk[interior]),
                   "implied_mean_per_rope": {j + 1: float((np.array(CURVES[j]["x"]) + np.clip(preds[j], 0, None)).mean()) for j in preds}}
    r = res["lolo"]
    print(f"LOLO model {r['mean']:.1f} (w/o 60 kN {r['mean_without_60']:.1f}) per rope {np.round(acc, 1).tolist()} groups",
          {g: round(x, 1) for g, x in r["groups"].items()})
    print(f"  vs LOLO lookup {r['vs_lookup_lolo']['diff']:+.2f} ({r['vs_lookup_lolo']['lo']:.2f},{r['vs_lookup_lolo']['hi']:.2f}) p={r['vs_lookup_lolo']['p']:.3f};"
          f" w/o 60 kN {r['vs_lookup_lolo_without_60']['diff']:+.2f} ({r['vs_lookup_lolo_without_60']['lo']:.2f},{r['vs_lookup_lolo_without_60']['hi']:.2f}) p={r['vs_lookup_lolo_without_60']['p']:.3f}")
    print("  implied lives", r["implied_mean_per_rope"])
res["gpu_minutes_total_of_scored_runs"] = minutes
print("GPU minutes of scored runs (sum of per-job wall times, 3 jobs shared a GPU):", round(minutes, 1))
dump("m1_variants_eval", res)

vs = [v for v in VARS if v in res]
fig, ax = plt.subplots(figsize=(7.2, 2.4))
for i, v in enumerate(vs):
    ax.bar(np.arange(N) + (i - len(vs) / 2) * 0.11, res[v]["per_rope"], 0.11, label=f"{v} ({res[v]['mean']:.1f})")
ax.plot(range(N), lk, "k_", ms=10, label=f"lookup ({lk.mean():.1f})")
ax.set_xticks(range(N)); ax.set_xticklabels([str(j + 1) for j in range(N)]); ax.set_xlabel("Rope"); ax.set_ylabel("RUL accuracy (%)")
ax.set_ylim(0, 102); ax.legend(frameon=False, fontsize=5.5, ncol=4)
fig.savefig(FIG / "m1_variants.png", dpi=200, bbox_inches="tight")
if "proposed" in res:
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    sp = np.array(res["proposed"]["seed_per_rope"])
    for k in range(3):
        ax.plot(range(1, N + 1), sp[k], "o", ms=3, label=f"seed {k}")
    ax.plot(range(1, N + 1), res["proposed"]["per_rope"], "k_", ms=8, label="ensemble")
    ax.set_xlabel("Rope"); ax.set_ylabel("RUL accuracy (%)"); ax.legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "m1_seeds.png", dpi=200, bbox_inches="tight")
