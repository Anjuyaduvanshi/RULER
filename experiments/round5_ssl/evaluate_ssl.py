"""Scores the round-5 self-supervised variants (variants_ssl.py, out/<variant>/<fold>.json).

  MPLBACKEND=Agg python evaluate_ssl.py

Each variant's three-seed ensemble is scored with the metric code of Rope_RUL_v2/evaluate.py (via ../round4/common.py)
and compared, rope by rope (t-CI of the mean difference, exact Wilcoxon), with
  - the stored final model (frozen ImageNet ViT-H/14 tokens of the full frame),
  - the image-free load-life lookup,
  - the round-4 variant with a constant image vector ('const'): the network with load and cycles run only.
Holm adjustment over the two variants for each reference. Also reports the MAE pretraining losses.
Writes evaluate_ssl.json and figures/ssl_variants.png.

  MPLBACKEND=Agg python evaluate_ssl.py --with-m50
adds the two variants from the MAE pretrained with 50% masking (run after the 75% ones), with Holm over all four
variants, and writes evaluate_ssl_m50.json and figures/ssl_variants_m50.png instead; the 75%-only files are left as they are.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "round4"
sys.path.insert(0, str(R4))
from common import ACC, CURVES, GROUPS, LIVES, N, acc_from_pred, holm, lookup_life, paired  # noqa: E402

VARS = {"ssl": "Rope-pretrained MAE tokens", "ssl_delta": "MAE tokens, change from own first inspections, worst section"}
M50 = "--with-m50" in sys.argv
if M50:
    VARS = {"ssl": "MAE 75% masking, tokens", "ssl_delta": "MAE 75% masking, change from first inspections, worst section",
            "ssl_m50": "MAE 50% masking, tokens", "ssl_delta_m50": "MAE 50% masking, change from first inspections, worst section"}
TAG = "_m50" if M50 else ""
lk = np.array([acc_from_pred(j, lookup_life(j) - np.array(CURVES[j]["x"]))["accuracy"] for j in range(N)])
r4 = json.loads((R4 / "m1_variants_eval.json").read_text())
const = np.array(r4["const"]["per_rope"])
res = {"lookup": lk.tolist(), "stored_model": ACC.tolist(), "const_round4": const.tolist()}


def score(preds):
    m = [acc_from_pred(j, preds[j]) for j in range(N)]
    return {k: np.array([x[k] for x in m]) for k in ("accuracy", "within20", "near_failure")}


minutes = 0.0
for v, label in VARS.items():
    if not all((HERE / "out" / v / f"{j}.json").exists() for j in range(N)):
        print("missing folds for", v)
        continue
    ens, per_seed = [], []
    for j in range(N):
        o = json.loads((HERE / "out" / v / f"{j}.json").read_text())
        assert np.array_equal(np.array(o["true_rem"]), np.array(CURVES[j]["true"]))
        rs = np.array(o["rem_per_seed"]); ens.append(rs.mean(0)); per_seed.append(rs); minutes += o["minutes"]
    s = score(ens)
    seeds = np.array([score([per_seed[j][k] for j in range(N)])["accuracy"] for k in range(3)])
    implied = [np.array(CURVES[j]["x"]) + np.clip(ens[j], 0, None) for j in range(N)]
    res[v] = {"label": label, "per_rope": s["accuracy"].tolist(), "mean": float(s["accuracy"].mean()),
              "within20": float(s["within20"].mean()), "near_failure": float(s["near_failure"].mean()),
              "groups": {g: float(s["accuracy"][ix].mean()) for g, ix in GROUPS.items()},
              "seed_means": seeds.mean(1).tolist(),
              "implied_cv_per_rope": [float(x.std() / x.mean() * 100) for x in implied],
              "vs_model": paired(ACC, s["accuracy"]), "vs_lookup": paired(s["accuracy"], lk), "vs_const": paired(s["accuracy"], const)}
for ref in ("vs_model", "vs_lookup", "vs_const"):
    fam = [v for v in VARS if v in res]
    for v, a in zip(fam, holm([res[v][ref]["p"] for v in fam])):
        res[v][ref]["p_holm"] = float(a)
for v in VARS:
    if v in res:
        r = res[v]
        print(f"{v:10s} {r['mean']:5.1f}  w20 {r['within20']:4.0f}  near {r['near_failure']:4.0f}  seeds {np.round(r['seed_means'], 1).tolist()}")
        for ref, name in (("vs_model", "final model minus variant"), ("vs_lookup", "variant minus lookup"), ("vs_const", "variant minus constant image")):
            d = r[ref]
            print(f"   {name:30s} {d['diff']:+.2f} ({d['lo']:.2f}, {d['hi']:.2f})  better/worse {d['better_on']}/{d['worse_on']}  p={d['p']:.3f}  Holm {d['p_holm']:.3f}")
        print("   per rope", np.round(r["per_rope"], 1).tolist(), " implied-life CV %", np.round(r["implied_cv_per_rope"], 1).tolist())

for key, sfx in (("mae_pretraining", ""),) + ((("mae_pretraining_m50", "_m50"),) if M50 else ()):
    mae = {}
    for k in range(N):
        f = HERE / f"logs/mae_fold{k}{sfx}.json"
        if f.exists():
            o = json.loads(f.read_text()); mae[k] = {"first": o["loss"][0], "last": o["loss"][-1], "minutes": o["minutes"]}
    res[key] = mae
    if mae:
        print("%s: MAE loss first/last epoch (mean over folds): %.3f / %.3f; minutes per fold %.1f" % (key,
            np.mean([m["first"] for m in mae.values()]), np.mean([m["last"] for m in mae.values()]), np.mean([m["minutes"] for m in mae.values()])))
res["variant_job_minutes_total"] = minutes
(HERE / f"evaluate_ssl{TAG}.json").write_text(json.dumps(res, indent=1, default=float))
print("wrote", HERE / f"evaluate_ssl{TAG}.json")

series = [("Final model (ImageNet ViT-H/14)", ACC), ("Constant image (round 4)", const)] + \
         [(VARS[v], np.array(res[v]["per_rope"])) for v in VARS if v in res]
fig, ax = plt.subplots(figsize=(7.2 if not M50 else 9, 2.6))
w = 0.8 / len(series)
for i, (name, acc) in enumerate(series):
    ax.bar(np.arange(N) + (i - (len(series) - 1) / 2) * w, acc, w, label=f"{name} ({acc.mean():.1f})")
ax.plot(range(N), lk, "k_", ms=10, label=f"Image-free lookup ({lk.mean():.1f})")
ax.set_xticks(range(N)); ax.set_xticklabels([str(j + 1) for j in range(N)])
ax.set_xlabel("Rope"); ax.set_ylabel("RUL accuracy (%)"); ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower left")
fig.savefig(HERE / f"figures/ssl_variants{TAG}.png", dpi=200, bbox_inches="tight")
print("wrote", HERE / f"figures/ssl_variants{TAG}.png")
