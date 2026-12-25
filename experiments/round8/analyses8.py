"""Analyses from stored predictions requested by the five reviews of 2026-12-22 (no retraining).

  1  error metrics for every method: MAE and RMSE in cycles, RMSE in % of life, mean signed error (% of life),
     PHM08-type asymmetric score on the error in % of life (late errors penalised more: exp(d/10)-1 for d>0,
     exp(-d/13)-1 for d<0), late overestimation, alpha-lambda (0.5, 0.75; alpha 0.2), prognostic horizon
  2  seed spread of the proposed model (three single-seed models; per-rope SD over seeds)
  3  scatter of life at each load level (coefficient of variation)
  4  exact (Clopper-Pearson) 95% intervals for the retirement outcomes (2/11 failures at 90%, 0/11 at 75%)
  5  equivalence: 90% t-CIs of paired differences against a +-2-point margin (TOST at alpha 0.05), for the variants
     reported as 'no detectable difference'
  6  checks raised by the reviewers: unrounded differences, lookup gap with and without a same-load training rope,
     the rope below 83%, predictions at the first inspections of ropes 8 and 10, agreement of the two heads
Writes analyses8.json and figures/analyses8.(pdf|png).   MPLBACKEND=Agg python analyses8.py
"""
import contextlib
import importlib
import io
import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta, t as tdist

HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "round4"
sys.path.insert(0, str(R4))
from common import ACC, CURVES, LIVES, LOADS, N, V2, acc_from_pred, lookup_life, paired  # noqa: E402

V2RES = json.loads((V2 / "results/results.json").read_text())


def metrics(j, pred):
    rem = np.array(CURVES[j]["true"], float); c = np.array(CURVES[j]["x"], float); life = LIVES[j]
    pred = np.clip(np.asarray(pred, float), 0, None)
    err = pred - rem
    d = 100 * err / life
    phm = np.where(d > 0, np.exp(d / 10) - 1, np.exp(-d / 13) - 1)
    late = rem <= np.quantile(rem, 0.25)
    f = c / life
    al = [bool(abs(err[int(np.argmin(np.abs(f - lam)))]) <= 0.2 * rem[int(np.argmin(np.abs(f - lam)))]) for lam in (0.5, 0.75)]
    ok = np.abs(err) <= 0.1 * life
    bad = np.flatnonzero(~ok)
    start = 0 if len(bad) == 0 else bad[-1] + 1
    return {"acc": acc_from_pred(j, pred)["accuracy"], "mae_cyc": float(np.abs(err).mean()), "rmse_cyc": float(np.sqrt((err ** 2).mean())),
            "rmse_pct": float(np.sqrt((d ** 2).mean())), "bias_pct": float(d.mean()), "phm": float(phm.mean()),
            "late_over": float(100 * np.mean(err[late] > 0.1 * life)), "late_bias_pct": float(d[late].mean()),
            "al05": al[0], "al075": al[1], "horizon": 0.0 if start >= len(rem) else float(100 * rem[start] / life)}


def summarise(preds):
    rows = [metrics(j, preds[j]) for j in range(N)]
    s = {k: float(np.mean([r[k] for r in rows])) for k in ("acc", "mae_cyc", "rmse_cyc", "rmse_pct", "bias_pct", "phm", "late_over", "late_bias_pct", "horizon")}
    s["al05"] = int(sum(r["al05"] for r in rows)); s["al075"] = int(sum(r["al075"] for r in rows))
    s["phm_per_rope"] = [r["phm"] for r in rows]; s["bias_per_rope"] = [r["bias_pct"] for r in rows]
    return s


def loro_preds(path_tpl):
    return [np.mean(json.loads(Path(str(path_tpl).format(j=j)).read_text())["rem_per_seed"], 0) for j in range(N)]


res = {}
# ---- 1  error metrics
preds = {"Proposed model": [c["pred"] for c in CURVES],
         "Load-life lookup": [lookup_life(j) - np.array(CURVES[j]["x"]) for j in range(N)],
         "Image-free MLP": loro_preds(HERE / "out/imagefree_mlp/{j}.json"),
         "Constant image": loro_preds(R4 / "out/const/{j}.json")}
os.environ["ROPE_LOADS"] = "whatif"
sys.path.insert(0, str(V2 / "comparison/code"))
warnings.filterwarnings("ignore")
stops = importlib.import_module("stops"); stops.FEATURES = Path(__file__).resolve().parents[2] / "data" / "prepared" / "features.h5"
with contextlib.redirect_stdout(io.StringIO()):
    mt = importlib.import_module("model_tests"); rac = importlib.import_module("rul_accuracy")
    d = mt.load_data(); P = rac.collect(d)
ROWS = {"Wear fraction": "m2_straight_wear_target", "Stage-aware (OWA)": "OWA fusion, stage target",
        "Categorical-load baseline": "EarlierConfig", "Survival fusion": "1D-CNN + Weibull with load fusion",
        "FatigueCV ResNet-50": "FatigueCV ResNet-50", "TabICL": "m4_tabicl_measurements",
        "Single-point regression": "PSR_AER_linear_no_rectification",
        "Similarity (Li)": "Li_et_al._similarity_alone_worst_section_change",
        "Hierarchical Bayes (Jia)": "Hierarchical_Bayes_(Jia_et_al.)_worst_section_change",
        "Frozen ViT + Gaussian (Kenneweg)": "m5_frozen_ViT_and_measurements_gaussian"}
for k, v in ROWS.items():
    pr = []
    for j in range(N):
        assert np.array_equal(d["rem"][d["rope"] == j], np.array(CURVES[j]["true"]))
        pr.append(np.clip(np.expm1(P[v][j]), 0, None))
    preds[k] = pr
res["metrics"] = {k: summarise(v) for k, v in preds.items()}
assert abs(res["metrics"]["Proposed model"]["acc"] - ACC.mean()) < 1e-6

# ---- 2  seed spread of the proposed model (round-4 re-run, identical to the stored predictions)
seed_acc = []
for j in range(N):
    o = json.loads((R4 / f"out/proposed/{j}.json").read_text())
    seed_acc.append([acc_from_pred(j, np.array(p))["accuracy"] for p in o["rem_per_seed"]])
seed_acc = np.array(seed_acc)  # ropes x seeds
res["seeds"] = {"single_seed_means": seed_acc.mean(0).tolist(), "per_rope_sd": seed_acc.std(1, ddof=1).tolist(),
                "mean_per_rope_sd": float(seed_acc.std(1, ddof=1).mean()), "max_per_rope_sd": float(seed_acc.std(1, ddof=1).max())}

# ---- 3  scatter of life at each load
scatter = {}
for load in sorted(set(LOADS)):
    lv = LIVES[LOADS == load]
    scatter[int(load)] = {"lives": lv.tolist(), "cv_pct": float(100 * lv.std(ddof=1) / lv.mean()) if len(lv) > 1 else None,
                          "range_pct": float(100 * (lv.max() - lv.min()) / lv.mean()) if len(lv) > 1 else None}
res["life_scatter"] = scatter


# ---- 4  exact intervals for retirement outcomes
def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    one_sided = 1 - 0.05 ** (1 / n) if k == 0 else None
    return {"k": k, "n": n, "lo95": float(lo), "hi95": float(hi), "one_sided_upper95": one_sided}


res["retirement_bounds"] = {"at90": cp(2, 11), "at75": cp(0, 11)}


# ---- 5  equivalence (TOST, margin 2 points): 90% CI of proposed minus variant
def ci90(a, b):
    x = np.asarray(a) - np.asarray(b); m = x.mean(); s = x.std(ddof=1) / np.sqrt(len(x)); q = tdist.ppf(0.95, len(x) - 1)
    return float(m), float(m - q * s), float(m + q * s)


eq = {}
for name, path in (("Constant image", R4 / "out/const/{j}.json"), ("Images exchanged", R4 / "out/swap/{j}.json"),
                   ("Rope-band crops", R4 / "out/tiles/{j}.json"), ("DINOv2", R4 / "out/dinov2/{j}.json"),
                   ("Maximum pooling", R4 / "out/maxpool/{j}.json"), ("Image-free MLP", HERE / "out/imagefree_mlp/{j}.json")):
    acc = np.array([acc_from_pred(j, p)["accuracy"] for j, p in enumerate(loro_preds(path))])
    m, lo, hi = ci90(ACC, acc)
    eq[name] = {"accuracy": float(acc.mean()), "diff": m, "lo90": lo, "hi90": hi, "equivalent_within_2": bool(lo > -2 and hi < 2)}
res["equivalence_margin2"] = eq

# ---- 6  reviewer checks
lk = np.array([acc_from_pred(j, lookup_life(j) - np.array(CURVES[j]["x"]))["accuracy"] for j in range(N)])
partner = [j for j in range(N) if (LOADS == LOADS[j]).sum() > 1]
alone = [j for j in range(N) if j not in partner]
res["checks"] = {
    "model_minus_lookup_unrounded": float((ACC - lk).mean()),
    "lookup_gap_ropes_with_same_load_partner": {"ropes": [j + 1 for j in partner], "mean_gap": float((ACC - lk)[partner].mean())},
    "lookup_gap_ropes_without": {"ropes": [j + 1 for j in alone], "mean_gap": float((ACC - lk)[alone].mean()),
                                 "contribution_to_overall_gap": float((ACC - lk)[alone].sum() / N)},
    "ropes_below_83": {str(j + 1): float(ACC[j]) for j in range(N) if ACC[j] < 83},
    "first_inspections": {str(j + 1): {"cycles": CURVES[j]["x"][:4], "pred": [round(float(v)) for v in CURVES[j]["pred"][:4]],
                                       "true": CURVES[j]["true"][:4]} for j in (7, 9)},
}
# agreement of the two heads: implied life from the RUL head (c + RUL) and from the stage head (c / f_hat)
heads = []
for j in range(N):
    p = json.loads((V2 / f"results/predictions/rope{j}.json").read_text())
    c = np.array(CURVES[j]["x"], float); n_rul = c + np.expm1(np.array(p["pred"]))
    f = np.array(p["life_used"]); ok = (c > 0) & (f > 0.05)
    heads.append(float(np.median(np.abs(n_rul[ok] - c[ok] / f[ok]) / LIVES[j]) * 100))
res["checks"]["heads_median_life_disagreement_pct"] = heads
res["checks"]["heads_mean_disagreement_pct"] = float(np.mean(heads))

(HERE / "analyses8.json").write_text(json.dumps(res, indent=1, default=float))

# ---- print
print(f"{'method':34s} {'acc':>6s} {'MAE cyc':>8s} {'RMSE cyc':>9s} {'RMSE %':>7s} {'bias %':>7s} {'PHM':>6s} {'late over':>9s} {'a-l .5/.75':>10s} {'horizon':>7s}")
for k, s in res["metrics"].items():
    print(f"{k:34s} {s['acc']:6.1f} {s['mae_cyc']:8.0f} {s['rmse_cyc']:9.0f} {s['rmse_pct']:7.1f} {s['bias_pct']:+7.1f} {s['phm']:6.2f} {s['late_over']:9.1f} {s['al05']:>4d}/{s['al075']:<5d} {s['horizon']:7.1f}")
print("seeds:", np.round(res["seeds"]["single_seed_means"], 2), "per-rope SD mean/max", round(res["seeds"]["mean_per_rope_sd"], 2), round(res["seeds"]["max_per_rope_sd"], 2))
print("life scatter:", {k: (v["lives"], None if v["cv_pct"] is None else round(v["cv_pct"], 1)) for k, v in scatter.items()})
print("retirement bounds:", res["retirement_bounds"])
for k, v in eq.items():
    print(f"equivalence {k:18s} acc {v['accuracy']:.2f} diff {v['diff']:+.2f} 90% CI ({v['lo90']:.2f}, {v['hi90']:.2f}) within +-2: {v['equivalent_within_2']}")
print(json.dumps(res["checks"], indent=1, default=float))

# ---- figure: signed error (bias) and asymmetric score per method
names = list(res["metrics"])
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
axs[0].barh(names[::-1], [res["metrics"][k]["bias_pct"] for k in names[::-1]], color="#2a63c4")
axs[0].axvline(0, color="k", lw=0.8); axs[0].set_xlabel("Mean signed error (% of life)")
axs[1].barh(names[::-1], [res["metrics"][k]["late_over"] for k in names[::-1]], color="#c44e2a")
axs[1].set_xlabel("Late overestimation (%)"); axs[1].set_yticklabels([])
try:
    sys.path.insert(0, str(V2)); from fig14 import to14; to14(fig)
except Exception:
    pass
(HERE / "figures").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"analyses8.{ext}", dpi=300, bbox_inches="tight")
print("wrote", HERE / "analyses8.json", HERE / "figures/analyses8.pdf")
