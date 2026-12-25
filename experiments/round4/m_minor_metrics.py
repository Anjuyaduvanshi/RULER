"""R4-m4 and R4-m5: late overestimation, alpha-lambda and prognostic horizon for the comparison methods (from their stored
per-inspection predictions), and the floor of the Holm-adjusted exact Wilcoxon p-values.

  MPLBACKEND=Agg python m_minor_metrics.py

Definitions as in Table 'progmetrics' of the manuscript; the script first checks that it reproduces the stored values of the
proposed model and the lookup (late overestimation 22.1 / 18.2%, alpha-lambda 8/11, 6/11 and 7/11, 5/11, horizon 58.5 / 65.4%).
Writes m_minor_metrics.json and figures/m_minor_metrics.png.
"""
import contextlib
import importlib
import io
import os
import sys
import warnings
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from common import CURVES, FIG, LIVES, N, V2, dump, lookup_life


def prog(j, pred):
    rem = np.array(CURVES[j]["true"]); c = np.array(CURVES[j]["x"]); life = LIVES[j]; pred = np.clip(np.asarray(pred), 0, None)
    err = pred - rem
    late = rem <= np.quantile(rem, 0.25)
    lo = 100 * np.mean(err[late] > 0.1 * life)
    f = c / life
    al = {}
    for lam in (0.5, 0.75):
        i = int(np.argmin(np.abs(f - lam)))
        al[lam] = bool(abs(err[i]) <= 0.2 * rem[i])
    ok = np.abs(err) <= 0.1 * life
    bad = np.flatnonzero(~ok)
    start = 0 if len(bad) == 0 else bad[-1] + 1
    ph = 0.0 if start >= len(rem) else 100 * rem[start] / life
    return lo, al[0.5], al[0.75], ph


def summary(preds):
    r = [prog(j, preds[j]) for j in range(N)]
    return {"late_over": float(np.mean([x[0] for x in r])), "al05": int(sum(x[1] for x in r)), "al075": int(sum(x[2] for x in r)),
            "horizon": float(np.mean([x[3] for x in r])), "late_over_per_rope": [x[0] for x in r]}


out = {"proposed": summary([c["pred"] for c in CURVES]),
       "lookup": summary([lookup_life(j) - np.array(CURVES[j]["x"]) for j in range(N)])}
print(out["proposed"], out["lookup"])

os.environ["ROPE_LOADS"] = "whatif"  # Table 1 loads in the comparison code
sys.path.insert(0, str(V2 / "comparison/code"))
warnings.filterwarnings("ignore")
stops = importlib.import_module("stops"); stops.FEATURES = Path(__file__).resolve().parents[2] / "data" / "prepared" / "features.h5"
with contextlib.redirect_stdout(io.StringIO()):
    mt = importlib.import_module("model_tests"); rac = importlib.import_module("rul_accuracy")
    d = mt.load_data(); P = rac.collect(d)
ROWS = {"Wear fraction": "m2_straight_wear_target", "Stage-aware (OWA)": "OWA fusion, stage target", "EarlierConfig": "EarlierConfig",
        "Survival fusion": "1D-CNN + Weibull with load fusion", "FatigueCV ResNet-50": "FatigueCV ResNet-50",
        "TabICL": "m4_tabicl_measurements", "Single-point regression": "PSR_AER_linear_no_rectification",
        "Similarity (Li)": "Li_et_al._similarity_alone_worst_section_change",
        "Hierarchical Bayes (Jia)": "Hierarchical_Bayes_(Jia_et_al.)_worst_section_change",
        "Frozen ViT + Gaussian (Kenneweg)": "m5_frozen_ViT_and_measurements_gaussian"}
for k, v in ROWS.items():
    preds = []
    for j in range(N):
        assert np.array_equal(d["rem"][d["rope"] == j], np.array(CURVES[j]["true"]))
        preds.append(np.clip(np.expm1(P[v][j]), 0, None))
    out[k] = summary(preds)
    print(f"{k:34s} late over {out[k]['late_over']:5.1f}  a-l 0.5 {out[k]['al05']}/11  0.75 {out[k]['al075']}/11  horizon {out[k]['horizon']:5.1f}")

# floor of the exact two-sided Wilcoxon p with n = 11, and after Holm over 12
pmin = min(wilcoxon(np.array(s) * np.arange(1, 12), np.zeros(11)).pvalue for s in [np.ones(11)])
out["wilcoxon_min_p_n11"] = float(pmin); out["holm12_floor"] = float(12 * pmin)
print("min exact p", pmin, "Holm x12", 12 * pmin)
dump("m_minor_metrics", out)

names = list(out)[:12]
fig, ax = plt.subplots(figsize=(7.2, 2.4))
ax.bar(range(len(names)), [out[k]["late_over"] for k in names], color="#2a63c4")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=6)
ax.set_ylabel("Late overestimation (%)")
fig.savefig(FIG / "m_minor_metrics.png", dpi=200, bbox_inches="tight"); print("figure", FIG / "m_minor_metrics.png")
