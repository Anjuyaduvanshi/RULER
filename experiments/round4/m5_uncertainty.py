"""R4-M5: rope-level life intervals from the leave-one-rope-out (LORO) outputs, and retirement on the lower bound.

  MPLBACKEND=Agg python m5_uncertainty.py

Model: per-rope residual e_i = log(mean implied life / true life) from results.json. For held-out rope j, the
calibration set is the residuals of the other ten ropes (jackknife+-type, but the ten residuals come from LORO
models that saw rope j, so this is slightly optimistic; exact CV+ would need inner folds). With 10 calibration
values the split-conformal quantile for level 1 - a is the ceil((10 + 1)(1 - a))-th smallest |e|; no level above
10/11 = 90.9% can be certified (the 11th order statistic does not exist).
Interval for the life at inspection t: [N_t exp(-q), N_t exp(+q)] with N_t the implied life at t.
Retirement: first inspection with c_t >= N_t exp(-q) (lower bound reached), else the rope fails first.
Lookup: the same with the lookup life; and a parametric lognormal scatter of life at a load, with the pooled
within-load SD of log life from the training ropes (ropes with a same-load partner), z-quantile.
Writes m5_uncertainty.json and figures/m5_retirement.png.
"""
import math

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from common import CURVES, FIG, LIVES, LOADS, N, dump, lookup_life

rows = {}
implied = [np.array(c["x"]) + np.array(c["pred"]) for c in CURVES]
e_model = np.array([math.log(implied[j].mean() / LIVES[j]) for j in range(N)])
lk = np.array([lookup_life(j) for j in range(N)])
e_look = np.log(lk / LIVES)


def pooled_within_sd(train):
    ss, dof = 0.0, 0
    for l in set(LOADS[train]):
        g = [i for i in train if LOADS[i] == l]
        if len(g) > 1:
            x = np.log(LIVES[g]); ss += ((x - x.mean()) ** 2).sum(); dof += len(g) - 1
    return math.sqrt(ss / dof)


def conformal_q(res, level):
    k = math.ceil((len(res) + 1) * level)
    return np.inf if k > len(res) else float(np.sort(np.abs(res))[k - 1])


def policy(j, lives_t, q):
    """lives_t: estimated life at each inspection. Retire when c >= lower bound; returns life used, failed, covered."""
    c = np.array(CURVES[j]["x"])
    lower = lives_t * math.exp(-q)
    hit = np.flatnonzero(c >= lower)
    failed = len(hit) == 0
    used = 1.0 if failed else c[hit[0]] / LIVES[j]
    covered_all = float(np.mean((LIVES[j] >= lives_t * math.exp(-q)) & (LIVES[j] <= lives_t * math.exp(q))))  # share of inspections
    covered_mean = bool(abs(math.log(lives_t.mean() / LIVES[j])) <= q)
    return used, failed, covered_mean, covered_all, float(np.mean(2 * np.sinh(q) * lives_t / LIVES[j]))


def fixed(j, lives_t, thr):
    """Manuscript policy: retire when the estimated fraction of life used c/N_t reaches thr."""
    c = np.array(CURVES[j]["x"])
    hit = np.flatnonzero(c / lives_t >= thr)
    failed = len(hit) == 0 or c[hit[0]] / LIVES[j] > 1
    return (1.0 if failed else c[hit[0]] / LIVES[j]), failed


def summarise(name, per):
    used = np.array([p[0] for p in per]); failed = np.array([p[1] for p in per])
    out = {"failed_ropes": [j + 1 for j in range(N) if failed[j]], "n_failed": int(failed.sum()),
           "life_used_retired_mean": float(used[~failed].mean()) if (~failed).any() else None,
           "life_used_all_mean_failed_as_100": float(used.mean()), "life_used_per_rope": used.tolist()}
    if len(per[0]) > 2:
        out.update(coverage_mean_life=float(np.mean([p[2] for p in per])), coverage_inspections_mean_over_ropes=float(np.mean([p[3] for p in per])),
                   mean_relative_width=float(np.mean([p[4] for p in per])))
    rows[name] = out
    print(f"{name:45s} failed {out['failed_ropes']}  used(retired) {out['life_used_retired_mean']}  used(all) {out['life_used_all_mean_failed_as_100']:.3f}"
          + (f"  cover {out['coverage_mean_life']:.2f}/{out['coverage_inspections_mean_over_ropes']:.2f} width {out['mean_relative_width']:.2f}" if len(per[0]) > 2 else ""))


print("residuals model", np.round(e_model, 3), "SD", e_model.std(ddof=1))
print("residuals lookup", np.round(e_look, 3), "SD", e_look.std(ddof=1))
rows["residual_model"] = e_model.tolist(); rows["residual_lookup"] = e_look.tolist()
rows["sd_model"] = float(e_model.std(ddof=1)); rows["sd_lookup"] = float(e_look.std(ddof=1))
rows["pooled_within_load_sd_all"] = pooled_within_sd(list(range(N)))
rows["max_certifiable_level"] = 10 / 11

for level in (0.8, 0.9):
    for name, e, lt in (("model", e_model, lambda j: implied[j]), ("lookup", e_look, lambda j: np.full(len(CURVES[j]["x"]), lk[j]))):
        per = []
        for j in range(N):
            q = conformal_q(np.delete(e, j), level)
            per.append(policy(j, lt(j), q) + (q,))
        summarise(f"conformal {int(level * 100)}% {name}", per)
        rows[f"conformal {int(level * 100)}% {name}"]["q_per_rope"] = [p[5] for p in per]

# parametric lognormal scatter of life at a load (lookup centre), SD from the training ropes of each fold
for level in (0.8, 0.9):
    per = []
    for j in range(N):
        tr = [i for i in range(N) if i != j]
        s = pooled_within_sd(tr)
        q = norm.ppf(0.5 + level / 2) * s * math.sqrt(1 + 1 / 2)  # prediction SD with the centre a mean of ~2 ropes
        per.append(policy(j, np.full(len(CURVES[j]["x"]), lk[j]), q) + (q,))
    summarise(f"lognormal {int(level * 100)}% lookup", per)
    per = []
    for j in range(N):
        tr = [i for i in range(N) if i != j]
        q = norm.ppf(0.5 + level / 2) * pooled_within_sd(tr) * math.sqrt(1 + 1 / 2)
        per.append(policy(j, implied[j], q) + (q,))
    summarise(f"lognormal {int(level * 100)}% model", per)

for thr in (0.9, 0.75):  # the manuscript's model policy uses the stage head; here c/N_t from the RUL head, for reference
    summarise(f"fixed {int(thr * 100)}% model (RUL head)", [fixed(j, implied[j], thr) for j in range(N)])
    summarise(f"fixed {int(thr * 100)}% lookup", [fixed(j, np.full(len(CURVES[j]["x"]), lk[j]), thr) for j in range(N)])

dump("m5_uncertainty", rows)

fig, ax = plt.subplots(figsize=(7.2, 2.6))
names = ["fixed 90% lookup", "fixed 75% lookup", "conformal 80% model", "conformal 90% model", "lognormal 90% model", "conformal 90% lookup"]
w = 0.13
for k, nm in enumerate(names):
    u = np.array(rows[nm]["life_used_per_rope"]) * 100
    f = np.isin(np.arange(1, N + 1), rows[nm]["failed_ropes"])
    x = np.arange(N) + (k - len(names) / 2) * w
    ax.bar(x[~f], u[~f], w, label=nm)
    ax.bar(x[f], u[f], w, color="black")
ax.set_xticks(range(N)); ax.set_xticklabels([str(j + 1) for j in range(N)]); ax.set_xlabel("Rope")
ax.set_ylabel("True life used at retirement (%)"); ax.set_ylim(40, 102); ax.legend(frameon=False, fontsize=6, ncol=3)
ax.set_title("Retirement policies (black: rope fails before retirement)", fontsize=8)
fig.savefig(FIG / "m5_retirement.png", dpi=200, bbox_inches="tight")
print("figure", FIG / "m5_retirement.png")
