"""R6-M5: predicted RUL near the end of life (stored predictions only; CPU).

  MPLBACKEND=Agg python a4_end_of_life.py

For each rope: predicted remaining cycles at the last intact inspection (true RUL 0) and at the inspection closest to
95% of life, in cycles, in % of life and in inspection intervals, for
  - the RUL head of the final model (results.json curves 'pred'),
  - the stage-head route: f_hat -> RUL = c (1 - f_hat) / f_hat (the life implied by the fraction of life used),
  - the image-free load-life lookup, max(N_lookup - c, 0).
Also: RUL accuracy of the stage-head route over the whole life (below f_hat = 0.05 the RUL head is used, as in inference.py),
the share of the last 5% / 10% of life with RUL overestimated by > 10% of life, and the RUL-head prediction at the
inspection where the retirement rule (f_hat >= 0.75 / 0.90) fires.
Writes a4_end_of_life.json and figures/a4_end_of_life.png.
"""
import matplotlib.pyplot as plt
import numpy as np

from common6 import ACC, CURVES, CYC, FIG, LIVES, N, TRUE_REM, dump, lookup_life, rul_acc

interval = np.array([CYC[j][1] - CYC[j][0] for j in range(N)])
out = {"per_rope": [], "notes": "pred in cycles; pct = % of the rope's life; intervals = cycles / inspection interval"}
route_acc, head_acc = [], []
for j in range(N):
    c, true = CYC[j], TRUE_REM[j]
    head = np.array(CURVES[j]["pred"], float)
    f_hat = np.clip(np.array(CURVES[j]["used_pred"], float), 1e-6, 1)
    route = np.where(f_hat >= 0.05, c * (1 - f_hat) / f_hat, head)  # as inference.py: RUL head below f_hat = 0.05
    lk = np.clip(lookup_life(j) - c, 0, None)
    route_acc.append(rul_acc(j, route)); head_acc.append(rul_acc(j, head))
    k95 = int(np.argmin(np.abs(c / LIVES[j] - 0.95)))
    row = {"rope": j + 1, "life": float(LIVES[j]), "interval": float(interval[j]), "f_at_95": float(c[k95] / LIVES[j]),
           "true_rem_at_95": float(true[k95])}
    for name, p in (("head", head), ("stage_route", route), ("lookup", lk)):
        row[name] = {"last": float(p[-1]), "last_pct": float(100 * p[-1] / LIVES[j]), "last_intervals": float(p[-1] / interval[j]),
                     "at95": float(p[k95]), "at95_err_pct": float(100 * (p[k95] - true[k95]) / LIVES[j]),
                     "last5_over10_share": float(100 * np.mean((p - true)[c >= 0.95 * LIVES[j]] > 0.1 * LIVES[j])),
                     "last10_over10_share": float(100 * np.mean((p - true)[c >= 0.90 * LIVES[j]] > 0.1 * LIVES[j]))}
    for thr in (0.75, 0.90):
        h = np.flatnonzero(np.array(CURVES[j]["used_pred"]) >= thr)
        row[f"retire_{thr}"] = None if not len(h) else {"true_used": float(c[h[0]] / LIVES[j]), "head_rul_then": float(head[h[0]]),
                                                         "true_rem_then": float(true[h[0]])}
    out["per_rope"].append(row)
assert np.allclose(head_acc, ACC)
for name in ("head", "stage_route", "lookup"):
    v = np.array([r[name]["last"] for r in out["per_rope"]]); pct = np.array([r[name]["last_pct"] for r in out["per_rope"]])
    iv = np.array([r[name]["last_intervals"] for r in out["per_rope"]])
    out[f"{name}_summary"] = {"last_mean_cycles": float(v.mean()), "last_median_cycles": float(np.median(v)),
                              "last_mean_pct": float(pct.mean()), "last_median_pct": float(np.median(pct)),
                              "ropes_last_ge_10_intervals": int((iv >= 10).sum()), "ropes_last_ge_15_intervals": int((iv >= 15).sum()),
                              "last5_over10_mean_share": float(np.mean([r[name]["last5_over10_share"] for r in out["per_rope"]]))}
out["stage_route_rul_accuracy"] = {"per_rope": route_acc, "mean": float(np.mean(route_acc))}
out["head_rul_accuracy_mean"] = float(np.mean(head_acc))
# RUL-head floor: smallest prediction anywhere for each rope
out["head_min_pred"] = [float(np.min(CURVES[j]["pred"])) for j in range(N)]
dump("a4_end_of_life", out)

print(f"{'rope':>4} {'life':>6} | head last (cyc, %life, int) | stage route last | lookup last | head at95 err%")
for r in out["per_rope"]:
    h, s, l = r["head"], r["stage_route"], r["lookup"]
    print(f"{r['rope']:4d} {r['life']:6.0f} | {h['last']:6.0f} {h['last_pct']:5.1f} {h['last_intervals']:5.1f} | {s['last']:6.0f} {s['last_pct']:5.1f} {s['last_intervals']:5.1f} | {l['last']:6.0f} {l['last_pct']:5.1f} | {h['at95_err_pct']:+5.1f} {s['at95_err_pct']:+5.1f} {l['at95_err_pct']:+5.1f}")
for name in ("head", "stage_route", "lookup"):
    print(name, {k: round(v, 2) for k, v in out[f"{name}_summary"].items()})
print("stage-route RUL accuracy", round(out["stage_route_rul_accuracy"]["mean"], 2))

fig, axes = plt.subplots(3, 4, figsize=(11, 7))
for j, ax in enumerate(axes.flat[:N]):
    c = CYC[j] / LIVES[j]; m = c >= 0.75
    ax.plot(c[m], 100 * TRUE_REM[j][m] / LIVES[j], "k", lw=1, label="true")
    ax.plot(c[m], 100 * np.array(CURVES[j]["pred"])[m] / LIVES[j], color="#2a63c4", lw=1, label="RUL head")
    f_hat = np.clip(np.array(CURVES[j]["used_pred"]), 1e-6, 1)
    ax.plot(c[m], 100 * (CYC[j] * (1 - f_hat) / f_hat)[m] / LIVES[j], color="#d9822b", lw=1, label="stage-head route")
    ax.plot(c[m], 100 * np.clip(lookup_life(j) - CYC[j], 0, None)[m] / LIVES[j], color="grey", ls="--", lw=1, label="lookup")
    ax.set_title(f"Rope {j + 1}", fontsize=8); ax.tick_params(labelsize=7)
    if j == 0:
        ax.legend(fontsize=6, frameon=False)
axes.flat[-1].axis("off")
fig.supxlabel("Fraction of life used (last quarter)"); fig.supylabel("RUL (% of life)")
fig.tight_layout(); fig.savefig(FIG / "a4_end_of_life.png", dpi=150)
print("wrote", FIG / "a4_end_of_life.png")
