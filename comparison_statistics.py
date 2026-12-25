"""Image-free baselines and the statistics of the comparison table (manuscript Table 3 and Section 6).

  python comparison_statistics.py

Reads only stored results (no training, no GPU):
  results/results.json   per-inspection predictions of the proposed model, lives and loads of the ropes, and the
                         per-rope accuracies of the comparison methods (nine used; the categorical-load baseline is excluded) (written by evaluate.py)
Computes
  - the two image-free baselines of Section 6: the load--life lookup (mean life of the training ropes at the test load,
    else log--log interpolation between neighbouring training loads, loads outside the training range clipped) and the
    power-law curve log N = a + b log L fitted to the ten training ropes (clipped and, for reference, unclipped);
  - the mean RUL accuracy of the proposed model with its t-interval and BCa bootstrap interval (10,000 resamples);
  - for the eleven comparison rows of the table: the mean paired difference (proposed minus method) with its
    t-interval, the ropes on which the proposed model is better/worse by more than 0.5 points, and the two-sided exact
    Wilcoxon signed-rank p, Holm-adjusted over the eleven comparisons.
Writes results/statistics.json and figures/fig_statistics.{pdf,png} (paired differences with their intervals).
"""
import json

import numpy as np
from scipy.stats import bootstrap, t as tdist, wilcoxon

import plots
from config import RESULTS
from evaluate import measures

res = json.loads((RESULTS / "results.json").read_text())
loads = np.array(res["loads"], float)
lives = np.array(res["lives"], float)
n = len(lives)
curves = res["model"]["curves"]
acc = np.array(res["model"]["per_rope_accuracy"])


def lookup_life(j):
    """Mean life of the training ropes at the load of rope j, else log-log interpolation; load clipped to the range."""
    tr = [i for i in range(n) if i != j]
    L = np.array(sorted(set(loads[tr])))
    N = np.array([lives[[i for i in tr if loads[i] == l]].mean() for l in L])
    x = np.clip(loads[j], L.min(), L.max())
    return float(np.exp(np.interp(np.log(x), np.log(L), np.log(N))))


def powerlaw_life(j, clip=True):
    """log N = a + b log L fitted by least squares to the ten training ropes, evaluated at the (clipped) load of rope j."""
    tr = [i for i in range(n) if i != j]
    b, a = np.polyfit(np.log(loads[tr]), np.log(lives[tr]), 1)
    x = np.clip(loads[j], loads[tr].min(), loads[tr].max()) if clip else loads[j]
    return float(np.exp(a + b * np.log(x)))


def baseline(lifefn):
    """Per-rope measures of predicting RUL = max(life - cycles run, 0) with an image-free life."""
    rows = []
    for j in range(n):
        c, rem = np.array(curves[j]["x"]), np.array(curves[j]["true"])
        rows.append(measures(rem, np.clip(lifefn(j) - c, 0, None), lives[j]))
    return {k: np.array([r[k] for r in rows]) for k in ("accuracy", "within20", "near_failure")}


def tci(x):
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    q = tdist.ppf(0.975, len(x) - 1)
    return float(m), float(m - q * s), float(m + q * s)


def holm(ps):
    ps = np.asarray(ps, float)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def paired(ours, other):
    d = np.asarray(ours) - np.asarray(other)
    m, lo, hi = tci(d)
    p = float(wilcoxon(ours, other, method="exact").pvalue) if np.any(d != 0) else 1.0
    return {"diff": m, "lo": lo, "hi": hi, "better_on": int((d > 0.5).sum()), "worse_on": int((d < -0.5).sum()), "p": p}


def main():
    lk, pw = baseline(lookup_life), baseline(powerlaw_life)
    pw_unclipped = baseline(lambda j: powerlaw_life(j, clip=False))
    m, lo, hi = tci(acc)
    bca = bootstrap((acc,), np.mean, n_resamples=10000, method="BCa", random_state=0).confidence_interval
    out = {"proposed": {"accuracy": m, "t_ci": [lo, hi], "bca_ci": [float(bca.low), float(bca.high)], "median": float(np.median(acc)),
                        "per_rope_accuracy": acc.tolist()},
           "baselines": {name: {"accuracy": float(v["accuracy"].mean()), "within20": float(v["within20"].mean()),
                                "near_failure": float(v["near_failure"].mean()), "per_rope_accuracy": v["accuracy"].tolist()}
                         for name, v in (("lookup", lk), ("power_law", pw), ("power_law_unclipped", pw_unclipped))},
           "comparison": {}}
    others = {"Load-life lookup (image-free)": lk["accuracy"], "Power-law load-life curve (image-free)": pw["accuracy"]}
    # the categorical-load baseline (our earlier, unpublished configuration) was removed from the manuscript (2026-12-25);
    # its point is covered by the design-study variant with a categorical load embedding
    excluded = {"Categorical-load baseline (earlier configuration)"}
    others.update({name: np.array(row["per_rope_accuracy"]) for name, row in res["related_work"].items() if name not in excluded})
    rows = {name: {"accuracy": float(np.mean(a)), **paired(acc, a)} for name, a in others.items()}
    for name, p_holm in zip(rows, holm([r["p"] for r in rows.values()])):
        rows[name]["p_holm"] = float(p_holm)
    out["comparison"] = rows
    (RESULTS / "statistics.json").write_text(json.dumps(out, indent=1))

    print(f"proposed model: {m:.1f}% (t-CI {lo:.1f}-{hi:.1f}; BCa {bca.low:.1f}-{bca.high:.1f}; median {np.median(acc):.1f})")
    print(f"power law without clipping: {pw_unclipped['accuracy'].mean():.1f}%")
    print(f"{'method':48s} {'acc.':>5s} {'diff (95% CI)':>20s} {'better':>6s} {'p':>6s} {'Holm p':>7s}")
    for name, r in rows.items():
        print(f"{name[:48]:48s} {r['accuracy']:5.1f} {r['diff']:6.1f} ({r['lo']:5.1f}, {r['hi']:5.1f}) {r['better_on']:3d}/{n} "
              f"{r['p']:6.3f} {r['p_holm']:7.3f}")
    print("wrote", RESULTS / "statistics.json")

    # figure: paired differences with 95% t-intervals
    names = list(rows)[::-1]
    fig, ax = plots.plt.subplots(figsize=(7.2, 3.6))
    for i, name in enumerate(names):
        r = rows[name]
        ax.plot([r["lo"], r["hi"]], [i, i], color=plots.GREY, lw=1.2)
        ax.plot(r["diff"], i, "o", color=plots.BLUE, ms=4)
    ax.axvline(0, color=plots.INK, lw=0.6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.set_xlabel("Proposed model minus method, RUL accuracy (points, 95% CI)")
    plots.clean(ax)
    fig.tight_layout()
    plots.save(fig, plots.FIGURES / "fig_statistics")


if __name__ == "__main__":
    main()
