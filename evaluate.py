"""Score the model and compare it with the related methods; save the results figures.

  python evaluate.py

Prints the per-rope table and the related-work table, writes results/results.json, and saves to figures/:
  fig_rul_curves          true and predicted RUL over each rope's life
  fig_per_rope_accuracy   RUL accuracy per rope
  fig_life_used           true and predicted fraction of life used over each rope's life
  fig_related_work        comparison with the related methods (Wilcoxon p, accuracy per rope)

Every measure is computed per rope and then averaged, so each rope counts equally.
- RUL accuracy: 100 - mean |error| as a % of the rope's life, floored at 0 per rope.
- Within 20%: share of stops whose prediction is within 20% of the rope's life.
- Near failure: share of stops in the last 25% of life whose prediction is within 10% of life.
- Life-used accuracy: 100 - mean |predicted - true fraction of life used| in percentage points, floored at 0 per rope;
  within 10 points: share of stops whose predicted fraction of life used is within 10 percentage points.
"""
import json

import numpy as np
from scipy.stats import wilcoxon

import plots
from config import LOAD_KN, PREDICTIONS, RESULTS, ROPES
from data import load_labels, truth


def measures(rem, pred, life):
    error = np.abs(pred - rem)
    late = rem <= np.quantile(rem, 0.25)
    return {"accuracy": max(0.0, 100 - 100 * error.mean() / life),
            "within20": 100 * (error <= 0.2 * life).mean(),
            "near_failure": 100 * (error[late] <= 0.1 * life).mean()}


def score(labels: dict) -> dict:
    """Scores of the model over the 11 ropes: remaining cycles and fraction of life used, per rope and averaged."""
    rows, curves = [], []
    for r in range(len(ROPES)):
        rem, elapsed = truth(labels, r)
        saved = json.loads((PREDICTIONS / f"rope{r}.json").read_text())
        cycles = np.clip(np.expm1(np.array(saved["pred"])), 0, None)
        used_true, used_pred = elapsed / labels["lives"][r], np.clip(saved["life_used"], 0, 1)
        error = np.abs(used_pred - used_true)
        row = measures(rem, cycles, labels["lives"][r])
        row.update(life_used_accuracy=max(0.0, 100 - 100 * error.mean()), life_used_within10=100 * (error <= 0.1).mean())
        rows.append(row)
        curves.append({"x": elapsed.tolist(), "true": rem.tolist(), "pred": cycles.tolist(),
                       "used_true": used_true.tolist(), "used_pred": used_pred.tolist()})
    out = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    out.update({f"per_rope_{k}": [float(x[k]) for x in rows] for k in rows[0]})
    out["curves"] = curves
    return out


def versus(ours, other):
    """Ropes where ours is better / worse by more than 0.5 points, and the two-sided Wilcoxon signed-rank p."""
    a, b = np.array(ours), np.array(other)
    return {"better_on": int((a - b > 0.5).sum()), "worse_on": int((b - a > 0.5).sum()),
            "p": float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0}


def main():
    labels = load_labels()
    full = score(labels)
    acc = np.array(full["per_rope_accuracy"])
    res = {"ropes": ROPES, "loads": [LOAD_KN[x] for x in ROPES], "lives": labels["lives"].tolist(), "model": full, "related_work": {}}

    print("Model, each rope left out of training")
    used = True
    print(f"{'rope':10s} {'load':>5s} {'life':>6s} {'acc':>6s} {'w20':>5s} {'near':>5s}" + ("   life used: acc  w10" if used else ""))
    for r, name in enumerate(ROPES):
        print(f"{name:10s} {LOAD_KN[name]:5d} {labels['lives'][r]:6d} {acc[r]:6.1f} {full['per_rope_within20'][r]:5.0f} {full['per_rope_near_failure'][r]:5.0f}"
              + (f"   {full['per_rope_life_used_accuracy'][r]:14.1f} {full['per_rope_life_used_within10'][r]:4.0f}" if used else ""))
    print(f"{'mean':23s} {full['accuracy']:6.1f} {full['within20']:5.0f} {full['near_failure']:5.0f}"
          + (f"   {full['life_used_accuracy']:14.1f} {full['life_used_within10']:4.0f}" if used else "") + "\n")

    print("Related work, retrained under the same protocol (better on: ropes where ours is more accurate)")
    for name, row in sorted(json.loads((RESULTS / "related_work.json").read_text()).items(), key=lambda kv: -kv[1]["accuracy"]):
        v = versus(acc, row["per_rope_accuracy"])
        res["related_work"][name] = {**row, **v}
        print(f"  {name:36s} {row['accuracy']:6.1f} {row['within20']:5.0f} {row['near_failure']:5.0f}  better on {v['better_on']:2d}/11  p={v['p']:.3f}")
    (RESULTS / "results.json").write_text(json.dumps(res, indent=1))

    plots.rul_curves(res)
    plots.per_rope_accuracy(res)
    if used:
        plots.life_used(res)
    plots.related_work(res)


if __name__ == "__main__":
    main()
