"""How accurate each model's RUL prediction is on unseen ropes, from its saved per-stop predictions.

Every number is computed per rope, then averaged, so each rope counts equally.
- RUL accuracy: 100 - mean error as a % of the rope's life, floored at 0 for each rope.
- Within 10% / 20%: share of stops where predicted RUL is within 10% / 20% of the rope's life of the truth.
- Near failure: the same within 10% test on the last 25% of life.
- MAE and RMSE: error in cycles; RMSE % life: RMSE as a % of the rope's life.
- Score: the C-MAPSS (PHM08) score per prediction, mean of exp(d/10) - 1 when the prediction is too high (late) and
  exp(-d/13) - 1 when too low, with d the error in % of the rope's life instead of cycles (rope lives differ 12-fold).
  Lower is better; overestimates cost more.
- R2: predicted against true RUL, both as a fraction of the rope's life, over all stops with ropes weighted
  equally. 1 is perfect, and 0 is no better than always predicting the mean.
"""

import json

import numpy as np

from model_tests import OUT as TESTS, load_data
from rul_cycles import fit_with_range, rolling_mean
from stops import LOAD_KN, load_stops

BEFORE_FAILURE = (0.25, 0.5, 0.75, 0.9)


def measures(rem, pred, life):
    error = np.abs(pred - rem)
    late = rem <= np.quantile(rem, 0.25)
    return {
        "accuracy": max(0.0, 100 - 100 * error.mean() / life),
        "within10": 100 * (error <= 0.1 * life).mean(),
        "within20": 100 * (error <= 0.2 * life).mean(),
        "near_failure": 100 * (error[late] <= 0.1 * life).mean(),
        "mae": error.mean(),
        "rmse": np.sqrt((error**2).mean()),
        "rmse_pct": 100 * np.sqrt((error**2).mean()) / life,
        "score": float(np.mean(np.where(pred >= rem, np.expm1(100 * (pred - rem) / life / 10), np.expm1(100 * (rem - pred) / life / 13)))),
    }


SMOOTH_BASES = ("EarlierConfig_frozen_change_8a_6b_+_epoch_chosen_on_several_ropes", "EarlierConfig_frozen_change_10b_8a_without_mean_and_max_over_photos_(4b)")


def causal_life(log_pred, elapsed, k=None):
    """Improvement 3 (no retraining): each prediction implies a total life = predicted RUL + cycles run. Average that over
    this stop and the earlier ones (all, or the last k), then subtract the cycles run. Uses no later stop."""
    life = np.clip(np.expm1(log_pred), 0, None) + elapsed
    c = np.cumsum(life)
    i = np.arange(len(life))
    mean = c / (i + 1) if k is None else (c - np.concatenate([np.zeros(k), c[:-k]])) / np.minimum(i + 1, k)
    return np.log1p(np.clip(mean - elapsed, 0, None))


def r_squared(truth, predicted):
    truth_all = np.concatenate(truth)
    pred_all = np.concatenate(predicted)
    weights = np.concatenate([np.full(len(t), 1.0 / len(t)) for t in truth])
    mean = np.average(truth_all, weights=weights)
    return 1 - np.sum(weights * (truth_all - pred_all) ** 2) / np.sum(weights * (truth_all - mean) ** 2)


def baseline(d):
    """Ridge on one stop's frozen ViT features plus load, the first baseline on this project."""
    path = TESTS / "ridge_baseline_images_load_pred.npy"
    if path.exists():
        return np.load(path)
    data = load_stops("tiles")
    rope = data["rope"]
    assert np.array_equal(rope, d["rope"]) and np.array_equal(data["elapsed"], d["elapsed"])
    x = np.hstack([rolling_mean(data["x"], rope, 1), np.log(d["loads"][rope]).astype(np.float32)[:, None]])
    out = np.empty(len(rope))
    for r in range(len(d["names"])):
        test = rope == r
        model, _, _ = fit_with_range(x[~test], d["y"][~test], rope[~test], 1)
        out[test] = model.predict(x[test])
    np.save(path, out)
    return out


def collect(d):
    """Name to one array of log1p(predicted RUL) per rope."""
    rope = d["rope"]
    n = len(d["names"])
    by_rope = lambda flat: [flat[rope == t] for t in range(n)]
    models = {"Ridge baseline: photos + load": by_rope(baseline(d))}
    for path in sorted(TESTS.glob("*_pred.npy")):
        name = path.name[: -len("_pred.npy")]
        if not name.startswith(("control", "ridge_baseline")):
            models[name] = by_rope(np.load(path))
    for name in ("m1_gaussian_measurements", "m4_lightgbm_measurements", "m4_tabicl_measurements",
                 "m5_frozen_ViT_and_measurements_gaussian", "m5_frozen_ViT_gaussian"):
        models[name] = [np.load(TESTS / f"{name}__rope{t}.npy")[0] for t in range(n)]

    def from_json(folder, pattern, key=None):
        rows = []
        for t in range(n):
            path = TESTS / folder / pattern.format(t=t)
            if not path.exists():
                return None
            row = json.loads(path.read_text())
            rows.append(np.array((row[key] if key else row)["pred"]))
        return rows

    for arch in ("SE-CNN", "ResNet-50", "VGG-16"):
        models[f"FatigueCV {arch}"] = from_json("fatiguecv", arch + "_rope{t}.json")
    for name in ("PSR_AER_linear", "PSR_AER_Weibull", "PSR_MLP_linear", "PSR_ResGUR_linear", "PSR_AER_linear_no_rectification"):
        models[name] = from_json("scarce", name + "__rope{t}.json")
    first = TESTS / "paper_sequence" / "stage_rope0.json"
    if first.exists():
        for name in json.loads(first.read_text()):
            models[name] = from_json("paper_sequence", "stage_rope{t}.json", name)
    first = TESTS / "paper_sequence" / "fusion_rope0.json"
    if first.exists():
        for name in json.loads(first.read_text()):
            models[name] = from_json("paper_sequence", "fusion_rope{t}.json", name)

    lives, loads = d["lives"], d["loads"]
    curve = []
    for t in range(n):
        others = np.arange(n) != t
        line = np.polyfit(np.log(loads[others]), np.log(lives[others]), 1)
        curve.append(np.log1p(np.clip(np.exp(np.polyval(line, np.log(loads[t]))) - d["elapsed"][rope == t], 0, None)))
    models["Load-life curve minus age"] = curve

    for base in list(SMOOTH_BASES) + [k for k in models if "change_11b" in k or k.startswith("Physics_RUL") or k.startswith("Wear_RUL") or (k.startswith("Improve_I") and "I1" not in k)]:
        if base in models and "life_averaged" not in base:
            models[base + "_+_life_averaged_over_all_past_stops"] = [causal_life(p, d["elapsed"][rope == t]) for t, p in enumerate(models[base])]
            models[base + "_+_life_averaged_over_last_8_stops"] = [causal_life(p, d["elapsed"][rope == t], 8) for t, p in enumerate(models[base])]
    return {k: v for k, v in models.items() if v is not None}


def main() -> None:
    d = load_data()
    rope, rem, lives = d["rope"], d["rem"], d["lives"]
    n = len(d["names"])
    models = collect(d)
    table = {}
    for name, preds in models.items():
        rows, truth, predicted = [], [], []
        for t in range(n):
            true_rem = rem[rope == t]
            remaining = np.clip(np.expm1(preds[t]), 0, None)
            assert len(remaining) == len(true_rem), (name, t)
            rows.append(measures(true_rem, remaining, lives[t]))
            truth.append(true_rem / lives[t])
            predicted.append(remaining / lives[t])
        table[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        table[name]["r2"] = float(r_squared(truth, predicted))
        table[name]["per_rope"] = [float(r["accuracy"]) for r in rows]
        table[name]["score_median"] = float(np.median([r["score"] for r in rows]))  # the mean is dominated by any rope predicted far too long
    examples = {}
    for name in models:
        examples[name] = []
        for t in range(n):
            true_rem = rem[rope == t]
            remaining = np.clip(np.expm1(models[name][t]), 0, None)
            used = 1 - true_rem / lives[t]
            examples[name].append([[float(true_rem[i]), float(remaining[i])] for i in (np.argmin(np.abs(used - f)) for f in BEFORE_FAILURE)])
    (TESTS / "rul_accuracy.json").write_text(json.dumps({"table": table, "examples": examples, "names": list(d["names"]), "lives": lives.tolist(), "loads": [LOAD_KN[x] for x in d["names"]]}))
    print(f"{'model':62s} {'acc%':>5s} {'w10%':>5s} {'w20%':>5s} {'near%':>5s} {'MAE':>6s} {'RMSE':>6s} {'R2':>6s} {'RMSE%':>6s} {'score~':>7s}")
    for name, row in sorted(table.items(), key=lambda kv: -kv[1]["accuracy"]):
        print(f"{name[:62]:62s} {row['accuracy']:5.1f} {row['within10']:5.1f} {row['within20']:5.1f} {row['near_failure']:5.1f} {row['mae']:6.0f} {row['rmse']:6.0f} {row['r2']:6.2f} {row['rmse_pct']:6.1f} {row['score_median']:7.2f}")


if __name__ == "__main__":
    main()
