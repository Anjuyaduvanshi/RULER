"""What the model gives at each inspection, beyond the remaining cycles. Uses the saved predictions only.

  python inference.py

From the two outputs of the model, remaining cycles r and fraction of life used f, at c cycles run:
  1. Degradation stage from f, with the earlier configuration's boundaries (25 / 45 / 75% of life used): healthy, early wear,
     advanced, critical. Scored against the stage from the true fraction of life used.
  2. Total life, two ways: from the RUL head, c + r; from the life-used head, c / f.
  3. Agreement check: |log(life from RUL head) - log(life from life-used head)|. Tested as a warning: is the error
     larger where the two disagree?
  4. Combined estimate: geometric mean of the two lives (equal weights, fixed before testing), minus c, as the
     remaining cycles. Kept only if its RUL accuracy beats the RUL head alone.
The life-used head is unreliable in the first inspections (c / f with f near 0), so lives from it use f >= 5%.

Then the reports an operator would see, all from the leave-one-out predictions (each rope unseen in training):
  5. Inspection cards: one photo of the inspection with the model's outputs next to the true values, for example
     inspections at 70% of life used (ropes at low, middle and high load, and rope 6, the worst rope).
  6. Fleet snapshot: every rope at the inspection where it had used half its life, ranked by predicted remaining
     cycles, with the predicted stage and the true remaining cycles.
  8. Test images: for every rope (unseen in training), the original photo (middle camera position) at the inspections
     nearest 10, 30, 50, 70 and 90% of life, captioned with the model's outputs for that inspection and the truth.
  7. Retirement schedule: a rope is retired at the first inspection whose predicted life used reaches 90% (rule
     fixed before testing; 75%, the start of the critical stage, shown for comparison). Reports the true share of
     life used at retirement, the cycles left unused, and any rope that would have failed first.

Prints the tables, writes results/inference.json and saves to figures/:
  fig_inference         RUL accuracy per rope of each estimate, and stage accuracy per rope
  fig_life_estimates    total life from each head over each rope's life
  fig_inspection_cards  example inspections (photo, outputs, truth)
  fig_fleet_snapshot    all ropes at half their life
  fig_retirement        retirement schedule against the true failure
  fig_test_images       original photos of four ropes along their life, with predictions and truth
  test_images/rope<k>   the same for every rope (one figure per rope); test_images/photos/ holds the photos used
"""
import json

import numpy as np
from scipy.stats import spearmanr, wilcoxon

import plots
from config import DATASET_ROOT, IMAGES, INDEX, LOAD_KN, PREDICTIONS, RESULTS, ROPES, STAGE_BOUNDARIES
from data import load_labels, truth
from evaluate import measures

STAGES = ["healthy", "early wear", "advanced", "critical"]
USED_EDGES = [1 - b for b in STAGE_BOUNDARIES]  # 0.25, 0.45, 0.75 of life used
MIN_USED = 0.05
RETIRE_AT = (0.90, 0.75)  # predicted life used that retires a rope: the rule, and the start of the critical stage
CARD_ROPES, CARD_AT = (1, 4, 9, 5), 0.70  # ropes 2 (60 kN), 5 (150 kN), 10 (280 kN), 6 (worst); at 70% of life
SNAPSHOT_AT = 0.50
TEST_AT = (0.10, 0.30, 0.50, 0.70, 0.90)  # inspections shown in the test images, as share of life


def stage(used):
    return np.sum([np.asarray(used) >= e for e in USED_EDGES], axis=0)


def main():
    labels = load_labels()
    per, curves = [], []
    confusion = np.zeros((4, 4), dtype=int)
    gaps, errs = [], []
    for r, name in enumerate(ROPES):
        saved = json.loads((PREDICTIONS / f"rope{r}.json").read_text())
        rem, c = truth(labels, r)
        life = float(labels["lives"][r])
        r_hat = np.clip(np.expm1(np.array(saved["pred"])), 0, None)
        f_hat = np.clip(np.array(saved["life_used"]), 0, 1)
        f_true = c / life

        # 1. stage
        s_true, s_hat = stage(f_true), stage(f_hat)
        np.add.at(confusion, (s_true, s_hat), 1)

        # 2. total life, two ways
        life_rul = c + r_hat
        ok = f_hat >= MIN_USED
        life_used = np.where(ok, c / np.maximum(f_hat, MIN_USED), life_rul)  # before 5%: fall back to the RUL head

        # 3. agreement
        gap = np.abs(np.log(life_rul) - np.log(life_used))
        gaps.append(gap[ok]); errs.append(np.abs(r_hat - rem)[ok] / life)

        # 4. combined
        life_comb = np.sqrt(life_rul * life_used)
        r_comb = np.clip(life_comb - c, 0, None)
        r_from_used = np.clip(life_used - c, 0, None)

        per.append({
            "rope": name, "load_kN": LOAD_KN[name], "life": life,
            "stage_accuracy": 100 * float((s_true == s_hat).mean()),
            "life_error_rul_head": 100 * float(np.mean(np.abs(life_rul - life)) / life),
            "life_error_used_head": 100 * float(np.mean(np.abs(life_used[ok] - life)) / life),
            "rul_accuracy_rul_head": measures(rem, r_hat, life)["accuracy"],
            "rul_accuracy_used_head": measures(rem, r_from_used, life)["accuracy"],
            "rul_accuracy_combined": measures(rem, r_comb, life)["accuracy"],
            "mean_gap": float(gap[ok].mean()),
        })
        curves.append({"x": c.tolist(), "life_rul": life_rul.tolist(), "life_used": life_used.tolist(), "ok": ok.tolist(),
                       "rem": rem.tolist(), "r_hat": r_hat.tolist(), "f_hat": f_hat.tolist(), "f_true": f_true.tolist()})

    mean = {k: float(np.mean([p[k] for p in per])) for k in per[0] if k not in ("rope", "load_kN", "life")}
    acc = {k: np.array([p[f"rul_accuracy_{k}"] for p in per]) for k in ("rul_head", "used_head", "combined")}
    tests = {}
    for k in ("used_head", "combined"):
        d = acc[k] - acc["rul_head"]
        tests[k] = {"better_on": int((d > 0.5).sum()), "worse_on": int((d < -0.5).sum()),
                    "p": float(wilcoxon(acc[k], acc["rul_head"]).pvalue)}
    rho, rho_p = spearmanr(np.concatenate(gaps), np.concatenate(errs))
    rope_rho, rope_p = spearmanr([p["mean_gap"] for p in per], 100 - acc["rul_head"])

    print(f"{'rope':10s} {'load':>5s} {'stage':>6s} {'life err %':>16s} {'RUL accuracy %':>24s} {'gap':>6s}")
    print(f"{'':10s} {'':5s} {'acc':>6s} {'RUL':>8s} {'used':>7s} {'RUL':>8s} {'used':>7s} {'comb':>7s}")
    for p in per:
        print(f"{p['rope']:10s} {p['load_kN']:5d} {p['stage_accuracy']:6.1f} {p['life_error_rul_head']:8.1f} {p['life_error_used_head']:7.1f}"
              f" {p['rul_accuracy_rul_head']:8.1f} {p['rul_accuracy_used_head']:7.1f} {p['rul_accuracy_combined']:7.1f} {p['mean_gap']:6.3f}")
    print(f"{'mean':16s} {mean['stage_accuracy']:6.1f} {mean['life_error_rul_head']:8.1f} {mean['life_error_used_head']:7.1f}"
          f" {mean['rul_accuracy_rul_head']:8.1f} {mean['rul_accuracy_used_head']:7.1f} {mean['rul_accuracy_combined']:7.1f}")
    print("\nStage confusion (rows true, columns predicted):", *STAGES, sep="\n  ")
    print(confusion)
    for k, v in tests.items():
        print(f"RUL from {k.replace('_', ' ')} vs RUL head: better on {v['better_on']}/11, worse on {v['worse_on']}/11, p={v['p']:.3f}")
    print(f"Agreement check: Spearman between gap and error over inspections {rho:.2f} (p={rho_p:.1e}); "
          f"over ropes (mean gap vs RUL error) {rope_rho:.2f} (p={rope_p:.3f})")

    out = {"per_rope": per, "mean": mean, "stage_confusion": confusion.tolist(), "stages": STAGES, "tests": tests,
           "agreement": {"spearman_inspections": float(rho), "p_inspections": float(rho_p),
                         "spearman_ropes": float(rope_rho), "p_ropes": float(rope_p)}}
    # 5. inspection cards
    images = np.load(IMAGES, mmap_mode="r")
    cards = []
    for r in CARD_ROPES:
        cv = curves[r]
        k = int(np.argmin(np.abs(np.array(cv["f_true"]) - CARD_AT)))
        stops = np.unique(labels["stop"][(labels["rope"] == r) & labels["keep"]])
        rows = np.flatnonzero((labels["rope"] == r) & (labels["stop"] == stops[k]) & labels["keep"])
        row = rows[np.argmin(np.abs(labels["slot"][rows] - 4))]  # middle position along the rope
        cards.append({"rope": r, "load": int(LOAD_KN[ROPES[r]]), "image": np.asarray(images[row]), "c": cv["x"][k],
                      "r_hat": cv["r_hat"][k], "rem": cv["rem"][k], "f_hat": cv["f_hat"][k], "f_true": cv["f_true"][k],
                      "stage_hat": int(stage(cv["f_hat"][k])), "stage_true": int(stage(cv["f_true"][k])),
                      "life_hat": cv["life_rul"][k], "life": float(labels["lives"][r])})

    # 6. fleet snapshot at half of each rope's life
    snap = []
    for r, cv in enumerate(curves):
        k = int(np.argmin(np.abs(np.array(cv["f_true"]) - SNAPSHOT_AT)))
        snap.append({"rope": r, "load": int(LOAD_KN[ROPES[r]]), "c": cv["x"][k], "r_hat": cv["r_hat"][k], "rem": cv["rem"][k],
                     "f_hat": cv["f_hat"][k], "stage_hat": int(stage(cv["f_hat"][k])), "stage_true": int(stage(cv["f_true"][k]))})

    # 7. retirement
    retire = {}
    for thr in RETIRE_AT:
        rows = []
        for r, cv in enumerate(curves):
            hit = np.flatnonzero(np.array(cv["f_hat"]) >= thr)
            life = float(labels["lives"][r])
            if len(hit):
                c_ret = cv["x"][hit[0]]
                rows.append({"rope": r, "retired_at_used": c_ret / life, "unused_cycles": life - c_ret, "failed_first": False})
            else:
                rows.append({"rope": r, "retired_at_used": 1.0, "unused_cycles": 0.0, "failed_first": True})
        retire[f"{thr:.2f}"] = rows
        used = [x["retired_at_used"] for x in rows if not x["failed_first"]]
        failed = [ROPES[x["rope"]] for x in rows if x["failed_first"]]
        print(f"Retire at predicted life used >= {100 * thr:.0f}%: mean true life used at retirement "
              f"{100 * np.mean(used):.0f}% (range {100 * min(used):.0f}-{100 * max(used):.0f}%), failed before retirement: {failed or 'none'}")

    # 8. test images: original photos along each rope's life
    from PIL import Image
    paths = [DATASET_ROOT / p for p in np.load(INDEX, allow_pickle=True)["path"]]
    photo_dir = plots.FIGURES / "test_images" / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)
    tests = []
    for r, cv in enumerate(curves):
        stops = np.unique(labels["stop"][(labels["rope"] == r) & labels["keep"]])
        shots = []
        for at in TEST_AT:
            k = int(np.argmin(np.abs(np.array(cv["f_true"]) - at)))
            rows = np.flatnonzero((labels["rope"] == r) & (labels["stop"] == stops[k]) & labels["keep"])
            row = rows[np.argmin(np.abs(labels["slot"][rows] - 4))]
            name = f"rope{r + 1}_{round(100 * at)}.jpg"
            img = Image.open(str(paths[row])).convert("RGB")
            img.thumbnail((960, 960))
            img.save(photo_dir / name, quality=90)
            shots.append({"at": at, "photo": name, "c": cv["x"][k], "r_hat": cv["r_hat"][k], "rem": cv["rem"][k],
                          "f_hat": cv["f_hat"][k], "f_true": cv["f_true"][k], "life_hat": cv["life_rul"][k],
                          "stage_hat": int(stage(cv["f_hat"][k])), "stage_true": int(stage(cv["f_true"][k]))})
        tests.append({"rope": r, "load": int(LOAD_KN[ROPES[r]]), "life": float(labels["lives"][r]), "shots": shots})

    out.update(snapshot=snap, retirement=retire, test_images=tests,
               cards=[{k: v for k, v in c.items() if k != "image"} for c in cards])
    (RESULTS / "inference.json").write_text(json.dumps(out, indent=1))
    plots.inference(per, curves, labels["lives"].tolist())
    plots.inspection_cards(cards, STAGES)
    photos = plots.FIGURES / "inspection_photos"  # the photos on the cards, for reuse
    photos.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    for c in cards:
        Image.fromarray(c["image"]).save(photos / f"rope{c['rope'] + 1}.png")
    plots.fleet_snapshot(snap, STAGES, SNAPSHOT_AT)
    plots.retirement(retire, RETIRE_AT)
    for t in tests:
        plots.test_images([t], STAGES, photo_dir, plots.FIGURES / "test_images" / f"rope{t['rope'] + 1}")
    plots.test_images([tests[r] for r in CARD_ROPES], STAGES, photo_dir, plots.FIGURES / "fig_test_images")


if __name__ == "__main__":
    main()
