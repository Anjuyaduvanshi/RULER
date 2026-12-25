"""All plotting for training, evaluation and inference. Each function saves a PDF and a 300-dpi PNG.

Called by train.py (training curves), evaluate.py (results figures) and inference.py (inference figures).
Journal style: double-column width 7.2 in, single column 3.5 in.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import ROOT
from fig14 import to14

FIGURES = ROOT / "figures"
INK, BLUE, GREY, LIGHT = "#1a1a1a", "#2a63c4", "#9a9a9a", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def save(fig, path):
    to14(fig)  # Times New Roman, 14 pt (fig14.py)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("figure:", path.with_suffix(".png").relative_to(ROOT))


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def training(losses, x, true, pred, used_true, used_pred, title, path):
    """One fold: training loss per epoch for each seed; true and predicted RUL; true and predicted fraction of life used."""
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for s, l in enumerate(losses):
        a1.plot(range(1, len(l) + 1), l, lw=1.0, label=f"seed {s}")
    a1.set_xlabel("Epoch"); a1.set_ylabel("Training loss"); a1.legend(frameon=False)
    x = np.asarray(x) / 1000
    a2.plot(x, np.asarray(true) / 1000, color=INK, lw=1.0, label="True")
    a2.plot(x, np.asarray(pred) / 1000, color=BLUE, lw=1.0, label="Predicted")
    a2.set_xlabel("Cycles run (10³)"); a2.set_ylabel("RUL (10³ cycles)"); a2.set_ylim(bottom=0); a2.legend(frameon=False)
    a3.plot(x, 100 * np.asarray(used_true), color=INK, lw=1.0, label="True")
    a3.plot(x, 100 * np.asarray(used_pred), color=BLUE, lw=1.0, label="Predicted")
    a3.set_xlabel("Cycles run (10³)"); a3.set_ylabel("Life used (%)"); a3.set_ylim(0, 105); a3.legend(frameon=False)
    for ax in (a1, a2, a3):
        clean(ax)
    fig.suptitle(title, fontsize=7.5)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    save(fig, path)


def rul_curves(res, path=FIGURES / "fig_rul_curves"):
    """True and predicted RUL over each rope's life, one panel per rope, with the ±20%-of-life band."""
    m = res["model"]
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.0))
    for i, ax in enumerate(axes.flat):
        if i >= len(res["ropes"]):  # last cell holds the legend
            ax.axis("off")
            h = [plt.Line2D([], [], color=INK, lw=1.0), plt.Line2D([], [], color=BLUE, lw=1.0), plt.Rectangle((0, 0), 1, 1, fc=LIGHT, ec="none")]
            ax.legend(h, ["True RUL", "Predicted RUL", "±20% of life"], loc="center", frameon=False, fontsize=7.5)
            continue
        c, band = m["curves"][i], 0.2 * res["lives"][i] / 1000
        x, t, p = (np.array(c[k]) / 1000 for k in ("x", "true", "pred"))
        ax.fill_between(x, np.clip(t - band, 0, None), t + band, color=LIGHT, lw=0)
        ax.plot(x, t, color=INK, lw=1.0)
        ax.plot(x, p, color=BLUE, lw=1.0)
        ax.set_title(f"Rope {i + 1}, {res['loads'][i]} kN, acc. {m['per_rope_accuracy'][i]:.0f}%", fontsize=7, pad=3)
        ax.set_xlim(0, x.max()); ax.set_ylim(0, max(t.max() + band, p.max()) * 1.05)
        clean(ax)
        if i % 4 == 0:
            ax.set_ylabel("RUL (10³ cycles)")
        if i >= 7:
            ax.set_xlabel("Cycles run (10³)")
    fig.tight_layout(pad=0.4, h_pad=0.8, w_pad=0.6)
    save(fig, path)


def life_used(res, path=FIGURES / "fig_life_used"):
    """True and predicted fraction of life used over each rope's life, one panel per rope, with a ±10-point band."""
    m = res["model"]
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.0))
    for i, ax in enumerate(axes.flat):
        if i >= len(res["ropes"]):
            ax.axis("off")
            h = [plt.Line2D([], [], color=INK, lw=1.0), plt.Line2D([], [], color=BLUE, lw=1.0), plt.Rectangle((0, 0), 1, 1, fc=LIGHT, ec="none")]
            ax.legend(h, ["True life used", "Predicted life used", "±10 points"], loc="center", frameon=False, fontsize=7.5,
                      title="Shading: stages healthy, early wear,\nadvanced, critical (25/45/75%)", title_fontsize=6)
            continue
        c = m["curves"][i]
        x, t, p = np.array(c["x"]) / 1000, 100 * np.array(c["used_true"]), 100 * np.array(c["used_pred"])
        for k, (lo, hi) in enumerate(zip((0, 25, 45, 75), (25, 45, 75, 105))):  # stage bands: healthy ... critical
            ax.axhspan(lo, hi, color=["#c6dbef", "#6baed6", "#2a63c4", "#08306b"][k], alpha=0.10, lw=0)
        ax.fill_between(x, np.clip(t - 10, 0, None), np.clip(t + 10, None, 100), color=LIGHT, lw=0)
        ax.plot(x, t, color=INK, lw=1.0)
        ax.plot(x, p, color=BLUE, lw=1.0)
        ax.set_title(f"Rope {i + 1}, {res['loads'][i]} kN, acc. {m['per_rope_life_used_accuracy'][i]:.0f}%", fontsize=7, pad=3)
        ax.set_xlim(0, x.max()); ax.set_ylim(0, 105)
        clean(ax)
        if i % 4 == 0:
            ax.set_ylabel("Life used (%)")
        if i >= 7:
            ax.set_xlabel("Cycles run (10³)")
    fig.tight_layout(pad=0.4, h_pad=0.8, w_pad=0.6)
    save(fig, path)


def per_rope_accuracy(res, path=FIGURES / "fig_per_rope_accuracy"):
    """RUL accuracy on each rope, with the mean."""
    acc = res["model"]["per_rope_accuracy"]
    n, mean = len(acc), float(np.mean(acc))
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    x = np.arange(1, n + 1)
    ax.axhline(mean, color=INK, lw=0.7, ls="--", zorder=1)
    ax.bar(x, acc, width=0.6, color=BLUE, zorder=2)
    for i, v in zip(x, acc):  # value inside the top of each bar, clear of the mean line
        ax.text(i, v - 3, f"{v:.0f}", ha="center", va="top", fontsize=6, color="white", zorder=3)
    ax.text(n + 0.6, mean, f"mean\n{mean:.1f}%", va="center", ha="left", fontsize=6)
    ax.set_xticks(x, [f"{i}\n{l}" for i, l in zip(x, res["loads"])], fontsize=6)
    ax.set_xlabel("Rope and load (kN)"); ax.set_ylabel("RUL accuracy (%)")
    ax.set_ylim(0, 105); ax.set_xlim(0.4, n + 0.6)
    clean(ax)
    save(fig, path)


def related_work(res, path=FIGURES / "fig_related_work"):
    """Mean accuracy with the Wilcoxon p-value against the proposed model (left); accuracy per rope (right)."""
    rows = [("Our model", res["model"]["accuracy"], None, res["model"]["per_rope_accuracy"])]
    rows += [(k, v["accuracy"], v["p"], v["per_rope_accuracy"]) for k, v in res["related_work"].items()]
    rows.sort(key=lambda r: r[1])  # best at the top
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.08})
    y = np.arange(len(rows))
    colours = [BLUE if p is None else GREY for _, _, p, _ in rows]
    a1.barh(y, [r[1] for r in rows], height=0.6, color=colours)
    for i, (_, acc, p, _) in enumerate(rows):
        a1.text(acc + 1.5, i, f"{acc:.1f}%" + ("" if p is None else f"   p = {p:.3f}"), va="center", fontsize=6)
    a1.set_yticks(y, [r[0] for r in rows]); a1.set_xlim(0, 125); a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_xlabel("Mean RUL accuracy (%)")
    for i, (_, _, _, per) in enumerate(rows):
        a2.plot([min(per), max(per)], [i, i], color=LIGHT, lw=1.2, zorder=1)
        a2.scatter(per, [i] * len(per), s=9, color=colours[i], zorder=2, linewidths=0)
    a2.set_xlim(-3, 103); a2.set_xlabel("RUL accuracy per rope (%)")
    for ax in (a1, a2):
        clean(ax); ax.tick_params(axis="y", length=0)
    save(fig, path)


def inference(per, curves, lives, path=FIGURES / "fig_inference", path_life=FIGURES / "fig_life_estimates"):
    """Inference outputs of the final model.
    fig_inference: RUL accuracy per rope from the RUL head, the life-used head and their combination (left);
    degradation-stage accuracy per rope (right).
    fig_life_estimates: total life implied by each head over each rope's life, against the true life."""
    x = np.arange(len(per))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
    for key, lab, col, off in (("rul_accuracy_rul_head", "RUL head", BLUE, -0.22), ("rul_accuracy_used_head", "Life-used head", GREY, 0.0),
                               ("rul_accuracy_combined", "Combined", INK, 0.22)):
        v = [p[key] for p in per]
        a1.scatter(x + off, v, s=12, color=col, label=f"{lab} ({np.mean(v):.1f}%)", zorder=3, linewidths=0)
    a1.set_xticks(x, [str(i + 1) for i in x]); a1.set_xlabel("Rope"); a1.set_ylabel("RUL accuracy (%)")
    a1.set_ylim(min(70, min(min(p[k] for k in ("rul_accuracy_rul_head", "rul_accuracy_used_head", "rul_accuracy_combined")) for p in per) - 2), 101)
    a1.legend(frameon=False, loc="lower left", fontsize=6.5)
    s = [p["stage_accuracy"] for p in per]
    a2.bar(x, s, color=BLUE, width=0.7)
    for i, v in enumerate(s):
        a2.text(i, v - 3, f"{v:.0f}", ha="center", va="top", fontsize=5.5, color="white")
    a2.set_xticks(x, [str(i + 1) for i in x]); a2.set_xlabel("Rope"); a2.set_ylabel("Stage correct (% of inspections)")
    a2.set_ylim(0, 105); a2.set_title(f"Degradation stage, mean {np.mean(s):.0f}%", fontsize=7)
    for ax in (a1, a2):
        clean(ax)
    save(fig, path)

    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.0))
    for i, ax in enumerate(axes.flat):
        if i >= len(per):
            ax.axis("off")
            h = [plt.Line2D([], [], color=INK, lw=1.0), plt.Line2D([], [], color=BLUE, lw=1.0), plt.Line2D([], [], color=GREY, lw=1.0)]
            ax.legend(h, ["True life", "From RUL head (c + r)", "From life-used head (c / f)"], loc="center", frameon=False, fontsize=7)
            continue
        c = curves[i]
        cx = np.array(c["x"]) / 1000
        ok = np.array(c["ok"])
        ax.axhline(lives[i] / 1000, color=INK, lw=1.0)
        ax.plot(cx, np.array(c["life_rul"]) / 1000, color=BLUE, lw=1.0)
        ax.plot(cx[ok], np.array(c["life_used"])[ok] / 1000, color=GREY, lw=1.0)
        ax.set_title(f"Rope {i + 1}, {per[i]['load_kN']} kN", fontsize=7, pad=3)
        ax.set_xlim(0, cx.max()); ax.set_ylim(0, max(lives[i] * 1.6, np.percentile(c["life_rul"], 99) * 1.1) / 1000)
        clean(ax)
        if i % 4 == 0:
            ax.set_ylabel("Life (10³ cycles)")
        if i >= 7:
            ax.set_xlabel("Cycles run (10³)")
    fig.tight_layout(pad=0.4, h_pad=0.8, w_pad=0.6)
    save(fig, path_life)


STAGE_COLOURS = ["#c6dbef", "#6baed6", "#2a63c4", "#08306b"]  # healthy -> critical, light to dark (one hue)
STAGE_EDGES = (0, 25, 45, 75, 100)  # % of life used


def inspection_cards(cards, stages, path=FIGURES / "fig_inspection_cards"):
    """Example inspections: one photo (middle position) with the model's outputs and the true values, and a bar of
    life used with the stage bands, the prediction (blue) and the truth (black)."""
    fig = plt.figure(figsize=(7.2, 1.9 * len(cards)))
    for i, c in enumerate(cards):
        top = 1 - i / len(cards)
        h = 1 / len(cards)
        ax_im = fig.add_axes([0.01, top - h + 0.02 * h, 0.24, 0.94 * h])
        ax_im.imshow(c["image"]); ax_im.axis("off")
        ax_t = fig.add_axes([0.28, top - h + 0.38 * h, 0.70, 0.58 * h]); ax_t.axis("off")
        ax_t.text(0, 1, f"Rope {c['rope'] + 1}, {c['load']} kN, inspection at {c['c']:,.0f} cycles run",
                  fontsize=7.5, weight="bold", va="top")
        lines = [("", "Predicted", "True"),
                 ("Remaining cycles", f"{c['r_hat']:,.0f}", f"{c['rem']:,.0f}"),
                 ("Total life (cycles)", f"{c['life_hat']:,.0f}", f"{c['life']:,.0f}"),
                 ("Life used", f"{100 * c['f_hat']:.0f}%", f"{100 * c['f_true']:.0f}%"),
                 ("Stage", stages[c["stage_hat"]], stages[c["stage_true"]])]
        for j, (a, b, t) in enumerate(lines):
            y = 0.72 - j * 0.17
            w = "bold" if j == 0 else "normal"
            ax_t.text(0.00, y, a, fontsize=6.8, va="top", weight=w)
            ax_t.text(0.38, y, b, fontsize=6.8, va="top", weight=w, color=BLUE if j else INK)
            ax_t.text(0.62, y, t, fontsize=6.8, va="top", weight=w)
        ax_b = fig.add_axes([0.28, top - h + 0.12 * h, 0.66, 0.14 * h])
        for k in range(4):
            ax_b.axvspan(STAGE_EDGES[k], STAGE_EDGES[k + 1], color=STAGE_COLOURS[k], lw=0)
            ax_b.text((STAGE_EDGES[k] + STAGE_EDGES[k + 1]) / 2, 0.5, stages[k], ha="center", va="center", fontsize=5.5,
                      color="white" if k >= 2 else INK)
        ax_b.axvline(100 * c["f_true"], color=INK, lw=1.6, ymin=-0.3, ymax=1.3, clip_on=False)
        ax_b.axvline(100 * c["f_hat"], color=BLUE, lw=1.6, ls=(0, (2, 1)), ymin=-0.3, ymax=1.3, clip_on=False)
        ax_b.set_xlim(0, 100); ax_b.set_yticks([]); ax_b.set_xticks([0, 25, 45, 75, 100])
        ax_b.tick_params(labelsize=5.5, length=2)
        for sp in ("top", "right", "left"):
            ax_b.spines[sp].set_visible(False)
    fig.text(0.98, -0.015, "Bar: life used (%). Blue dashed: predicted. Black: true.", ha="right", fontsize=5.5, color=GREY)
    save(fig, path)


def fleet_snapshot(snap, stages, at, path=FIGURES / "fig_fleet_snapshot"):
    """Every rope at the inspection where it had used `at` of its life, ranked by predicted remaining cycles.
    Bar: predicted remaining cycles, coloured by predicted stage; black tick: true remaining cycles."""
    snap = sorted(snap, key=lambda s: s["r_hat"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.05})
    y = np.arange(len(snap))
    a1.barh(y, [s["r_hat"] for s in snap], height=0.62, color=[STAGE_COLOURS[s["stage_hat"]] for s in snap])
    for i, s in enumerate(snap):
        a1.plot([s["rem"]] * 2, [i - 0.38, i + 0.38], color=INK, lw=1.4)
        a1.text(max(s["r_hat"], s["rem"]) + 80, i, f"{s['r_hat']:,.0f}  (true {s['rem']:,.0f})", va="center", fontsize=6)
    a1.set_yticks(y, [f"Rope {s['rope'] + 1}, {s['load']} kN" for s in snap])
    a1.set_xlabel("Remaining cycles"); a1.set_xlim(0, max(max(s["r_hat"], s["rem"]) for s in snap) * 1.35)
    a1.set_title(f"All ropes at {100 * at:.0f}% of their life: predicted remaining cycles (bar) and true (black tick)", fontsize=7, loc="left")
    clean(a1); a1.tick_params(axis="y", length=0)
    a2.axis("off")
    a2.text(0.05, len(snap) - 0.5, "Predicted stage", fontsize=6.5, weight="bold", transform=a2.transData)
    a2.text(0.62, len(snap) - 0.5, "True stage", fontsize=6.5, weight="bold", transform=a2.transData)
    a2.set_ylim(a1.get_ylim()); a2.set_xlim(0, 1)
    for i, s in enumerate(snap):
        a2.text(0.05, i, stages[s["stage_hat"]], va="center", fontsize=6.3, color=INK if s["stage_hat"] == s["stage_true"] else BLUE,
                weight="normal" if s["stage_hat"] == s["stage_true"] else "bold")
        a2.text(0.62, i, stages[s["stage_true"]], va="center", fontsize=6.3)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=STAGE_COLOURS[k]) for k in range(4)]
    fig.legend(handles, stages, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.4, -0.02), title="Bar colour: predicted stage", title_fontsize=6)
    save(fig, path)


def retirement(retire, thresholds, path=FIGURES / "fig_retirement"):
    """Retirement rule: retire at the first inspection whose predicted life used reaches the threshold. Bar: true
    share of life used when retired; 100% means the rope failed before the rule retired it."""
    fig, axes = plt.subplots(1, len(thresholds), figsize=(7.2, 2.6), sharey=True)
    for ax, thr in zip(np.atleast_1d(axes), thresholds):
        rows = retire[f"{thr:.2f}"]
        x = np.arange(len(rows))
        v = [100 * r["retired_at_used"] for r in rows]
        cols = [INK if r["failed_first"] else BLUE for r in rows]
        ax.bar(x, v, color=cols, width=0.7)
        ax.axhline(100 * thr, color=GREY, lw=0.8, ls="--")
        for i, r in enumerate(rows):
            ax.text(i, v[i] + 1.5, "failed" if r["failed_first"] else f"{v[i]:.0f}", ha="center", fontsize=5.5, rotation=90 if r["failed_first"] else 0)
        ax.set_xticks(x, [str(r["rope"] + 1) for r in rows]); ax.set_xlabel("Rope")
        ax.set_ylim(0, 115)
        ok = [r for r in rows if not r["failed_first"]]
        ax.set_title(f"Retire when predicted life used ≥ {100 * thr:.0f}%", fontsize=6.8)
        clean(ax)
    np.atleast_1d(axes)[0].set_ylabel("True life used at retirement (%)")
    save(fig, path)


def test_images(tests, stages, photo_dir, path, crop=(0.22, 0.78)):
    """Original photos of each rope at several points of its life (rope unseen in training), each captioned with the
    model's outputs for that inspection (from all nine photos) and the truth. One row per rope. crop: the vertical
    part of each photo shown (the rope runs across the middle; above and below is background)."""
    import matplotlib.image as mpimg
    n = len(tests[0]["shots"])
    fig, axes = plt.subplots(len(tests), n, figsize=(7.2, 1.25 * len(tests)), squeeze=False)
    for i, t in enumerate(tests):
        for j, s in enumerate(t["shots"]):
            ax = axes[i, j]
            img = mpimg.imread(photo_dir / s["photo"])
            h = img.shape[0]
            ax.imshow(img[int(crop[0] * h):int(crop[1] * h)])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            wrong = s["stage_hat"] != s["stage_true"]
            ax.set_title(f"{100 * s['f_true']:.0f}% of life, {s['c']:,.0f} cycles", fontsize=5.8, pad=2)
            ax.annotate(f"Predicted  {s['r_hat']:,.0f} left\n{100 * s['f_hat']:.0f}% used, {stages[s['stage_hat']]}", xy=(0, 0),
                        xycoords="axes fraction", xytext=(0, -2), textcoords="offset points", va="top", fontsize=5.4, color=BLUE,
                        weight="bold" if wrong else "normal", linespacing=1.15)
            ax.annotate(f"True  {s['rem']:,.0f} left\n{100 * s['f_true']:.0f}% used, {stages[s['stage_true']]}", xy=(0, 0),
                        xycoords="axes fraction", xytext=(0, -18), textcoords="offset points", va="top", fontsize=5.4, color=INK,
                        linespacing=1.15)
            if j == 0:
                ax.set_ylabel(f"Rope {t['rope'] + 1}\n{t['load']} kN\nlife {t['life']:,.0f}", fontsize=6.3, rotation=0, ha="right", va="center", labelpad=6)
    fig.subplots_adjust(hspace=1.25, wspace=0.08)
    save(fig, path)
