"""Scores the round-8 experiments (reviews of 2026-12-22). Runs on whatever has finished; missing parts are skipped.

  A  ablations (3-seed leave-one-rope-out): noloadcls, noweight, lamM1, nocycles, film   -> one Holm family of 5
  B  small image-free learned model (imagefree_mlp)
  C  nested leave-one-rope-out over 10 candidates (8 + the two rope-MAE and the rope-I-JEPA change variants with the causal reference): for outer rope o, each candidate's mean single-seed accuracy over the
     inner leave-one-rope-out of the other ten ropes picks the candidate; its 3-seed leave-one-rope-out prediction of
     rope o (trained on the ten other ropes, as in the main study) is scored.
  D  categorical-load baseline under the proposed model's protocol (10 ropes, final epoch, seeds averaged)
Metric code of Rope_RUL_v2/evaluate.py via ../round4/common.py; paired t-CI and exact two-sided Wilcoxon.
Writes evaluate8.json and figures/round8.(pdf|png).   MPLBACKEND=Agg python evaluate8.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "round4"
sys.path.insert(0, str(R4))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ACC, CURVES, LIVES, N, acc_from_pred, lookup_life, paired  # noqa: E402

CANDIDATES = ["proposed", "nocycles", "catload", "const", "maxpool", "dinov2", "tiles", "film", "sslc", "sslc_m50", "ijepac"]
ABLATIONS = ["noloadcls", "noweight", "lamM1", "nocycles", "film"]


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj.tolist()


def out_file(variant, fold):
    for base in (HERE / "out", R4 / "out", HERE.parent / "round5_ssl" / "out"):
        f = base / variant / f"{fold}.json"
        if f.exists():
            return f
    return None


def loro(variant):
    """3-seed leave-one-rope-out metrics per rope, or None if any fold is missing."""
    rows = []
    for j in range(N):
        f = out_file(variant, j)
        if f is None:
            return None
        o = json.loads(f.read_text())
        assert np.allclose(o["true_rem"], CURVES[j]["true"]), (variant, j)
        rows.append(acc_from_pred(j, np.mean(o["rem_per_seed"], 0)))
    return {k: np.array([r[k] for r in rows]) for k in ("accuracy", "within20", "near_failure")}


res = {}
lk = np.array([acc_from_pred(j, lookup_life(j) - np.array(CURVES[j]["x"]))["accuracy"] for j in range(N)])
res["proposed"] = {"accuracy": float(ACC.mean()), "per_rope": ACC.tolist()}
res["lookup"] = {"accuracy": float(lk.mean()), "per_rope": lk.tolist()}

# A: ablations
A = {}
for v in ABLATIONS:
    m = loro(v)
    if m is not None:
        A[v] = {"accuracy": float(m["accuracy"].mean()), "within20": float(m["within20"].mean()),
                "near_failure": float(m["near_failure"].mean()), "per_rope": m["accuracy"].tolist(),
                "model_minus_variant": paired(ACC, m["accuracy"])}
if A:
    adj = holm([A[v]["model_minus_variant"]["p"] for v in A])
    for v, p in zip(A, adj):
        A[v]["holm_p"] = p
res["A_ablations"] = A

# B: small image-free learned model
m = loro("imagefree_mlp")
if m is not None:
    res["B_imagefree_mlp"] = {"accuracy": float(m["accuracy"].mean()), "within20": float(m["within20"].mean()),
                              "near_failure": float(m["near_failure"].mean()), "per_rope": m["accuracy"].tolist(),
                              "model_minus_mlp": paired(ACC, m["accuracy"]), "mlp_minus_lookup": paired(m["accuracy"], lk)}

# C: nested leave-one-rope-out
full = {v: loro(v) for v in CANDIDATES}
inner_ok = all(out_file(v, f"n{o}_{i}") is not None for v in CANDIDATES for o in range(N) for i in range(N) if i != o)
if inner_ok and all(full[v] is not None for v in CANDIDATES):
    chosen, nested, inner_scores = [], [], []
    for o in range(N):
        scores = {}
        for v in CANDIDATES:
            accs = []
            for i in range(N):
                if i == o:
                    continue
                d = json.loads(out_file(v, f"n{o}_{i}").read_text())
                assert np.allclose(d["true_rem"], CURVES[i]["true"]), (v, o, i)
                accs.append(acc_from_pred(i, np.array(d["rem_per_seed"][0]))["accuracy"])
            scores[v] = float(np.mean(accs))
        best = max(scores, key=scores.get)
        chosen.append(best)
        inner_scores.append(scores)
        nested.append(float(full[best]["accuracy"][o]))
    nested = np.array(nested)
    best_full = max(CANDIDATES, key=lambda v: full[v]["accuracy"].mean())
    res["C_nested"] = {"accuracy": float(nested.mean()), "per_rope": nested.tolist(), "chosen": chosen,
                       "inner_scores": inner_scores,
                       "candidates_full_loro": {v: float(full[v]["accuracy"].mean()) for v in CANDIDATES},
                       "best_candidate_non_nested": best_full,
                       "proposed_minus_nested": paired(ACC, nested), "nested_minus_lookup": paired(nested, lk)}

# D: categorical-load baseline under the proposed model's protocol
D, n_seeds = [], []
for j in range(N):
    fs = sorted((HERE / "out" / "catbase10").glob(f"{j}_*.json"))
    if not fs:
        D = None
        break
    runs = [json.loads(f.read_text()) for f in fs]
    for r in runs:
        assert np.allclose(r["true_rem"], CURVES[j]["true"]), ("catbase10", j)
    D.append(acc_from_pred(j, np.mean([r["rem"] for r in runs], 0)))
    n_seeds.append(len(runs))
if D:
    d = {k: np.array([r[k] for r in D]) for k in ("accuracy", "within20", "near_failure")}
    res["D_catbase10"] = {"accuracy": float(d["accuracy"].mean()), "within20": float(d["within20"].mean()),
                          "near_failure": float(d["near_failure"].mean()), "per_rope": d["accuracy"].tolist(),
                          "seeds_per_rope": n_seeds, "model_minus_catbase10": paired(ACC, d["accuracy"])}

# E: rope-MAE change variants with the causal reference (corrected round-5 variants), and their images-only version
E = {}
for v in ("sslc", "sslc_m50", "ijepac"):
    m = loro(v)
    if m is not None:
        E[v] = {"accuracy": float(m["accuracy"].mean()), "within20": float(m["within20"].mean()),
                "near_failure": float(m["near_failure"].mean()), "per_rope": m["accuracy"].tolist(),
                "pair_200kN": float(m["accuracy"][[2, 5]].mean()), "model_minus_variant": paired(ACC, m["accuracy"])}
        r5 = loro({"sslc": "ssl_delta", "sslc_m50": "ssl_delta_m50"}[v]) if v != "ijepac" else None
        E[v]["round5_lookahead_accuracy"] = float(r5["accuracy"].mean()) if r5 is not None else None
if E:
    for v, p in zip(E, holm([E[v]["model_minus_variant"]["p"] for v in E])):
        E[v]["holm_p"] = p
true_rem = [np.array(CURVES[j]["true"], float) for j in range(N)]
true_used = [1 - true_rem[j] / LIVES[j] for j in range(N)]
if all(out_file("imgonly_sslc", j) is not None for j in range(N)):
    rul, used = [], []
    for j in range(N):
        o = json.loads(out_file("imgonly_sslc", j).read_text())
        rul.append(acc_from_pred(j, np.mean(o["rem_per_seed"], 0))["accuracy"])
        used.append(100 - 100 * np.mean(np.abs(np.clip(np.mean(o["used_per_seed"], 0), 0, 1) - true_used[j])))
    g_used = np.array([100 - 100 * np.mean(np.abs(np.mean(np.concatenate([true_used[q] for q in range(N) if q != j])) - true_used[j])) for j in range(N)])
    E["imgonly_sslc"] = {"rul_accuracy": float(np.mean(rul)), "life_used_accuracy": float(np.mean(used)),
                         "guess_life_used": float(g_used.mean()), "minus_guess": paired(np.array(used), g_used)}
res["E_sslc"] = E

(HERE / "evaluate8.json").write_text(json.dumps(res, indent=1, default=float))


def show(name, d):
    print(f"{name:34s} {d['accuracy']:6.2f}", end="")
    for key in ("model_minus_variant", "model_minus_mlp", "proposed_minus_nested", "model_minus_catbase10"):
        if key in d:
            q = d[key]
            print(f"   model-minus {q['diff']:+.2f} ({q['lo']:.2f}, {q['hi']:.2f}) better/worse {q['better_on']}/{q['worse_on']} p={q['p']:.3f}", end="")
    if "holm_p" in d:
        print(f" Holm {d['holm_p']:.3f}", end="")
    print()


print(f"{'proposed (stored)':34s} {ACC.mean():6.2f}\n{'lookup':34s} {lk.mean():6.2f}")
for v, d in A.items():
    show("A " + v, d)
if "B_imagefree_mlp" in res:
    show("B image-free MLP", res["B_imagefree_mlp"])
if "C_nested" in res:
    c = res["C_nested"]
    show("C nested", c)
    print("   chosen per outer rope:", c["chosen"])
    print("   non-nested full-LORO means:", {k: round(v, 2) for k, v in c["candidates_full_loro"].items()})
for v, d in res["E_sslc"].items():
    if "accuracy" in d:
        show("E " + v, d)
        print(f"   200 kN pair {d['pair_200kN']:.1f}   round-5 (look-ahead) accuracy {d['round5_lookahead_accuracy']}")
    else:
        q = d["minus_guess"]
        print(f"E imgonly_sslc: RUL {d['rul_accuracy']:.1f}  life used {d['life_used_accuracy']:.1f} vs guess {d['guess_life_used']:.1f}"
              f"  diff {q['diff']:+.2f} ({q['lo']:.2f}, {q['hi']:.2f}) better/worse {q['better_on']}/{q['worse_on']} p={q['p']:.3f}")
if "D_catbase10" in res:
    show("D categorical baseline (10 ropes)", res["D_catbase10"])
    print("   seeds per rope:", res["D_catbase10"]["seeds_per_rope"])

# figure: per-rope accuracy of the main comparisons
try:
    from fig14 import to14
except Exception:
    to14 = None
series = [("Proposed model", ACC), ("Image-free lookup", lk)]
for key, label in (("C_nested", "Nested selection"), ("B_imagefree_mlp", "Image-free MLP"), ("D_catbase10", "Categorical baseline (10 ropes)")):
    if key in res:
        series.append((label, np.array(res[key]["per_rope"])))
fig, ax = plt.subplots(figsize=(7.5, 2.6))
x, w = np.arange(N), 0.8 / len(series)
for k, (label, vals) in enumerate(series):
    ax.bar(x - 0.4 + w * (k + 0.5), vals, w, label=f"{label} ({vals.mean():.1f})")
ax.set_xticks(x)
ax.set_xticklabels([str(j + 1) for j in range(N)])
ax.set_xlabel("Rope")
ax.set_ylabel("RUL accuracy (%)")
ax.set_ylim(0, 105)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
if to14:
    to14(fig)
(HERE / "figures").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"round8.{ext}", dpi=300, bbox_inches="tight")
print("wrote", HERE / "evaluate8.json", HERE / "figures/round8.pdf")
