"""Models from MODELS_TO_TEST.md that run on CPU, tested on unseen ropes.

Every variant here was fixed before seeing results. Models other than model 1 use the feature
set "all", chosen in advance so that no choice depends on the test ropes. Settings and 80%
ranges come from inner leave-one-rope-out on the training ropes.

Usage: python model_tests.py [family ...]
Families: measures, stage, fusion, static, bayes, similarity
"""

import argparse
import json
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from rope_features import build
from rul_cycles import fit_with_range, rope_weights, rolling_mean, score, summarize
from stops import load_stops
from wear_models import life_prior

import os as _os
# New loads (2026-12-08, dataset owner's decision): ROPE_LOADS=whatif -> NewRope1 60 kN, NewRope6 200 kN; results go to a
# separate folder so the recorded-load results stay as they are.
OUT = __import__("stops").FEATURES.parent / ("model_tests_newloads" if _os.environ.get("ROPE_LOADS") == "whatif" else "model_tests")
ALPHAS = (1e0, 1e1, 1e2, 1e3, 1e4)
WITHIN = 200  # cycles, for the "fails within N cycles" test
JOBS = 11


def load_data() -> dict:
    d = build()
    rope, elapsed = d["rope"], d["elapsed"]
    d["lives"] = np.array([elapsed[rope == r].max() for r in range(len(d["names"]))], dtype=np.float64)
    d["rem"] = d["lives"][rope] - elapsed
    d["y"] = np.log1p(d["rem"])
    d["log_load"] = np.log(d["loads"][rope]).astype(np.float32)[:, None]
    d["log_age"] = np.log1p(elapsed).astype(np.float32)[:, None]
    d["all"] = np.hstack([d[k] for k in ("measures", "change", "rate", "novelty", "drift")] + [d["log_load"], d["log_age"]])
    return d


def fit_ridge(x, y, rope, alpha):
    scaler = StandardScaler().fit(x)
    return scaler, Ridge(alpha=alpha).fit(scaler.transform(x), y, sample_weight=rope_weights(rope))


def predict(model, x):
    return model[1].predict(model[0].transform(x))


def inner_oof(x, y, rope, alphas=ALPHAS):
    """Best alpha by inner leave-one-rope-out, with its held-out predictions."""
    best = None
    for alpha in alphas:
        oof = np.empty(len(y), dtype=np.float64)
        for r in np.unique(rope):
            held = rope == r
            oof[held] = predict(fit_ridge(x[~held], y[~held], rope[~held], alpha), x[held])
        loss = np.mean([np.abs(oof[rope == r] - y[rope == r]).mean() for r in np.unique(rope)])
        if best is None or loss < best[0]:
            best = (loss, alpha, oof)
    return best[1], best[2]


def quantiles(errors, rope):
    return np.quantile(errors, [0.1, 0.9], weights=rope_weights(rope), method="inverted_cdf")


def report(name, rows, d, preds=None):
    summarize(name, rows)
    OUT.mkdir(parents=True, exist_ok=True)
    slug = name.replace(" ", "_").replace("/", "_").replace(",", "")
    (OUT / f"{slug}.json").write_text(json.dumps({"name": name, "rows": rows, "names": list(d["names"])}, default=float))
    if preds is not None:
        np.save(OUT / f"{slug}_pred.npy", preds)
    print(f"  per rope % life: " + " ".join(f"{r['pct_life']:.0f}" for r in rows), flush=True)


def run_folds(d, fold, name, jobs=JOBS):
    results = Parallel(n_jobs=jobs)(delayed(fold)(t) for t in range(len(d["names"])))
    rows = [r[0] for r in results]
    preds = np.empty(len(d["rem"]))
    for t, r in enumerate(results):
        preds[d["rope"] == t] = r[1]
    report(name, rows, d, preds)
    return rows


# Model 1: photo measurements and section tracking, with ridge.
def family_measures(d):
    L, A = d["log_load"], d["log_age"]
    variants = {
        "m1 measures + load": np.hstack([d["measures"], L]),
        "m1 measures + change + load + age": np.hstack([d["measures"], d["change"], L, A]),
        "m1 measures + change + rate + load + age": np.hstack([d["measures"], d["change"], d["rate"], L, A]),
        "m1 section tracking + load + age": np.hstack([d["novelty"], L, A]),
        "m1 drift + load + age": np.hstack([d["drift"], L, A]),
        "m1 all": d["all"],
    }
    rope, y, rem, lives = d["rope"], d["y"], d["rem"], d["lives"]

    def make_fold(x):
        def fold(t):
            test = rope == t
            alpha, oof = inner_oof(x[~test], y[~test], rope[~test])
            low, high = quantiles(y[~test] - oof, rope[~test])
            pred = predict(fit_ridge(x[~test], y[~test], rope[~test], alpha), x[test])
            return score(rem[test], lives[t], pred, pred + low, pred + high), pred
        return fold

    for name, x in variants.items():
        run_folds(d, make_fold(x), name)

    # The baseline's image features, with and without everything above.
    images = load_stops("tiles")
    if not np.array_equal(images["rope"], rope):
        raise ValueError("Stop order differs")
    x_images = images["x"]
    sets = {
        "m1 images + all": (np.hstack([x_images, d["all"]]), d["all"].shape[1]),
        "m1 own-baseline images + load + age": (
            np.hstack([x_images - np.vstack([_running_first(x_images[rope == r]) for r in range(len(d["names"]))]), L, A]),
            2,
        ),
    }

    def make_pca_fold(x, n_meta):
        def fold(t):
            test = rope == t
            model, low, high = fit_with_range(x[~test], y[~test], rope[~test], n_meta)
            pred = model.predict(x[test])
            return score(rem[test], lives[t], pred, pred + low, pred + high), pred
        return fold

    for name, (x, n_meta) in sets.items():
        run_folds(d, make_pca_fold(x, n_meta), name, jobs=6)


def _running_first(x: np.ndarray) -> np.ndarray:
    """Mean of stops 1 to 5 as known at each stop. Stop 0 has no baseline, so it is itself."""
    out = np.empty_like(x)
    out[0] = x[0]
    for s in range(1, len(x)):
        out[s] = x[1 : min(s, 5) + 1].mean(axis=0)
    return out


# Model 2: stage-aware targets. Predict wear state, then convert to remaining cycles.
def to_remaining(fraction, age, prior_life, weight=0.05):
    """Life from wear so far. The prior dominates early, when age / fraction is unstable."""
    fraction = np.clip(fraction, 0, 1)
    life = (age + weight * prior_life) / (fraction + weight)
    return np.clip(life - age, 0, None)


def family_stage(d, x=None, kinds=("straight", "stage-aware", "3 stages"), label="m2 {} wear target"):
    x = d["all"] if x is None else x
    rope, elapsed, rem, lives, loads = d["rope"], d["elapsed"], d["rem"], d["lives"], d["loads"]
    fraction = elapsed / lives[rope]
    grid = np.linspace(0, 1, 101)

    def build_curve(kind, f, oof):
        if kind == "straight":
            return grid.copy()
        curve = IsotonicRegression(out_of_bounds="clip").fit(f, oof).predict(grid)
        if kind == "3 stages":
            curve = np.interp(grid, [0, 1 / 3, 2 / 3, 1], np.interp([0, 1 / 3, 2 / 3, 1], grid, curve))
        return np.maximum.accumulate(curve) + grid * 1e-6

    def make_fold(kind):
        def fold(t):
            test = rope == t
            r_train, x_train, f_train, age_train = rope[~test], x[~test], fraction[~test], elapsed[~test]
            alpha, oof = inner_oof(x_train, f_train, r_train)
            curve = build_curve(kind, f_train, oof)
            target = np.interp(f_train, grid, curve)
            alpha, oof_t = inner_oof(x_train, target, r_train, (alpha,))
            oof_f = np.interp(oof_t, curve, grid)
            rem_oof = np.empty(len(f_train))
            for r in np.unique(r_train):
                members = r_train == r
                others = np.unique(r_train[r_train != r])
                mean, _ = life_prior(loads[others], lives[others], loads[r])
                rem_oof[members] = to_remaining(oof_f[members], age_train[members], np.exp(mean))
            low, high = quantiles(np.log1p(lives[r_train] - age_train) - np.log1p(rem_oof), r_train)
            others = np.unique(r_train)
            mean, _ = life_prior(loads[others], lives[others], loads[t])
            model = fit_ridge(x_train, target, r_train, alpha)
            f_pred = np.interp(predict(model, x[test]), curve, grid)
            pred = np.log1p(to_remaining(f_pred, elapsed[test], np.exp(mean)))
            return score(rem[test], lives[t], pred, pred + low, pred + high), pred
        return fold

    for kind in kinds:
        run_folds(d, make_fold(kind), label.format(kind))


# Model 3: fuse a load-based survival model with the image model through failure distributions.
def fuse(pred, age, sigma_img, prior_mean, prior_sigma, w, ceiling):
    grid = np.exp(np.linspace(np.log(50), np.log(ceiling), 800))
    median, low, high, fail = [], [], [], []
    for p, a in zip(pred, age):
        alive = grid > a
        rem = np.where(alive, grid - a, 1.0)
        log_img = -0.5 * ((np.log1p(rem) - p) / sigma_img) ** 2
        log_wear = -0.5 * ((np.log(grid) - prior_mean) / prior_sigma) ** 2
        post = np.where(alive, np.exp(np.clip(w * log_wear + (1 - w) * log_img, -200, 0)), 0.0) * np.gradient(np.log(grid))
        if post.sum() <= 0:
            post = alive.astype(float)
        cdf = np.cumsum(post) / post.sum()
        q10, q50, q90 = np.interp([0.1, 0.5, 0.9], cdf, grid)
        median.append(max(q50 - a, 0))
        low.append(max(q10 - a, 0))
        high.append(max(q90 - a, 0))
        fail.append(float(np.interp(a + WITHIN, grid, cdf)))
    return tuple(np.log1p(np.array(v)) for v in (median, low, high)) + (np.array(fail),)


def family_fusion(d):
    rope, x, y, elapsed, rem, lives, loads = d["rope"], d["all"], d["y"], d["elapsed"], d["rem"], d["lives"], d["loads"]
    ceiling = 3 * lives.max()

    def fold(t):
        test = rope == t
        r_train, age_train = rope[~test], elapsed[~test]
        alpha, oof = inner_oof(x[~test], y[~test], r_train)
        errors = y[~test] - oof
        sigma = float(np.sqrt(np.average(errors**2, weights=rope_weights(r_train))))
        others = np.unique(r_train)
        best_w, best = None, np.inf
        for w in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
            losses = []
            for r in others:
                members = r_train == r
                keep = others[others != r]
                mean, sd = life_prior(loads[keep], lives[keep], loads[r])
                med, _, _, _ = fuse(oof[members][::5], age_train[members][::5], sigma, mean, sd, w, ceiling)
                losses.append(np.abs(np.expm1(med) - (lives[r] - age_train[members][::5])).mean() / lives[r])
            if np.mean(losses) < best:
                best_w, best = w, np.mean(losses)
        mean, sd = life_prior(loads[others], lives[others], loads[t])
        pred_image = predict(fit_ridge(x[~test], y[~test], r_train, alpha), x[test])
        med, low, high, fail = fuse(pred_image, elapsed[test], sigma, mean, sd, best_w, ceiling)
        row = score(rem[test], lives[t], med, low, high)
        row["w"] = best_w
        soon = rem[test] <= WITHIN
        row["auc_within"] = roc_auc_score(soon, fail) if 0 < soon.sum() < len(soon) else np.nan
        return row, med

    rows = run_folds(d, fold, "m3 survival + image fusion")
    print("  chosen weights on load model:", [r["w"] for r in rows])
    print(f"  fails within {WITHIN} cycles, AUC per rope:", [round(r["auc_within"], 2) for r in rows], "mean", round(float(np.nanmean([r["auc_within"] for r in rows])), 3), flush=True)


# Model 7: predict total life from a single stop, with an optional running correction.
def family_static(d):
    rope, x, elapsed, rem, lives = d["rope"], d["all"], d["elapsed"], d["rem"], d["lives"]
    log_life = np.log(lives[rope])

    def history(values, r):
        out = values.copy()
        for k in np.unique(r):
            members = np.flatnonzero(r == k)
            out[members] = np.cumsum(values[members]) / np.arange(1, len(members) + 1)
        return out

    def make_fold(rectify):
        def fold(t):
            test = rope == t
            r_train, age_train = rope[~test], elapsed[~test]
            alpha, oof = inner_oof(x[~test], log_life[~test], r_train)
            oof_life = history(oof, r_train) if rectify else oof
            rem_oof = np.clip(np.exp(oof_life) - age_train, 0, None)
            low, high = quantiles(np.log1p(lives[r_train] - age_train) - np.log1p(rem_oof), r_train)
            life = predict(fit_ridge(x[~test], log_life[~test], r_train, alpha), x[test])
            life = history(life, np.full(len(life), t)) if rectify else life
            pred = np.log1p(np.clip(np.exp(life) - elapsed[test], 0, None))
            return score(rem[test], lives[t], pred, pred + low, pred + high), pred
        return fold

    run_folds(d, make_fold(False), "m7 single stop total life")
    run_folds(d, make_fold(True), "m7 single stop + running correction")


# Model 6: hierarchical Bayes on a wear indicator.
def indicators(d, kind):
    novelty, rope = d["novelty"], d["rope"]
    raw = novelty[:, 9] if kind == "mean section change" else novelty[:, 8]
    return rolling_mean(raw[:, None], rope, 10)[:, 0]


def rope_lines(indicator, elapsed, rope, ropes):
    lines = {}
    for r in ropes:
        m = (rope == r) & (elapsed > 0)
        design = np.column_stack([np.ones(m.sum()), indicator[m]])
        coef, *_ = np.linalg.lstsq(design, np.log(elapsed[m]), rcond=None)
        lines[r] = (coef, float(np.std(np.log(elapsed[m]) - design @ coef)))
    return lines


def bayes_predict(indicator, age, prior_mean, prior_cov, noise, tempering, level):
    """Conjugate update of log(cycles) = a + b * indicator. Life is where it hits the failure level."""
    precision = np.linalg.inv(prior_cov)
    weighted = precision @ prior_mean
    out = np.empty(len(age))
    for s, (i, a) in enumerate(zip(indicator, age)):
        if a > 0:
            h = np.array([1.0, i])
            precision = precision + np.outer(h, h) / (noise**2 * tempering)
            weighted = weighted + h * np.log(a) / (noise**2 * tempering)
        coef = np.linalg.solve(precision, weighted)
        out[s] = max(np.exp(coef[0] + coef[1] * level) - a, 0)
    return np.log1p(out)


def family_bayes(d):
    rope, elapsed, rem, lives, loads = d["rope"], d["elapsed"], d["rem"], d["lives"], d["loads"]

    def make_fold(kind):
        indicator = indicators(d, kind)
        spread = np.std(indicator) + 1e-9
        scaled = indicator / spread

        def hyper(ropes):
            lines = rope_lines(scaled, elapsed, rope, ropes)
            coefs = np.array([lines[r][0] for r in ropes])
            level = float(np.median([scaled[(rope == r)][-1] for r in ropes]))
            noise = float(np.median([lines[r][1] for r in ropes]))
            design = np.column_stack([np.ones(len(ropes)), np.log(loads[ropes])])
            gamma, *_ = np.linalg.lstsq(design, coefs, rcond=None)
            residual = coefs - design @ gamma
            cov = np.cov(residual.T) + np.eye(2) * 1e-3
            return gamma, cov, level, noise

        def fold(t):
            test = rope == t
            ropes = np.array([r for r in range(len(d["names"])) if r != t])
            best, chosen, errors_best = np.inf, None, None
            for tempering in (10, 50, 200):
                losses, errors, weights = [], [], []
                for r in ropes:
                    gamma, cov, level, noise = hyper(ropes[ropes != r])
                    m = rope == r
                    pred = bayes_predict(scaled[m], elapsed[m], np.array([1.0, np.log(loads[r])]) @ gamma, cov, noise, tempering, level)
                    losses.append(np.abs(np.expm1(pred) - rem[m]).mean() / lives[r])
                    errors.append(np.log1p(rem[m]) - pred)
                    weights.append(np.full(m.sum(), 1.0 / m.sum()))
                if np.mean(losses) < best:
                    best, chosen, errors_best = np.mean(losses), tempering, (np.concatenate(errors), np.concatenate(weights))
            low, high = np.quantile(errors_best[0], [0.1, 0.9], weights=errors_best[1], method="inverted_cdf")
            gamma, cov, level, noise = hyper(ropes)
            pred = bayes_predict(scaled[test], elapsed[test], np.array([1.0, np.log(loads[t])]) @ gamma, cov, noise, chosen, level)
            return score(rem[test], lives[t], pred, pred + low, pred + high), pred
        return fold

    for kind in ("mean section change", "worst section change"):
        run_folds(d, make_fold(kind), f"m6 hierarchical Bayes, {kind}")


# Model 8: compare the rope's wear history with past ropes, stretched in time.
def family_similarity(d):
    rope, elapsed, rem, lives = d["rope"], d["elapsed"], d["rem"], d["lives"]
    scales = np.geomspace(0.2, 5, 41)

    def estimate(series, ages, others):
        """Life at each stop, from past ropes. series and ages belong to one rope."""
        out = np.empty(len(ages))
        for s in range(len(ages)):
            step = max(1, (s + 1) // 40)
            now_i, now_a = series[: s + 1 : step], ages[: s + 1 : step]
            dist, life = [], []
            for r, (hist_age, hist_i, hist_life) in others.items():
                for g in scales:
                    d2 = np.mean((np.interp(now_a * g, hist_age, hist_i) - now_i) ** 2)
                    candidate = hist_life / g
                    if candidate >= ages[s]:
                        dist.append(d2)
                        life.append(np.log(candidate))
            if not life:
                out[s] = np.log(ages[s] + 1)
                continue
            dist, life = np.array(dist), np.array(life)
            h = np.quantile(dist, 0.1) + 1e-9
            weights = np.exp(-dist / h)
            out[s] = np.sum(weights * life) / weights.sum()
        return np.log1p(np.clip(np.exp(out) - ages, 0, None))

    def make_fold(kind):
        indicator = indicators(d, kind)
        indicator = indicator / (np.std(indicator) + 1e-9)
        ropes = range(len(d["names"]))
        record = {r: (elapsed[rope == r], indicator[rope == r], lives[r]) for r in ropes}

        def fold(t):
            test = rope == t
            train = [r for r in ropes if r != t]
            errors, weights = [], []
            for r in train:
                m = np.flatnonzero(rope == r)[::4]
                pred = estimate(indicator[m], elapsed[m], {k: record[k] for k in train if k != r})
                errors.append(np.log1p(rem[m]) - pred)
                weights.append(np.full(len(m), 1.0 / len(m)))
            low, high = np.quantile(np.concatenate(errors), [0.1, 0.9], weights=np.concatenate(weights), method="inverted_cdf")
            pred = estimate(indicator[test], elapsed[test], {k: record[k] for k in train})
            return score(rem[test], lives[t], pred, pred + low, pred + high), pred
        return fold

    for kind in ("mean section change", "worst section change"):
        run_folds(d, make_fold(kind), f"m8 similarity, {kind}")


FAMILIES = {
    "measures": family_measures, "stage": family_stage, "fusion": family_fusion,
    "static": family_static, "bayes": family_bayes, "similarity": family_similarity,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("families", nargs="*", default=list(FAMILIES))
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    d = load_data()
    print("stops", len(d["rope"]), "all features", d["all"].shape[1], flush=True)
    for family in args.families:
        print(f"\n== {family}", flush=True)
        FAMILIES[family](d)


if __name__ == "__main__":
    main()
