"""Two models for remaining cycles on unseen ropes (leave-one-rope-out).

1. Worst-section pooling: score each image or tile, then combine scores per stop.
2. Wear curve + load: a Bayesian estimate of the rope's total life. The prior comes from
   load (log-log S-N fit). Each stop's image-based wear estimate then updates it, using
   how wear estimates behaved on held-out training ropes. Stops are strongly correlated,
   so each stop's evidence is divided by TEMPERING, chosen on training ropes.

Settings are fixed or chosen by inner leave-one-rope-out, never on the test rope.
"""

import h5py
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from rul_cycles import rope_weights, score, summarize
from stops import FEATURES, LOAD_KN, kept_images, load_stops

ALPHAS = (1e1, 1e2, 1e3, 1e4)
PCA_DIMS = 128
PCA_SAMPLES = 20000
TEMPERING = (5, 20, 50, 100)
GRID_SIZE = 600
BINS = 20
MIN_PRIOR_SIGMA = 0.3


def project(x_fit: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    scaler = StandardScaler().fit(x_fit)
    subset = np.random.default_rng(0).permutation(len(x_fit))[:PCA_SAMPLES]
    pca = PCA(PCA_DIMS, random_state=0).fit(scaler.transform(x_fit[subset]))
    return [pca.transform(scaler.transform(x)).astype(np.float32) for x in (x_fit, *others)]


def fit_ridge(x, y, rope, alpha):
    return Ridge(alpha=alpha).fit(x, y, sample_weight=rope_weights(rope))


def aggregate(scores: np.ndarray, stop_keys: np.ndarray, how: str) -> np.ndarray:
    """Combine image or tile scores into one per stop. Lower score = more worn."""
    order = np.argsort(stop_keys, kind="stable")
    _, starts = np.unique(stop_keys[order], return_index=True)
    groups = np.split(scores[order], starts[1:])
    if how == "mean":
        return np.array([g.mean() for g in groups])
    if how == "worst 25%":
        return np.array([np.quantile(g, 0.25) for g in groups])
    if how == "worst":
        return np.array([g.min() for g in groups])
    raise ValueError(how)


def run_pooling(unit: str, data: dict, lives: np.ndarray) -> dict[str, list[dict]]:
    with h5py.File(FEATURES, "r") as f:
        tiles = f["tiles_mean"][:].astype(np.float32)
        image_rope, image_stop = f["rope"][:], f["stop_id"][:]
    keep = kept_images(image_rope, image_stop, data["ropes"])
    tiles, image_rope, image_stop = tiles[keep], image_rope[keep], image_stop[keep]
    if unit == "image":
        features, rope, stop = tiles.mean(axis=1), image_rope, image_stop
    else:
        n_tiles = tiles.shape[1]
        features = tiles.reshape(-1, tiles.shape[-1])
        rope, stop = np.repeat(image_rope, n_tiles), np.repeat(image_stop, n_tiles)
    del tiles

    names = [meta["rope_id"] for meta in data["ropes"]]
    keys = rope * 100000 + stop
    stop_rope = data["rope"]
    rem = lives[stop_rope] - data["elapsed"]
    y_stop = np.log1p(rem)
    y = y_stop[np.searchsorted(stop_rope * 100000 + data["stop"], keys)]
    log_load = np.log([LOAD_KN[names[r]] for r in rope]).astype(np.float32)
    load_z = ((log_load - np.log(150)) / 0.5)[:, None]

    results = {how: [] for how in ("mean", "worst 25%", "worst")}
    for test in range(len(names)):
        held = rope == test
        x_train, x_test = project(features[~held], features[held])
        x_train = np.hstack([x_train, load_z[~held]])
        x_test = np.hstack([x_test, load_z[held]])
        y_train, rope_train, keys_train = y[~held], rope[~held], keys[~held]
        stop_train_rope = aggregate(rope_train.astype(float), keys_train, "mean").astype(int)
        stop_train_y = aggregate(y_train, keys_train, "mean")

        best = None
        for alpha in ALPHAS:
            scores = np.empty(len(y_train))
            for r in np.unique(rope_train):
                inner = rope_train == r
                model = fit_ridge(x_train[~inner], y_train[~inner], rope_train[~inner], alpha)
                scores[inner] = model.predict(x_train[inner])
            pooled = aggregate(scores, keys_train, "mean")
            loss = np.mean(
                [np.abs(pooled - stop_train_y)[stop_train_rope == r].mean() for r in np.unique(rope_train)]
            )
            if best is None or loss < best[0]:
                best = (loss, alpha, scores)
        _, alpha, inner_scores = best

        model = fit_ridge(x_train, y_train, rope_train, alpha)
        scores = model.predict(x_test)
        for how in results:
            errors = stop_train_y - aggregate(inner_scores, keys_train, how)
            shift = np.median(errors)  # worst-section scores sit low by construction
            low, high = np.quantile(
                errors - shift, [0.1, 0.9], weights=rope_weights(stop_train_rope), method="inverted_cdf"
            )
            pred = aggregate(scores, keys[held], how) + shift
            results[how].append(score(rem[stop_rope == test], lives[test], pred, pred + low, pred + high))
        print(f"  {unit} {names[test]} alpha={alpha:.0e}", flush=True)
    return results


def life_prior(loads: np.ndarray, lives: np.ndarray, load: float) -> tuple[float, float]:
    """S-N fit in log-log space, with sigma from leave-one-out errors of the fit."""
    slope, intercept = np.polyfit(np.log(loads), np.log(lives), 1)
    residuals = []
    for i in range(len(loads)):
        keep = np.arange(len(loads)) != i
        s, c = np.polyfit(np.log(loads[keep]), np.log(lives[keep]), 1)
        residuals.append(np.log(lives[i]) - (c + s * np.log(loads[i])))
    return intercept + slope * np.log(load), max(float(np.std(residuals)), MIN_PRIOR_SIGMA)


def wear_response(fractions: np.ndarray, estimates: np.ndarray, rope: np.ndarray):
    """Mean and spread of the wear estimate at each true life fraction."""
    edges = np.linspace(0, 1, BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    weights = rope_weights(rope)
    bins = np.clip(np.digitize(fractions, edges) - 1, 0, BINS - 1)
    mean, std = np.empty(BINS), np.empty(BINS)
    for b in range(BINS):
        chosen = bins == b
        mean[b] = np.average(estimates[chosen], weights=weights[chosen])
        std[b] = np.sqrt(np.average((estimates[chosen] - mean[b]) ** 2, weights=weights[chosen]))
    return centers, mean, np.maximum(std, 0.02)


def filter_life(estimates, elapsed, prior_mean, prior_sigma, response, tempering, ceiling) -> tuple:
    """Posterior over total life after each stop: median, 10% and 90% remaining cycles."""
    grid = np.exp(np.linspace(np.log(50), np.log(ceiling), GRID_SIZE))
    log_post = -0.5 * ((np.log(grid) - prior_mean) / prior_sigma) ** 2
    centers, mean, std = response
    median, low, high = [], [], []
    for estimate, cycles in zip(estimates, elapsed):
        fraction = np.minimum(cycles / grid, 1.0)
        mu, sigma = np.interp(fraction, centers, mean), np.interp(fraction, centers, std)
        if np.isfinite(tempering):
            log_post = log_post + (-0.5 * ((estimate - mu) / sigma) ** 2 - np.log(sigma)) / tempering
        alive = grid >= cycles  # the rope has survived this far
        post = np.where(alive, np.exp(log_post - log_post[alive].max()), 0.0)
        quantiles = np.cumsum(post) / post.sum()
        q10, q50, q90 = np.interp([0.1, 0.5, 0.9], quantiles, grid)
        median.append(q50 - cycles)
        low.append(q10 - cycles)
        high.append(q90 - cycles)
    to_log = lambda v: np.log1p(np.clip(np.array(v), 0, None))
    return to_log(median), to_log(low), to_log(high)


def run_wear_curve(data: dict, lives: np.ndarray) -> dict[str, list[dict]]:
    rope, elapsed = data["rope"], data["elapsed"]
    names = [meta["rope_id"] for meta in data["ropes"]]
    loads = np.array([LOAD_KN[name] for name in names], dtype=np.float64)
    fraction = elapsed / lives[rope]
    ceiling = 3 * lives.max()
    results = {"wear curve + load": [], "load prior only": []}
    for test in range(len(names)):
        held = rope == test
        x_train, x_test = project(data["x"][~held], data["x"][held])
        y_train, rope_train = fraction[~held], rope[~held]

        best = None
        for alpha in ALPHAS:
            estimates = np.empty(len(y_train))
            for r in np.unique(rope_train):
                inner = rope_train == r
                model = fit_ridge(x_train[~inner], y_train[~inner], rope_train[~inner], alpha)
                estimates[inner] = model.predict(x_train[inner])
            loss = np.abs(estimates - y_train).mean()
            if best is None or loss < best[0]:
                best = (loss, alpha, estimates)
        _, alpha, estimates = best
        response = wear_response(y_train, estimates, rope_train)

        others = np.unique(rope_train)
        chosen, best_loss = None, np.inf
        for tempering in TEMPERING:
            errors = []
            for r in others:
                keep = others[others != r]
                prior = life_prior(loads[keep], lives[keep], loads[r])
                inner = rope_train == r
                pred, _, _ = filter_life(
                    estimates[inner], elapsed[~held][inner], *prior, response, tempering, ceiling
                )
                rem = lives[r] - elapsed[~held][inner]
                errors.append(np.abs(np.expm1(pred) - rem).mean() / lives[r])
            if np.mean(errors) < best_loss:
                chosen, best_loss = tempering, np.mean(errors)

        model = fit_ridge(x_train, y_train, rope_train, alpha)
        prior = life_prior(loads[others], lives[others], loads[test])
        rem = lives[test] - elapsed[held]
        for name, tempering in (("wear curve + load", chosen), ("load prior only", np.inf)):
            pred, low, high = filter_life(
                model.predict(x_test), elapsed[held], *prior, response, tempering, ceiling
            )
            results[name].append(score(rem, lives[test], pred, low, high))
        row = results["wear curve + load"][-1]
        print(
            f"  {names[test]:10s} alpha={alpha:.0e} tempering={chosen:3d} prior_life={np.exp(prior[0]):6.0f} "
            f"true_life={lives[test]:5.0f}  MAE={row['mae']:5.0f}  %life={row['pct_life']:3.0f}  "
            f"last25={row['last25']:4.0f}  too_optimistic={row['over']:3.0f}%  cover80={row['cover80']:3.0f}%",
            flush=True,
        )
    return results


def main() -> None:
    data = load_stops("tiles")
    names = [meta["rope_id"] for meta in data["ropes"]]
    lives = np.array([data["elapsed"][data["rope"] == r].max() for r in range(len(names))])

    print("Wear curve + load", flush=True)
    curve = run_wear_curve(data, lives)
    tables = dict(curve)
    for unit in ("image", "tile"):
        print(f"Pooling per {unit}", flush=True)
        for how, rows in run_pooling(unit, data, lives).items():
            tables[f"{unit} scores, {how}"] = rows

    print("\nSummary, mean±std over ropes")
    for name, rows in tables.items():
        summarize(name, rows)
    print("\nPer rope, % of life error")
    print(f"{'':30s}" + " ".join(f"{n[7:]:>4s}" for n in names))
    for name, rows in tables.items():
        print(f"{name:30s}" + " ".join(f"{row['pct_life']:4.0f}" for row in rows))


if __name__ == "__main__":
    main()
