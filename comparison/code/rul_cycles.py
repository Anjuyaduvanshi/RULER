"""Predict remaining cycles on unseen ropes (leave-one-rope-out).

Features come only from the current and earlier stops. Models predict log remaining
cycles. The 80% range comes from errors on inner held-out ropes, never the test rope.
Cycle counts assume stops x CYCLES_PER_STOP, which the rig's records have not confirmed.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stops import LOAD_KN, load_stops

ALPHAS = (1e1, 1e2, 1e3, 1e4)
PCA_DIMS = 128
WINDOWS = (1, 10, 30)


def rope_weights(rope: np.ndarray) -> np.ndarray:
    weights = 1.0 / np.bincount(rope)[rope]
    return weights / weights.mean()


def rolling_mean(x: np.ndarray, rope: np.ndarray, window: int) -> np.ndarray:
    """Mean over the last `window` stops of the same rope, using no future stops."""
    out = np.empty_like(x)
    for r in np.unique(rope):
        members = np.flatnonzero(rope == r)
        totals = np.cumsum(x[members], axis=0)
        for i in range(len(members)):
            start = i - window
            total = totals[i] - (totals[start] if start >= 0 else 0)
            out[members[i]] = total / min(i + 1, window)
    return out


def fit(x, y, rope, alpha, n_meta):
    """The last n_meta columns (load, age) skip PCA, which would otherwise discard them."""
    n_images = x.shape[1] - n_meta
    columns = [("meta", StandardScaler(), list(range(n_images, x.shape[1])))]
    if n_images:
        images = make_pipeline(StandardScaler(), PCA(PCA_DIMS, random_state=0))
        columns.append(("images", images, list(range(n_images))))
    model = make_pipeline(ColumnTransformer(columns), Ridge(alpha=alpha))
    model.fit(x, y, ridge__sample_weight=rope_weights(rope))
    return model


def fit_with_range(x, y, rope, n_meta):
    """Pick alpha and the 80% error quantiles using inner leave-one-rope-out."""
    best = None
    for alpha in ALPHAS:
        errors = np.empty(len(y))
        for r in np.unique(rope):
            held = rope == r
            errors[held] = y[held] - fit(x[~held], y[~held], rope[~held], alpha, n_meta).predict(x[held])
        loss = np.mean([np.abs(errors[rope == r]).mean() for r in np.unique(rope)])
        if best is None or loss < best[0]:
            best = (loss, alpha, errors)
    _, alpha, errors = best
    low, high = np.quantile(errors, [0.1, 0.9], weights=rope_weights(rope), method="inverted_cdf")
    return fit(x, y, rope, alpha, n_meta), low, high


def score(rem, life, log_pred, log_low, log_high) -> dict:
    pred = np.expm1(log_pred).clip(0)
    low, high = np.expm1(log_low).clip(0), np.expm1(log_high).clip(0)
    late = rem <= np.quantile(rem, 0.25)
    return {
        "mae": np.abs(pred - rem).mean(),
        "pct_life": 100 * np.abs(pred - rem).mean() / life,
        "last25": np.abs(pred - rem)[late].mean(),
        "over": 100 * (pred > rem).mean(),
        "cover80": 100 * ((rem >= low) & (rem <= high)).mean(),
    }


def summarize(name: str, rows: list[dict]) -> None:
    keys = {"mae": "MAE cycles", "pct_life": "% of life", "last25": "last-25% MAE",
            "over": "% too optimistic", "cover80": "80% range coverage"}
    cells = "  ".join(
        f"{label}={np.mean([r[k] for r in rows]):.0f}±{np.std([r[k] for r in rows]):.0f}"
        for k, label in keys.items()
    )
    print(f"{name:30s} {cells}", flush=True)


def main() -> None:
    data = load_stops("tiles")
    rope, elapsed = data["rope"], data["elapsed"]
    names = [meta["rope_id"] for meta in data["ropes"]]
    lives = np.array([elapsed[rope == r].max() for r in range(len(names))])
    rem = lives[rope] - elapsed
    y = np.log1p(rem)
    log_load = np.log(np.array([LOAD_KN[names[r]] for r in rope], dtype=np.float32))[:, None]
    log_age = np.log1p(elapsed)[:, None]
    print("life per rope:", dict(zip(names, lives.astype(int).tolist())))

    variants = {"load + age, no images": (np.hstack([log_load, log_age]), 2)}
    for window in WINDOWS:
        smooth = rolling_mean(data["x"], rope, window)
        variants[f"images + load, last {window}"] = (np.hstack([smooth, log_load]), 1)
    variants["images + load + age, last 1"] = (np.hstack([data["x"], log_load, log_age]), 2)
    variants["images + load + age, last 10"] = (
        np.hstack([rolling_mean(data["x"], rope, 10), log_load, log_age]),
        2,
    )

    per_rope = {}
    for name, (x, n_meta) in variants.items():
        rows = []
        for r in range(len(names)):
            test = rope == r
            model, low, high = fit_with_range(x[~test], y[~test], rope[~test], n_meta)
            pred = model.predict(x[test])
            rows.append(score(rem[test], lives[r], pred, pred + low, pred + high))
        summarize(name, rows)
        per_rope[name] = rows

    print("\nPer rope, % of life error")
    print(f"{'':30s}" + " ".join(f"{n[7:]:>4s}" for n in names))
    for name, rows in per_rope.items():
        print(f"{name:30s}" + " ".join(f"{row['pct_life']:4.0f}" for row in rows))


if __name__ == "__main__":
    main()
