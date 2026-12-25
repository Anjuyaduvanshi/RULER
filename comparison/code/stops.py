"""Stop-level view of the rope features, with labels derived from real stops."""

import json
import os
from pathlib import Path

import h5py
import numpy as np

FEATURES = Path(os.environ.get("ROPE_FEATURES", Path(__file__).resolve().parents[2] / "data/prepared/features.h5"))  # set ROPE_FEATURES to use another copy

# From each rope folder's rig settings note ("Cylinder Force", "Cycles to Camera Routine").
# NewRope9 has no note, so its values come from the earlier configuration's notes. descriptions.json is
# wrong for NewRope7 (200 kN). Life = stops x cycles per stop; no rig counter was found.
LOAD_KN = {
    "NewRope1": 100, "NewRope2": 60, "NewRope3": 200, "NewRope4": 150, "NewRope5": 150,
    "NewRope6": 100, "NewRope7": 60, "NewRope8": 250, "NewRope9": 150, "NewRope10": 280,
    "NewRope11": 220,
}
# What-if only (2026-12-08): ROPE_LOADS=whatif uses the loads estimated from each rope's life on the other ropes'
# load-life curve (NewRope1 60 kN, NewRope6 200 kN). Not rig values; never the default.
import os as _os
if _os.environ.get("ROPE_LOADS") == "whatif":
    LOAD_KN = {**LOAD_KN, "NewRope1": 60, "NewRope6": 200}
# Loads on the drive as of 2026-12-08 12:55 (dataset owner): NewRope1 60 kN, NewRope6 back to 100 kN.
elif _os.environ.get("ROPE_LOADS") == "drive":
    LOAD_KN = {**LOAD_KN, "NewRope1": 60}
elif _os.environ.get("ROPE_LOADS") == "drive200":  # 2026-12-08: user decision, NewRope1 60 kN, NewRope6 200 kN
    LOAD_KN = {**LOAD_KN, "NewRope1": 60, "NewRope6": 200}
# Loads on the drive as of 2026-12-08 14:53: NewRope1 60 kN, NewRope6 190 kN.
elif _os.environ.get("ROPE_LOADS") == "drive190":
    LOAD_KN = {**LOAD_KN, "NewRope1": 60, "NewRope6": 190}
CYCLES_PER_STOP = {"NewRope1": 20, "NewRope2": 15}  # 10 for every other rope
STAGE_BOUNDARIES = (0.75, 0.55, 0.25)
# Stops at the end of a folder that do not show that rope. NewRope2's last stop (images
# 5168-5176) was taken after NewRope3 was fitted, 45 h after NewRope2's previous stop.
EXCLUDED_LAST_STOPS = {"NewRope2": 1}


def stop_count(meta: dict) -> int:
    return meta["n_stops"] - EXCLUDED_LAST_STOPS.get(meta["rope_id"], 0)


def kept_images(rope: np.ndarray, stop_id: np.ndarray, ropes: list[dict]) -> np.ndarray:
    """True for images that belong to the rope in their folder."""
    return stop_id < np.array([stop_count(meta) for meta in ropes])[rope]


def stage_of(rul: np.ndarray) -> np.ndarray:
    """0 = Healthy ... 3 = Critical, using the earlier configuration's boundaries."""
    rul = np.asarray(rul)
    return np.sum([rul <= b for b in STAGE_BOUNDARIES], axis=0)


def load_stops(view: str, path: Path = FEATURES) -> dict:
    """Pool each stop's images into one vector.

    A stop is treated as an unordered set: mean and std over its image vectors. Positions
    do repeat between nearby stops, which this does not use. view is "global" or "tiles".
    """
    with h5py.File(path, "r") as f:
        if not f["done"][:].all():
            raise ValueError(f"{path} is incomplete")
        ropes = json.loads(f.attrs["ropes"])
        rope = f["rope"][:]
        stop_id = f["stop_id"][:]
        if view == "global":
            images = f["global_mean"][:].astype(np.float32)
        elif view == "tiles":
            images = f["tiles_mean"][:].astype(np.float32).mean(axis=1)
        else:
            raise ValueError(view)

    x, rope_out, stop_out, rul, elapsed = [], [], [], [], []
    for r, meta in enumerate(ropes):
        last_stop = stop_count(meta) - 1
        cycles = CYCLES_PER_STOP.get(meta["rope_id"], 10)
        for s in range(stop_count(meta)):
            members = images[(rope == r) & (stop_id == s)]
            x.append(np.concatenate([members.mean(axis=0), members.std(axis=0)]))
            rope_out.append(r)
            stop_out.append(s)
            rul.append(1.0 - s / last_stop)
            elapsed.append(s * cycles)
    return {
        "x": np.stack(x),
        "rope": np.array(rope_out),
        "stop": np.array(stop_out),
        "rul": np.array(rul, dtype=np.float32),
        "elapsed": np.array(elapsed, dtype=np.float32),
        "ropes": ropes,
    }
