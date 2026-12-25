"""Paths, ropes, loads and training settings for the rope RUL model."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"

# Raw images, one folder per rope (ImagesDDMonth_NewRopeK): set ROPE_DATASET, or place (or link) the dataset at data/RopeDataset.
DATASET_ROOT = Path(os.environ.get("ROPE_DATASET", DATA / "RopeDataset"))
# Large prepared files (made by prepare.py). They are written to data/prepared/.
PREPARED = DATA / "prepared"
INDEX = DATA / "index.npz"                      # one row per image: rope, stop, time, trigger number, section slot
IMAGES = PREPARED / "images256.npy"             # every image at 256 x 256, uint8, in INDEX order
TOKENS = PREPARED / "vit_frozen_tokens.npy"    # frozen ViT-H/14 tokens, (images, 16, 1280), float16, in INDEX order

ROPES = [f"NewRope{k}" for k in range(1, 12)]   # the 11 ropes run to failure on the same camera setup
LOAD_KN = {"NewRope1": 60, "NewRope2": 60, "NewRope3": 200, "NewRope4": 150, "NewRope5": 150, "NewRope6": 200,
           "NewRope7": 60, "NewRope8": 250, "NewRope9": 150, "NewRope10": 280, "NewRope11": 220}
CYCLES_PER_STOP = {"NewRope1": 20, "NewRope2": 15}  # 10 for every other rope
EXCLUDED_LAST_STOPS = {"NewRope2": 1}  # NewRope2's last stop was imaged after NewRope3 was fitted
N_SLOTS = 9  # image positions along the rope at each stop
STOP_GAP_SECONDS = 7.0  # images within a stop are ~1.4 s apart; stops are 39 s or more apart

# Frozen backbone (the earlier configuration's).
VIT_MODEL = "vit_huge_patch14_224.orig_in21k"
EMBED_DIM = 1280
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# the earlier configuration's heads and loss.
LOAD_EMBED_DIM, FUSION_HEADS, REGRESSOR_HIDDEN = 64, 4, 256
LOAD_KN_LEVELS = (60, 100, 150, 200, 220, 250, 280)  # the earlier configuration's load classes, used by the auxiliary load classifier
STAGE_BOUNDARIES = (0.75, 0.55, 0.25)  # share of life left at the stage boundaries of the auxiliary stage head
LAMBDA_HUBER, LAMBDA_MSE_AUX, LAMBDA_LOAD_CLS = 1.0, 0.1, 0.1

# Training (the earlier configuration's optimiser settings).
EPOCHS, WARMUP_EPOCHS = 20, 5
LR, WEIGHT_DECAY = 3e-5, 1e-4
SEEDS = 3
STOPS_PER_BATCH = 8
MAX_PHOTOS = 10
