"""FatigueCV's CNNs (2607.28695) on rope photos, tested on unseen ropes.

As in the paper: SE-CNN (5 blocks, SE r=16 after blocks 3-5, average + max pooling), ResNet-50
(ImageNet, stages 1-2 frozen) and VGG-16 (ImageNet, blocks 1-3 frozen, 4x4 pooling to 8192), all
with a shared layer and mean and log-variance heads. GNLL loss on z-scored log10 life, AdamW 3e-4,
weight decay 1e-4, cosine to 1e-6 over 60 epochs, batch 16, patience 12, gradient clip 1.0, 224x224.

Differences, needed for ropes or for run time:
- The target is log10(remaining cycles + 1), because ropes wear during a test.
- Load joins the shared layer. The paper's steels have no load, and every rope baseline uses it.
- Each epoch samples 2 photos per stop, because 9 from one stop are near-duplicates and a full run
  would take days. Every rope counts equally in the loss.
- Early stopping uses 2 held-out ropes. The paper's split is random.
- The 7-stage microscope preprocessing is left out: it targets scale bars and vignetting, and uses
  a QC gate. CLAHE and elastic warping are left out of the augmentation for speed.
- Each stop's prediction is the mean over its photos. The range uses the predicted variance.
- VGG-16 trains in full precision. It has no batch norm, and went to NaN in half precision on every rope.

Run one process per GPU with --shard 0 or 1, then --merge.
"""

import argparse
import json
import time
import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

from labels import load_labels
from cache_images import CACHE
from rul_cycles import score, summarize
from stops import FEATURES

RESULTS = __import__("model_tests").OUT / "fatiguecv"  # follows ROPE_LOADS (new-load runs go to model_tests_newloads)
EPOCHS, PATIENCE, BATCH = 60, 12, 16
PHOTOS_PER_STOP = 2
VAL_ROPES = 2
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

TRAIN = T.Compose([
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomChoice([T.RandomRotation((0, 0)), T.RandomRotation((90, 90))]),
    T.RandomAffine(20, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    T.Resize((224, 224)), T.ColorJitter(brightness=0.2, contrast=0.2),
    T.ToTensor(), T.Normalize(MEAN, STD),
])
EVAL = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])


class SE(nn.Module):
    def __init__(self, channels: int, ratio: int = 16):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(channels, channels // ratio), nn.ReLU(), nn.Linear(channels // ratio, channels), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(dim=(2, 3)))[:, :, None, None]


class SECNN(nn.Module):
    """Five blocks with SE after 3-5. The paper gives no widths: these make 5.4 million parameters, against its 8.2."""

    def __init__(self):
        super().__init__()
        blocks, widths = [], (32, 64, 128, 256, 512)
        channels = 3
        for i, width in enumerate(widths):
            layers = [nn.Conv2d(channels, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
                      nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU()]
            if i >= 2:
                layers.append(SE(width))
            layers.append(nn.MaxPool2d(2))
            blocks.append(nn.Sequential(*layers))
            channels = width
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = widths[-1] * 2

    def forward(self, x):
        x = self.blocks(x)
        return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)


class ResNetTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        for block in (net.conv1, net.bn1, net.layer1, net.layer2):
            block.requires_grad_(False)
        net.fc = nn.Identity()
        self.net, self.out_dim = net, 2048

    def forward(self, x):
        return self.net(x)


class VGGTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        net = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        for layer in net.features[:17]:  # blocks 1-3
            layer.requires_grad_(False)
        self.features, self.pool, self.out_dim = net.features, nn.AdaptiveAvgPool2d(4), 8192

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


class DualHead(nn.Module):
    def __init__(self, trunk: nn.Module):
        super().__init__()
        self.trunk = trunk
        self.shared = nn.Sequential(nn.Linear(trunk.out_dim + 1, 512), nn.ReLU(), nn.Linear(512, 128), nn.LayerNorm(128), nn.ReLU())
        self.mean, self.log_var = nn.Linear(128, 1), nn.Linear(128, 1)

    def forward(self, image, load):
        h = self.shared(torch.cat([self.trunk(image), load], dim=1))
        return self.mean(h).squeeze(1), self.log_var(h).squeeze(1).clamp(-8, 6)


ARCHS = {"SE-CNN": SECNN, "ResNet-50": ResNetTrunk, "VGG-16": VGGTrunk}
HALF_PRECISION = {"SE-CNN": True, "ResNet-50": True, "VGG-16": False}


class Photos(Dataset):
    def __init__(self, indices, y, load, weight, transform):
        self.indices, self.y, self.load, self.weight, self.transform = indices, y, load, weight, transform
        self.cache = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self.cache is None:
            self.cache = np.load(CACHE, mmap_mode="r")
        index = int(self.indices[i])
        image = T.functional.to_pil_image(np.asarray(self.cache[index]).copy())
        return self.transform(image), np.float32(self.load[index]), np.float32(self.y[index]), np.float32(self.weight[index])


def sample_photos(rng, rope, stop, ropes, keep):
    picked = []
    for r in ropes:
        members = np.flatnonzero((rope == r) & keep)
        for s in np.unique(stop[members]):
            current = members[stop[members] == s]
            picked.append(rng.choice(current, min(PHOTOS_PER_STOP, len(current)), replace=False))
    return np.concatenate(picked)


def gnll(mean, log_var, y):
    return 0.5 * (torch.exp(-log_var) * (y - mean) ** 2 + log_var)


@torch.inference_mode()
def predict(model, loader, device, half=True):
    model.eval()
    means, variances, labels, weights = [], [], [], []
    for image, load, y, w in loader:
        with torch.amp.autocast("cuda", enabled=half):
            m, s = model(image.to(device, non_blocking=True), load.to(device)[:, None])
        means.append(m.float().cpu().numpy())
        variances.append(s.float().exp().cpu().numpy())
        labels.append(y.numpy())
        weights.append(w.numpy())
    return tuple(np.concatenate(v) for v in (means, variances, labels, weights))


def run_fold(arch, t, labels, device):
    rope, stop, keep = labels["rope"], labels["stop"], labels["keep"]
    rem = labels["rem_cycles"]
    others = [r for r in range(len(labels["names"])) if r != t]
    rng = np.random.default_rng(1000 + t)
    val_ropes = rng.choice(others, VAL_ROPES, replace=False).tolist()
    fit_ropes = [r for r in others if r not in val_ropes]

    log_rem = np.log10(rem.clip(0) + 1)
    fit_mask = np.isin(rope, fit_ropes) & keep
    mu, sigma = float(log_rem[fit_mask].mean()), float(log_rem[fit_mask].std())
    y = (log_rem - mu) / sigma
    load = np.log(labels["loads"][rope])
    load_mu, load_sd = float(load[fit_mask].mean()), float(load[fit_mask].std())
    load = (load - load_mu) / load_sd
    weight = (1 / np.bincount(rope[keep], minlength=len(labels["names"])))[rope]
    weight = weight / weight[fit_mask].mean()

    torch.manual_seed(42 + t)
    model = DualHead(ARCHS[arch]()).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    half = HALF_PRECISION[arch]
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    val_idx = sample_photos(np.random.default_rng(5), rope, stop, val_ropes, keep)
    val_loader = DataLoader(Photos(val_idx, y, load, weight, EVAL), batch_size=128, num_workers=4, pin_memory=True, persistent_workers=True)
    best, state, wait, history = np.inf, None, 0, []
    for epoch in range(EPOCHS):
        start = time.time()
        fit_idx = sample_photos(rng, rope, stop, fit_ropes, keep)
        loader = DataLoader(Photos(fit_idx, y, load, weight, TRAIN), batch_size=BATCH, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
        model.train()
        total, batches = 0.0, 0
        for image, l, target, w in loader:
            image, l, target, w = image.to(device, non_blocking=True), l.to(device)[:, None], target.to(device), w.to(device)
            with torch.amp.autocast("cuda", enabled=half):
                m, s = model(image, l)
                loss = (w * gnll(m, s, target)).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            batches += 1
        scheduler.step()
        vm, vv, vy, vw = predict(model, val_loader, device, half)
        val_loss = float(np.average(0.5 * ((vy - vm) ** 2 / vv + np.log(vv)), weights=vw))
        history.append({"epoch": epoch + 1, "train_loss": total / max(batches, 1), "val_loss": val_loss, "seconds": time.time() - start})
        print(f"  {arch} {labels['names'][t]} epoch {epoch + 1} train={total / max(batches, 1):.3f} val={val_loss:.3f} {time.time() - start:.0f}s", flush=True)
        if val_loss < best:
            best, state, wait = val_loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(state)

    test_idx = np.flatnonzero((rope == t) & keep)
    test_loader = DataLoader(Photos(test_idx, y, load, weight, EVAL), batch_size=128, num_workers=6, pin_memory=True)
    m, v, _, _ = predict(model, test_loader, device, half)
    stops = stop[test_idx]
    unique = np.unique(stops)
    mean = np.array([m[stops == s].mean() for s in unique])
    var = np.array([v[stops == s].mean() + m[stops == s].var() for s in unique])
    true_rem = np.array([rem[test_idx][stops == s][0] for s in unique])
    to_log1p = lambda z: (z * sigma + mu) * np.log(10)  # log1p(remaining), which score() expects
    pred = to_log1p(mean)
    half = 1.2816 * np.sqrt(var) * sigma * np.log(10)
    row = score(true_rem, labels["lives"][t], pred, pred - half, pred + half)
    row.update(best_epoch=int(np.argmin([h["val_loss"] for h in history]) + 1), history=history, pred=pred.tolist())
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--arch", nargs="*", default=list(ARCHS))
    parser.add_argument("--ropes", type=int, nargs="*", default=None)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    labels = load_labels()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.merge:
        for arch in ARCHS:
            files = [RESULTS / f"{arch}_rope{t}.json" for t in range(len(labels["names"]))]
            rows = [json.loads(f.read_text()) for f in files if f.exists()]
            if rows:
                summarize(f"{arch} ({len(rows)}/11)", rows)
                print("  per rope % life: " + " ".join(f"{r['pct_life']:.0f}" for r in rows))
        return
    device = torch.device("cuda")
    for arch in args.arch:
        for t in args.ropes if args.ropes is not None else range(len(labels["names"])):
            path = RESULTS / f"{arch}_rope{t}.json"
            if (args.ropes is None and t % 2 != args.shard) or path.exists():
                continue
            row = run_fold(arch, t, labels, device)
            path.write_text(json.dumps(row, default=float))
            print(f"{arch} {labels['names'][t]}: {row['mae']:.0f} cycles, {row['pct_life']:.0f}% of life, cover {row['cover80']:.0f}%", flush=True)


if __name__ == "__main__":
    main()
