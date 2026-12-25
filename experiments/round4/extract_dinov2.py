"""DINOv2 ViT-B/14 (self-supervised, facebook/dinov2-base) tokens of every image for the 'dinov2' variant (R4-M2c).

  python extract_dinov2.py --gpu 0
Same input as the final model: the 256 x 256 full-frame cache resized to 224 x 224 (anti-aliased bilinear), ImageNet
normalisation; the 16 x 16 patch tokens are average-pooled to 4 x 4 = 16 tokens of size 768. Writes cache/dinov2_base_tokens.npy.
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModel
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import IMAGES, MEAN, STD

p = argparse.ArgumentParser(); p.add_argument("--gpu", type=int, default=0); a = p.parse_args()
dev = f"cuda:{a.gpu}"
out_path = Path(__file__).resolve().parent / "cache" / "dinov2_base_tokens.npy"; out_path.parent.mkdir(exist_ok=True)
vit = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=True).to(dev).eval().half()
cache = np.load(IMAGES, mmap_mode="r"); n = len(cache)
out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n, 16, 768))
mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
with torch.inference_mode():
    for s in range(0, n, 256):
        x = torch.from_numpy(np.ascontiguousarray(cache[s:s + 256])).to(dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        h = vit(pixel_values=((x - mean) / std).half()).last_hidden_state[:, 1:, :]
        g = h.reshape(len(x), 16, 16, 768).permute(0, 3, 1, 2)
        out[s:s + 256] = F.avg_pool2d(g.float(), 4).flatten(2).transpose(1, 2).half().cpu().numpy()
        if s % 5120 == 0: print(s, n, flush=True)
out.flush(); print("done", out_path)
