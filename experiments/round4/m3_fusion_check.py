"""R4-M3: numerical check that the load-conditioned 'cross-attention' of model.py reduces to an additive, load-dependent
bias: with the key/value context = two copies of one load token, the softmax weights are uniform and the attention output
is W_o (W_v z_L + b_v) + b_o for every image token, independent of the image tokens X.

  python m3_fusion_check.py      (CPU, seconds; no figure needed beyond the bar plot of the deviations)
Writes m3_fusion_check.json and figures/m3_fusion_check.png.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import FIG, V2, dump

sys.path.insert(0, str(V2))
from model import RopeRUL  # noqa: E402

torch.manual_seed(0)
m = RopeRUL().eval()
for p in m.parameters():  # random, non-zero weights (the gate and output layers start at zero)
    torch.nn.init.normal_(p, std=0.05)
res = {}
with torch.no_grad():
    loads = torch.tensor([-1.0, 0.0, 1.2])
    X = torch.randn(3, 16, 1280) * 3
    token = m.proj(m.load_in(loads[:, None])).unsqueeze(1)
    ctx = torch.cat([token, token], 1)
    attn, w = m.cross_attn(m.norm1(X), ctx, ctx, need_weights=True)
    # closed form: W_o (W_v z_L + b_v) + b_o
    Wv = m.cross_attn.in_proj_weight[2560:]; bv = m.cross_attn.in_proj_bias[2560:]
    closed = (token[:, 0] @ Wv.T + bv) @ m.cross_attn.out_proj.weight.T + m.cross_attn.out_proj.bias
    res["max_weight_deviation_from_0.5"] = float((w - 0.5).abs().max())
    res["max_token_to_token_difference"] = float((attn - attn[:, :1]).abs().max())
    res["max_difference_to_closed_form"] = float((attn - closed[:, None]).abs().max())
    attn2, _ = m.cross_attn(m.norm1(torch.randn(3, 16, 1280)), ctx, ctx)
    res["max_change_with_other_images"] = float((attn2 - attn).abs().max())
    res["output_scale"] = float(attn.abs().mean())
print(res)
dump("m3_fusion_check", res)
fig, ax = plt.subplots(figsize=(3.5, 2))
ax.bar(range(4), [res[k] for k in list(res)[:4]]); ax.set_yscale("log"); ax.set_xticks(range(4))
ax.set_xticklabels(["weights-0.5", "token diff", "vs closed form", "other images"], fontsize=6, rotation=20)
ax.set_title(f"Attention output scale {res['output_scale']:.2g}", fontsize=7)
fig.savefig(FIG / "m3_fusion_check.png", dpi=200, bbox_inches="tight")
