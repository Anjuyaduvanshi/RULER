"""The RUL model on frozen ViT-H/14 tokens (Fig. 1 of the manuscript).

(b) load-conditioned fusion (the earlier configuration's cross-attention form; with one load token it adds a load-dependent vector to every
    image token, see fuse()) with a continuous load-dependent gate (the earlier configuration used a
    categorical load embedding), then inspection pooling (mean over the images)
(c) cycles-run block: log cycles run added to the inspection vector through a residual network (this inspection only)
(d) heads: RUL head (remaining cycles) and the earlier configuration's stage head (share of life left -> fraction of life used); these
    are all the model predicts (heads()). the earlier configuration's load classifier is part of the training loss only (training_heads())
Modules are created in a fixed order so that a seed gives the same initial weights in every run.
"""
import torch
import torch.nn.functional as F
from torch import nn

from config import EMBED_DIM, FUSION_HEADS, LAMBDA_HUBER, LAMBDA_LOAD_CLS, LAMBDA_MSE_AUX, LOAD_EMBED_DIM, LOAD_KN_LEVELS, REGRESSOR_HIDDEN, STAGE_BOUNDARIES


def zero_(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class RopeRUL(nn.Module):
    def __init__(self):
        super().__init__()
        # cycles-run block; residual, output layer starts at zero
        self.t_in = nn.Sequential(nn.LayerNorm(EMBED_DIM), nn.Linear(EMBED_DIM, 256))
        self.age_in = nn.Linear(1, 256)
        self.lag_bias = nn.Parameter(torch.zeros(1))  # bias on the inspection itself; has no effect, kept for identical weights
        self.t_attn = nn.MultiheadAttention(256, 4, batch_first=True)  # sees only the inspection itself
        self.t_norm = nn.LayerNorm(256)
        self.t_ffn = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
        self.t_out = zero_(nn.Linear(256, EMBED_DIM))
        # load-conditioned fusion: load token from the log load, load-dependent residual gate alpha(L)
        self.load_in = nn.Sequential(nn.Linear(1, LOAD_EMBED_DIM), nn.GELU())
        self.gate = zero_(nn.Linear(1, 1))
        self.proj = nn.Sequential(nn.Linear(LOAD_EMBED_DIM, EMBED_DIM), nn.LayerNorm(EMBED_DIM), nn.GELU())
        self.cross_attn = nn.MultiheadAttention(EMBED_DIM, FUSION_HEADS, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(EMBED_DIM), nn.LayerNorm(EMBED_DIM)
        self.ffn = nn.Sequential(nn.Linear(EMBED_DIM, EMBED_DIM * 2), nn.GELU(), nn.Linear(EMBED_DIM * 2, EMBED_DIM))
        # heads: stage head (share of life left), RUL head, load classifier (training only)
        self.regressor = nn.Sequential(nn.Linear(EMBED_DIM, REGRESSOR_HIDDEN), nn.GELU(), nn.Dropout(0.1), nn.Linear(REGRESSOR_HIDDEN, 1), nn.Sigmoid())
        self.rul_head = nn.Sequential(nn.Linear(EMBED_DIM, 128), nn.GELU(), nn.Linear(128, 1), nn.Sigmoid())
        self.load_classifier = nn.Sequential(nn.Linear(EMBED_DIM, 128), nn.GELU(), nn.Linear(128, len(LOAD_KN_LEVELS)))

    def fuse(self, visual, log_load):
        """visual: (images, 16, 1280) tokens. Returns one fused vector per image.

        Note: the key/value context is two copies of the single load token, so the attention weights are uniform and
        the attention output is W_o (W_v z_L + b_v) + b_o for every image token, independent of the tokens. The block
        therefore adds a load-dependent vector alpha(L) * a(L) to every token (a learned load bias, not a weighting of
        image regions); load-specific processing of the image tokens can arise only in the FFN that follows."""
        token = self.proj(self.load_in(log_load[:, None])).unsqueeze(1)
        alpha = torch.sigmoid(self.gate(log_load[:, None]))[:, :, None]
        context = torch.cat([token, token], dim=1)
        attn, _ = self.cross_attn(self.norm1(visual), context, context, need_weights=False)
        fused = visual + alpha * attn
        return (fused + self.ffn(self.norm2(fused))).mean(dim=1)

    def inspections(self, visual, log_load, mask):
        """visual: (stops, images, 16, 1280); mask: (stops, images). Returns one vector s_t per stop."""
        b, n = mask.shape
        feats = self.fuse(visual.flatten(0, 1), log_load.repeat_interleave(n)).view(b, n, -1)
        m = mask[:, :, None].float()
        return (feats * m).sum(1) / m.sum(1)

    def cycles_block(self, s, cycles):
        """s: (n, 1280) inspection vectors of one rope; cycles: (n,) standardised log cycles run. Attention may only
        look at the inspection itself, so each inspection is processed on its own."""
        n = s.shape[0]
        bias = torch.full((n, n), float("-inf"), device=s.device)
        bias.fill_diagonal_(0.0)
        bias = bias + torch.eye(n, device=s.device) * self.lag_bias[0]
        x = self.t_in(s) + self.age_in(cycles[:, None])
        h = x + self.t_attn(x[None], x[None], x[None], attn_mask=bias, need_weights=False)[0][0]
        h = h + self.t_ffn(self.t_norm(h))
        return s + self.t_out(h)

    def heads(self, s):
        """What the model predicts: remaining cycles / max and the share of life left."""
        return {"rem_norm": self.rul_head(s).squeeze(1), "rul_norm": self.regressor(s).squeeze(1)}

    def training_heads(self, s):
        """heads() plus the load-class logits that the earlier configuration's loss needs; used only for the training loss, never to predict.
        Computed in the same order as before, so a seed trains exactly as it did."""
        return {**self.heads(s), "load_logits": self.load_classifier(s)}


def boundary_weights(rul_norm, sigma: float = 0.05):
    w = torch.ones_like(rul_norm)
    for b in STAGE_BOUNDARIES:
        w = w * (0.5 + 0.5 * torch.clamp(torch.abs(rul_norm - b) / sigma, 0.0, 1.0))
    return w


def loss_fn(out, rul_norm, rem_norm, load_idx):
    """the earlier configuration's loss: RUL (MSE on remaining cycles / max), stage target (weighted Huber) and load class.
    out: model.training_heads(s)."""
    huber = (F.huber_loss(out["rul_norm"], rul_norm, delta=0.1, reduction="none") * boundary_weights(rul_norm)).mean()
    return LAMBDA_HUBER * huber + LAMBDA_MSE_AUX * F.mse_loss(out["rem_norm"], rem_norm) + LAMBDA_LOAD_CLS * F.cross_entropy(out["load_logits"], load_idx)
