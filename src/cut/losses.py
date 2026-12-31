"""Loss functions for CUT: LSGAN, PatchNCE, and multi-layer / Identity NCE."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.cut.networks import CUTGenerator, PatchSampleF


class LSGANLoss(nn.Module):
    """Least-Squares GAN objective using MSE against scalar real/fake targets."""

    def __init__(self, target_real_label: float = 1.0, target_fake_label: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("real_label", torch.tensor(float(target_real_label)))
        self.register_buffer("fake_label", torch.tensor(float(target_fake_label)))
        self.criterion = nn.MSELoss()

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        label = self.real_label if target_is_real else self.fake_label
        target = label.to(device=prediction.device, dtype=prediction.dtype).expand_as(prediction)
        return self.criterion(prediction, target)


class PatchNCELoss(nn.Module):
    """InfoNCE contrastive loss over spatial patches within each image.

    Computes logits in float32 to prevent FP16 overflow when dividing by a
    small temperature (e.g. 0.07) under AMP.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)

    def forward(self, feat_q: torch.Tensor, feat_k: torch.Tensor, batch_size: int) -> torch.Tensor:
        if feat_q.shape != feat_k.shape:
            raise ValueError(f"Shape mismatch: feat_q={feat_q.shape}, feat_k={feat_k.shape}")
        if batch_size <= 0 or feat_q.shape[0] % batch_size != 0:
            raise ValueError(
                f"feat_q batch dimension ({feat_q.shape[0]}) is not divisible by batch_size ({batch_size})."
            )

        num_patches = feat_q.shape[0] // batch_size
        dim = feat_q.shape[1]

        # Cast to float32 for AMP stability and detach source keys per CUT paper.
        q = feat_q.float().reshape(batch_size, num_patches, dim)
        k = feat_k.detach().float().reshape(batch_size, num_patches, dim)

        # Positive logit: matched spatial patch (B, S, 1).
        l_pos = (q * k).sum(dim=-1, keepdim=True)

        # Negative logits: all other patches within the same image (B, S, S).
        l_neg = torch.bmm(q, k.transpose(1, 2))
        diagonal = torch.eye(num_patches, device=q.device, dtype=torch.bool).unsqueeze(0)
        l_neg = l_neg.masked_fill(diagonal, -1e4)

        logits = torch.cat([l_pos, l_neg], dim=-1) / self.temperature
        logits = logits.reshape(batch_size * num_patches, 1 + num_patches)
        targets = torch.zeros(logits.shape[0], device=q.device, dtype=torch.long)
        return F.cross_entropy(logits, targets)


def compute_multilayer_nce_loss(
    net_g: CUTGenerator,
    net_f: PatchSampleF,
    criterion_nce: PatchNCELoss,
    src_img: torch.Tensor,
    tgt_img: torch.Tensor,
    nce_layers: Sequence[str],
    num_patches: int = 256,
) -> torch.Tensor:
    """Compute mean PatchNCE (or Identity NCE) loss across named encoder blocks."""
    batch_size = src_img.shape[0]
    feat_k_maps = net_g.encode_features(src_img, layer_names=nce_layers)
    feat_q_maps = net_g.encode_features(tgt_img, layer_names=nce_layers)

    feat_k_pool, sample_ids = net_f(feat_k_maps, num_patches=num_patches, patch_ids=None)
    feat_q_pool, _ = net_f(feat_q_maps, num_patches=num_patches, patch_ids=sample_ids)

    total_nce = torch.zeros((), device=src_img.device, dtype=torch.float32)
    for f_q, f_k in zip(feat_q_pool, feat_k_pool):
        total_nce = total_nce + criterion_nce(f_q, f_k, batch_size=batch_size)
    return total_nce / len(nce_layers)
