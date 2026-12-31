"""CUT (Contrastive Unpaired Translation) architectures.

Enforces Technical Constraint #3: the generator encoder is built from named
semantic blocks (``stem``, ``down1``, ``down2``, ``res_block_*``) inside an
``nn.ModuleDict`` so PatchNCE always extracts full block outputs rather than
fragile flat sequential indices.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Complete convolution block: ReflectionPad -> Conv -> InstanceNorm -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        padding = kernel_size // 2
        self.out_channels = out_channels
        self.block = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=True),
            nn.InstanceNorm2d(out_channels, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Complete stride-2 downsampling block: Conv3x3 -> InstanceNorm -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=True),
            nn.InstanceNorm2d(out_channels, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResnetBlock(nn.Module):
    """Complete residual block: Conv -> IN -> ReLU -> [Dropout] -> Conv -> IN + skip."""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.out_channels = channels
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=True),
            nn.InstanceNorm2d(channels, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend(
            [
                nn.ReflectionPad2d(1),
                nn.Conv2d(channels, channels, kernel_size=3, bias=True),
                nn.InstanceNorm2d(channels, affine=False, track_running_stats=False),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class UpBlock(nn.Module):
    """Artifact-free upsampling block compatible with dynamic-shape ONNX export."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, bias=True),
            nn.InstanceNorm2d(out_channels, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


VALID_NCE_BLOCK_TYPES: tuple[type[nn.Module], ...] = (ConvBlock, DownBlock, ResnetBlock)
DEFAULT_NCE_LAYERS: tuple[str, ...] = ("stem", "down1", "down2", "res_block_1", "res_block_4")


class CUTGenerator(nn.Module):
    """Fully-convolutional ResNet generator with named encoder blocks for PatchNCE.

    Has zero linear layers or fixed spatial dimensions: trains on 256x256 crops
    and runs full-frame inference directly at 640x360 (exact 16:9).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        ngf: int = 64,
        num_res_blocks: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_res_blocks < 1:
            raise ValueError(f"num_res_blocks must be >= 1, got {num_res_blocks}")
        self.num_res_blocks = int(num_res_blocks)
        self.ngf = int(ngf)

        encoder: dict[str, nn.Module] = {
            "stem": ConvBlock(in_channels, ngf, kernel_size=7),
            "down1": DownBlock(ngf, ngf * 2),
            "down2": DownBlock(ngf * 2, ngf * 4),
        }
        for idx in range(self.num_res_blocks):
            encoder[f"res_block_{idx}"] = ResnetBlock(ngf * 4, dropout=dropout)
        self.encoder_blocks = nn.ModuleDict(encoder)

        self.decoder_blocks = nn.ModuleDict(
            {
                "up1": UpBlock(ngf * 4, ngf * 2),
                "up2": UpBlock(ngf * 2, ngf),
                "head": nn.Sequential(
                    nn.ReflectionPad2d(3),
                    nn.Conv2d(ngf, out_channels, kernel_size=7, bias=True),
                    nn.Tanh(),
                ),
            }
        )

    def get_encoder_block(self, name: str) -> nn.Module:
        """Return a named encoder block or raise KeyError with valid names."""
        if name not in self.encoder_blocks:
            valid = list(self.encoder_blocks.keys())
            raise KeyError(f"Unknown encoder block '{name}'. Valid blocks: {valid}")
        return self.encoder_blocks[name]

    def get_feature_channels(self, layer_names: Sequence[str] = DEFAULT_NCE_LAYERS) -> list[int]:
        """Validate requested PatchNCE block names and return their output channel counts."""
        channels: list[int] = []
        for name in layer_names:
            module = self.get_encoder_block(name)
            if not isinstance(module, VALID_NCE_BLOCK_TYPES):
                raise TypeError(
                    f"PatchNCE layer '{name}' must be one of "
                    f"{[t.__name__ for t in VALID_NCE_BLOCK_TYPES]}, got {type(module).__name__}."
                )
            channels.append(int(module.out_channels))
        return channels

    def encode_features(
        self,
        x: torch.Tensor,
        layer_names: Sequence[str] = DEFAULT_NCE_LAYERS,
    ) -> list[torch.Tensor]:
        """Run encoder blocks and return full block outputs matching ``layer_names``."""
        # Validate names & block types up front.
        self.get_feature_channels(layer_names)
        wanted = set(layer_names)
        collected: dict[str, torch.Tensor] = {}

        h = x
        for name, block in self.encoder_blocks.items():
            h = block(h)
            if name in wanted:
                collected[name] = h
                if len(collected) == len(wanted):
                    break

        return [collected[name] for name in layer_names]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for block in self.encoder_blocks.values():
            h = block(h)
        for block in self.decoder_blocks.values():
            h = block(h)
        return h


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator outputting raw spatial logits for LSGAN."""

    def __init__(self, in_channels: int = 3, ndf: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")

        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers.extend(
                [
                    nn.Conv2d(
                        ndf * nf_mult_prev,
                        ndf * nf_mult,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        bias=True,
                    ),
                    nn.InstanceNorm2d(ndf * nf_mult, affine=False, track_running_stats=False),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        layers.extend(
            [
                nn.Conv2d(
                    ndf * nf_mult_prev,
                    ndf * nf_mult,
                    kernel_size=4,
                    stride=1,
                    padding=1,
                    bias=True,
                ),
                nn.InstanceNorm2d(ndf * nf_mult, affine=False, track_running_stats=False),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1),
            ]
        )
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class PatchSampleF(nn.Module):
    """2-layer MLP projector per PatchNCE layer mapping spatial patches to L2-normed vectors."""

    def __init__(self, in_channels_list: Sequence[int], feat_dim: int = 256) -> None:
        super().__init__()
        if not in_channels_list:
            raise ValueError("in_channels_list must be non-empty.")
        self.in_channels_list = [int(c) for c in in_channels_list]
        self.feat_dim = int(feat_dim)
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(ch, self.feat_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(self.feat_dim, self.feat_dim),
                )
                for ch in self.in_channels_list
            ]
        )

    def forward(
        self,
        feats: Sequence[torch.Tensor],
        num_patches: int = 256,
        patch_ids: Sequence[torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if len(feats) != len(self.mlps):
            raise ValueError(
                f"Expected {len(self.mlps)} feature maps, got {len(feats)}."
            )
        if patch_ids is not None and len(patch_ids) != len(feats):
            raise ValueError(
                f"Expected {len(feats)} patch_id tensors, got {len(patch_ids)}."
            )

        return_feats: list[torch.Tensor] = []
        return_ids: list[torch.Tensor] = []

        for idx, (feat, mlp) in enumerate(zip(feats, self.mlps)):
            batch_size, channels, height, width = feat.shape
            if channels != self.in_channels_list[idx]:
                raise ValueError(
                    f"Channel mismatch at PatchNCE layer {idx}: "
                    f"expected {self.in_channels_list[idx]}, got {channels}."
                )

            feat_flat = feat.permute(0, 2, 3, 1).reshape(batch_size, height * width, channels)
            n_spatial = height * width

            if patch_ids is None:
                k = min(num_patches, n_spatial)
                ids = torch.randperm(n_spatial, device=feat.device)[:k]
            else:
                ids = patch_ids[idx].to(device=feat.device, dtype=torch.long)

            sampled = feat_flat[:, ids, :].reshape(-1, channels)
            projected = mlp(sampled)
            normed = F.normalize(projected, p=2, dim=-1, eps=1e-7)

            return_feats.append(normed)
            return_ids.append(ids)

        return return_feats, return_ids


def init_weights(net: nn.Module, init_gain: float = 0.02) -> None:
    """Initialize Conv2d/Linear weights with N(0, init_gain) and zero biases."""

    def _init_func(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.normal_(m.weight.data, 0.0, init_gain)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)

    net.apply(_init_func)
