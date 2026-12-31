"""Tests for J2: CUT named PatchNCE blocks, fully-conv shapes, losses, datasets, and training."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest
import torch
import torch.nn as nn

from src.cut.losses import LSGANLoss, PatchNCELoss, compute_multilayer_nce_loss
from src.cut.networks import (
    CUTGenerator,
    ConvBlock,
    DEFAULT_NCE_LAYERS,
    DownBlock,
    PatchGANDiscriminator,
    PatchSampleF,
    ResnetBlock,
    VALID_NCE_BLOCK_TYPES,
)
from src.cut.train_cut import create_synthetic_sanity_dataset, train_cut
from src.data.dataset import DayInferenceDataset, UnpairedDayNightDataset
from src.data.prepare_bdd100k import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

FORBIDDEN_ISOLATED_TYPES = (nn.InstanceNorm2d, nn.ReLU, nn.ReflectionPad2d, nn.Conv2d, nn.Dropout)


@pytest.mark.parametrize("num_res_blocks", [6, 9])
def test_nce_layers_are_complete_semantic_blocks(num_res_blocks: int) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    nce_layers = cfg["cut"]["nce_layers"]
    net_g = CUTGenerator(ngf=cfg["cut"]["ngf"], num_res_blocks=num_res_blocks)

    # Zero linear layers anywhere in the generator (strictly fully-convolutional).
    assert not any(isinstance(m, nn.Linear) for m in net_g.modules())

    for layer_name in nce_layers:
        block = net_g.get_encoder_block(layer_name)
        assert isinstance(block, VALID_NCE_BLOCK_TYPES), (
            f"Layer '{layer_name}' must be a complete block "
            f"({[t.__name__ for t in VALID_NCE_BLOCK_TYPES]}), got {type(block).__name__}"
        )
        assert not isinstance(block, FORBIDDEN_ISOLATED_TYPES)

    # Ensure ResNet block types map as expected and invalid names fail loudly.
    assert isinstance(net_g.get_encoder_block("stem"), ConvBlock)
    assert isinstance(net_g.get_encoder_block("down1"), DownBlock)
    assert isinstance(net_g.get_encoder_block("res_block_0"), ResnetBlock)
    with pytest.raises(KeyError, match="Unknown encoder block"):
        net_g.get_encoder_block("nonexistent_layer")


def test_nce_channels_match_patch_sample_f() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    nce_layers = cfg["cut"]["nce_layers"]
    feat_dim = cfg["cut"]["nce_feat_dim"]
    num_patches = 64

    net_g = CUTGenerator(ngf=cfg["cut"]["ngf"], num_res_blocks=cfg["cut"]["num_res_blocks"])
    channels_list = net_g.get_feature_channels(nce_layers)
    net_f = PatchSampleF(in_channels_list=channels_list, feat_dim=feat_dim)

    x = torch.randn(2, 3, 256, 256)
    feats = net_g.encode_features(x, layer_names=nce_layers)
    assert len(feats) == len(nce_layers) == len(net_f.mlps)

    for feat, expected_ch, mlp in zip(feats, channels_list, net_f.mlps):
        assert feat.shape[1] == expected_ch
        assert isinstance(mlp[0], nn.Linear)
        assert mlp[0].in_features == expected_ch
        assert mlp[-1].out_features == feat_dim

    proj_feats, patch_ids = net_f(feats, num_patches=num_patches)
    assert len(proj_feats) == len(nce_layers)
    assert len(patch_ids) == len(nce_layers)
    for pf in proj_feats:
        assert pf.shape == (2 * num_patches, feat_dim)
        norms = pf.norm(p=2, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    # Reusing patch_ids yields identical sampling count and finite vectors.
    proj_feats_2, _ = net_f(feats, num_patches=num_patches, patch_ids=patch_ids)
    for pf1, pf2 in zip(proj_feats, proj_feats_2):
        assert torch.allclose(pf1, pf2, atol=1e-6)


@pytest.mark.parametrize("num_res_blocks", [6, 9])
def test_cut_generator_fully_conv_256_and_640x360(num_res_blocks: int) -> None:
    net_g = CUTGenerator(ngf=32, num_res_blocks=num_res_blocks).eval()
    with torch.no_grad():
        for shape in ((2, 3, 256, 256), (2, 3, 360, 640)):
            x = torch.randn(*shape)
            y = net_g(x)
            assert y.shape == shape
            assert torch.isfinite(y).all()
            assert y.min().item() >= -1.0 and y.max().item() <= 1.0


def test_patchgan_and_cut_losses_backward() -> None:
    net_g = CUTGenerator(ngf=16, num_res_blocks=6)
    net_d = PatchGANDiscriminator(ndf=16)
    channels = net_g.get_feature_channels(DEFAULT_NCE_LAYERS)
    net_f = PatchSampleF(in_channels_list=channels, feat_dim=64)

    criterion_gan = LSGANLoss()
    criterion_nce = PatchNCELoss(temperature=0.07)

    real_day = torch.randn(2, 3, 128, 128)
    real_night = torch.randn(2, 3, 128, 128)
    fake_night = net_g(real_day)

    pred_real = net_d(real_night)
    pred_fake = net_d(fake_night)
    assert pred_real.ndim == 4 and pred_real.shape[1] == 1
    assert pred_fake.shape == pred_real.shape

    loss_gan = criterion_gan(pred_fake, True)
    loss_nce = compute_multilayer_nce_loss(
        net_g=net_g,
        net_f=net_f,
        criterion_nce=criterion_nce,
        src_img=real_day,
        tgt_img=fake_night,
        nce_layers=DEFAULT_NCE_LAYERS,
        num_patches=32,
    )
    loss_total = loss_gan + loss_nce
    assert torch.isfinite(loss_total).item()

    loss_total.backward()
    g_grad_norm = sum(p.grad.abs().sum().item() for p in net_g.parameters() if p.grad is not None)
    f_grad_norm = sum(p.grad.abs().sum().item() for p in net_f.parameters() if p.grad is not None)
    assert g_grad_norm > 0.0
    assert f_grad_norm > 0.0


def test_unpaired_and_inference_datasets(tmp_path: Path) -> None:
    day_dir, night_dir = create_synthetic_sanity_dataset(tmp_path / "synth", num_images=3, width=640, height=360)

    train_ds = UnpairedDayNightDataset(day_dir, night_dir, crop_size=256, horizontal_flip=True, seed=7)
    assert len(train_ds) == 3
    sample = train_ds[0]
    assert sample["day"].shape == (3, 256, 256)
    assert sample["night"].shape == (3, 256, 256)
    assert -1.0 <= sample["day"].min().item() and sample["day"].max().item() <= 1.0
    assert -1.0 <= sample["night"].min().item() and sample["night"].max().item() <= 1.0

    infer_ds = DayInferenceDataset(day_dir, target_width=640, target_height=360)
    assert len(infer_ds) == 3
    infer_sample = infer_ds[0]
    assert infer_sample["image"].shape == (3, 360, 640)
    assert infer_sample["image_id"].startswith("synth_day_")


def test_train_cut_overfit_sanity_smoke(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    # Keep unit test lightweight on CPU while preserving real named NCE blocks.
    cfg["cut"]["ngf"] = 16
    cfg["cut"]["ndf"] = 16
    cfg["cut"]["nce_feat_dim"] = 64
    cfg["cut"]["nce_num_patches"] = 32

    day_dir, night_dir = create_synthetic_sanity_dataset(tmp_path / "synth", num_images=4, width=640, height=360)
    out_dir = tmp_path / "cut_out"

    summary = train_cut(
        config=cfg,
        day_dir=day_dir,
        night_dir=night_dir,
        output_dir=out_dir,
        epochs_override=2,
        batch_size_override=2,
        num_workers=0,
        save_every=2,
        use_amp=False,
        device_str="cpu",
        show_progress=False,
    )

    assert len(summary["history"]) == 2
    assert Path(summary["latest_checkpoint"]).is_file()
    grid_path = Path(summary["last_grid"])
    assert grid_path.is_file()
    with Image.open(grid_path) as im:
        # 2 rows (day / fake_night) of 640x360 tiles (plus small torchvision padding)
        assert im.height > 700 and im.width > 640
