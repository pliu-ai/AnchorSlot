"""Regression tests covering audit fixes (P1-01, P1-02, P1-04, P1-05, P1-07) and P2-04."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import setuptools
import torch

from nnunetv2.evaluation.cellmap_challenge import _load_hard_segmentation
from nnunetv2.training.nnUNetTrainer.variants.structured_conditional.inference_structured_conditional_er_dynamic import (
    reconstruct_original_labels_from_all_groups,
)
from nnunetv2.training.nnUNetTrainer.variants.structured_conditional.label_mapping_er_dynamic import (
    COND_SLOT_3_CHANNEL,
    NUM_DYNAMIC_GROUPS,
    NUM_OUTPUT_CHANNELS,
)
from nnunetv2.training.nnUNetTrainer.variants.structured_conditional.network_structured_conditional import (
    StructuredConditionalUNet,
)
from nnunetv2.training.nnUNetTrainer.variants.structured_conditional.structured_loss_er_dynamic import (
    StructuredConditionalLoss,
    StructuredLossConfig,
)
from nnunetv2.training.nnUNetTrainer.variants.structured_conditional.trainer_structured_conditional_er_dynamic_group_head import (
    IGNORE_INDEX,
    NUM_GROUP_HEAD_CLASSES,
    attach_group_head,
    build_group_lut,
    group_head_loss,
    group_targets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_tiny_anchorslot_with_gh() -> StructuredConditionalUNet:
    from dynamic_network_architectures.architectures.unet import PlainConvUNet

    backbone = PlainConvUNet(
        input_channels=1,
        n_stages=3,
        features_per_stage=[8, 16, 32],
        conv_op=torch.nn.Conv3d,
        kernel_sizes=[[3, 3, 3], [3, 3, 3], [3, 3, 3]],
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2]],
        n_conv_per_stage=[1, 1, 1],
        num_classes=NUM_OUTPUT_CHANNELS,
        n_conv_per_stage_decoder=[1, 1],
        conv_bias=True,
        norm_op=torch.nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )
    net = StructuredConditionalUNet(
        backbone=backbone,
        num_groups=NUM_DYNAMIC_GROUPS,
        num_output_channels=NUM_OUTPUT_CHANNELS,
        cond_dim=16,
    )
    net = attach_group_head(net)
    net.append_group_logits_to_main = True
    net.eval()
    return net


def test_p1_01_loss_protocol_split_and_inference_symmetry():
    torch.manual_seed(0)
    base_logits = torch.randn(2, NUM_OUTPUT_CHANNELS, 4, 4, 4)
    target = torch.randint(0, 6, (2, 1, 4, 4, 4))
    valid = torch.ones((2, 1, 4, 4, 4), dtype=torch.bool)
    # 2-slot group: slot 3 is inactive
    active_slots = torch.tensor([[True, True, False], [True, True, False]], dtype=torch.bool)

    l_legacy = StructuredConditionalLoss(StructuredLossConfig(loss_protocol="paper_legacy"))
    l_strict = StructuredConditionalLoss(StructuredLossConfig(loss_protocol="strict_masked"))

    x_leg = base_logits.clone().requires_grad_(True)
    loss_leg = l_legacy(x_leg, target, valid, active_slots)
    loss_leg.backward()

    x_str = base_logits.clone().requires_grad_(True)
    loss_str = l_strict(x_str, target, valid, active_slots)
    loss_str.backward()

    # strict_masked guarantees zero gradient on inactive slot 3; paper_legacy preserves frozen behavior
    assert float(x_str.grad[:, COND_SLOT_3_CHANNEL].abs().max()) == 0.0
    assert float(x_leg.grad[:, COND_SLOT_3_CHANNEL].abs().max()) > 0.0
    assert not torch.allclose(loss_leg.detach(), loss_str.detach())

    # Inference symmetry: strict_masked ignores arbitrary perturbations on inactive slot 3 (e.g. group 1)
    logits_a = {g: torch.randn(1, NUM_OUTPUT_CHANNELS, 3, 3, 3) for g in range(NUM_DYNAMIC_GROUPS)}
    logits_b = {g: t.clone() for g, t in logits_a.items()}
    logits_b[1][:, COND_SLOT_3_CHANNEL] += 50.0  # group 1 (golgi) has only 2 active slots

    _, scores_strict_a = reconstruct_original_labels_from_all_groups(logits_a, mask_inactive_slots=True)
    _, scores_strict_b = reconstruct_original_labels_from_all_groups(logits_b, mask_inactive_slots=True)
    assert torch.allclose(scores_strict_a, scores_strict_b, atol=0.0, rtol=0.0)

    _, scores_legacy_a = reconstruct_original_labels_from_all_groups(logits_a, mask_inactive_slots=False)
    _, scores_legacy_b = reconstruct_original_labels_from_all_groups(logits_b, mask_inactive_slots=False)
    assert not torch.allclose(scores_legacy_a, scores_legacy_b)


def test_p1_02_cached_encoder_preserves_group_head_exact_parity():
    torch.manual_seed(42)
    net = _build_tiny_anchorslot_with_gh()
    x = torch.randn(1, 1, 16, 16, 16)
    with torch.no_grad():
        skips = net.encode(x)
        for gid_val in (0, 1, 12):
            gid = torch.tensor([gid_val], dtype=torch.long)
            out_direct = net(x, gid)
            out_cached = net.decode_from_skips(skips, gid)
            assert out_direct.shape[1] == NUM_OUTPUT_CHANNELS + NUM_GROUP_HEAD_CLASSES == 27
            assert out_cached.shape == out_direct.shape
            assert float((out_direct - out_cached).abs().max()) == 0.0


def test_p2_04_group_head_lut_bounds_and_half_empty_valid():
    lut = build_group_lut()
    target = torch.full((1, 1, 4, 4, 4), 255, dtype=torch.long)
    valid = torch.zeros((1, 1, 4, 4, 4), dtype=torch.bool)
    coarse = group_targets(target, valid, lut)
    assert bool((coarse == IGNORE_INDEX).all())

    # Large half logits with zero valid voxels must produce finite 0.0 (not inf * 0 = NaN)
    logits = torch.full((1, NUM_GROUP_HEAD_CLASSES, 16, 16, 16), 100.0, dtype=torch.float16, requires_grad=True)
    target_big = torch.zeros((1, 1, 16, 16, 16), dtype=torch.long)
    valid_big = torch.zeros((1, 1, 16, 16, 16), dtype=torch.bool)
    loss = group_head_loss(logits, target_big, valid_big, lut)
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_p1_04_source_volume_paired_bootstrap_clusters_crops():
    spec = importlib.util.spec_from_file_location(
        "evaluate_cv5_consensus",
        REPO_ROOT / "nnunetv2" / "anchorslot" / "evaluate_cv5_consensus.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    # Two crops in the same source have exact opposite TP/FP deltas -> sum per source is identical,
    # so source-volume bootstrap must yield exact zero variance [0, 0].
    crops_a = {
        "crop1": {"ecs": {"tp": 80, "fp": 20, "fn": 0}, "mito": {"tp": 8, "fp": 2, "fn": 0, "hausdorff_norm_sum": 8.0, "n_hausdorff": 10}},
        "crop2": {"ecs": {"tp": 60, "fp": 40, "fn": 0}, "mito": {"tp": 6, "fp": 4, "fn": 0, "hausdorff_norm_sum": 6.0, "n_hausdorff": 10}},
        "crop3": {"ecs": {"tp": 70, "fp": 30, "fn": 0}, "mito": {"tp": 7, "fp": 3, "fn": 0, "hausdorff_norm_sum": 7.0, "n_hausdorff": 10}},
    }
    crops_b = {
        "crop1": {"ecs": {"tp": 60, "fp": 40, "fn": 0}, "mito": {"tp": 6, "fp": 4, "fn": 0, "hausdorff_norm_sum": 6.0, "n_hausdorff": 10}},
        "crop2": {"ecs": {"tp": 80, "fp": 20, "fn": 0}, "mito": {"tp": 8, "fp": 2, "fn": 0, "hausdorff_norm_sum": 8.0, "n_hausdorff": 10}},
        "crop3": {"ecs": {"tp": 70, "fp": 30, "fn": 0}, "mito": {"tp": 7, "fp": 3, "fn": 0, "hausdorff_norm_sum": 7.0, "n_hausdorff": 10}},
    }
    crop_to_source = {"crop1": "srcA", "crop2": "srcA", "crop3": "srcB"}
    res = mod.source_volume_paired_bootstrap(crops_a, crops_b, crop_to_source, num_draws=500, seed=7)
    assert res["overall"]["bootstrap_unit"] == "source_volume"
    assert res["overall"]["num_sources"] == 2
    assert res["overall"]["ci95"] == [0.0, 0.0]


def test_p1_05_packaging_discovers_all_subpackages():
    pkgs = set(setuptools.find_packages(where=str(REPO_ROOT), include=["nnunetv2*"]))
    for required in ("nnunetv2", "nnunetv2.training", "nnunetv2.inference", "nnunetv2.evaluation"):
        assert required in pkgs


def test_p1_07_nifti_spatial_grid_validation(tmp_path: Path):
    data = np.zeros((8, 8, 8), dtype=np.uint8)
    data[2:4, 2:4, 2:4] = 1

    good_affine = np.diag([-2.0, -2.0, 2.0, 1.0])
    good_path = tmp_path / "good_crop1.nii.gz"
    nib.save(nib.Nifti1Image(data, good_affine), str(good_path))
    seg = _load_hard_segmentation(
        good_path,
        (8, 8, 8),
        expected_voxel_size=(2.0, 2.0, 2.0),
        expected_translation=(0.0, 0.0, 0.0),
    )
    assert seg.shape == (8, 8, 8)

    # Wrong voxel spacing
    bad_vs_path = tmp_path / "bad_vs_crop1.nii.gz"
    nib.save(nib.Nifti1Image(data, np.diag([-4.0, -4.0, 4.0, 1.0])), str(bad_vs_path))
    with pytest.raises(ValueError, match="Voxel spacing mismatch"):
        _load_hard_segmentation(bad_vs_path, (8, 8, 8), expected_voxel_size=(2.0, 2.0, 2.0))

    # Non-axis-aligned (rotated/transposed) affine
    rot = np.array(
        [[0.0, 2.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    bad_rot_path = tmp_path / "bad_rot_crop1.nii.gz"
    nib.save(nib.Nifti1Image(data, rot), str(bad_rot_path))
    with pytest.raises(ValueError, match="Non-axis-aligned"):
        _load_hard_segmentation(bad_rot_path, (8, 8, 8), expected_voxel_size=(2.0, 2.0, 2.0))

    # Mismatched origin / translation
    bad_orig = good_affine.copy()
    bad_orig[:3, 3] = [10.0, 0.0, 0.0]
    bad_orig_path = tmp_path / "bad_orig_crop1.nii.gz"
    nib.save(nib.Nifti1Image(data, bad_orig), str(bad_orig_path))
    with pytest.raises(ValueError, match="Origin/translation mismatch"):
        _load_hard_segmentation(
            bad_orig_path,
            (8, 8, 8),
            expected_voxel_size=(2.0, 2.0, 2.0),
            expected_translation=(0.0, 0.0, 0.0),
        )
