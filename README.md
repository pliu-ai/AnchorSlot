# AnchorSlot: Role-Structured Supervision for Pan-Organelle Segmentation in Volume EM

Official implementation for **"AnchorSlot: Role-Structured Supervision for Pan-Organelle Segmentation in Volume EM"** (Peng Liu, Jiancheng Yang, and Donglai Wei), built on nnU-Net v2.

AnchorSlot factorizes 31-class volume EM organelle segmentation into fixed cellular context channels and query-specific organelle slots conditioned by Feature-wise Linear Modulation (FiLM) at every decoder stage:
- **Background + 4 Fixed Context Anchors**: Always-supervised spatial landmarks (`ecs`, `pm`, `cyto`, `nucpl`).
- **$K=3$ Reusable Dynamic Organelle Slots**: Query-conditioned slots resolving membrane, lumen, and sub-compartment roles for each of the 13 organelle groups $g \in \{0, \dots, 12\}$ (only mitochondria use all 3 slots; the other 12 groups use 2 slots).
- **Explicit Non-Query Foreground (`other`)**: Absorbs foreground belonging to non-queried organelle groups inside the exclusive target map so non-queried structures are not pushed into background.
- **18-Class Coarse Group Head ($\lambda_{\mathrm{grp}} = 0.5$)**: Attached to the last conditioned decoder stage (predicting background, the 4 anchors, and the 13 organelle groups) and averaged across the 13 query passes at inference for geometric fusion (`Gmix0.5`) and two-stage consensus-veto reconstruction (`TS_w0.65_g0.15_veto`).

---

## Training & Loss Protocols

Two explicit inactive-slot protocols are supported via `NNUNET_STRUCTCOND_LOSS_PROTOCOL` (and persisted in checkpoints as `structured_conditional_loss_protocol`):
- **`paper_legacy` (default)**: Reproduces the frozen TMI checkpoints bit-for-bit. Masks inactive Slot 3 with `-1e4` in cross-entropy only; Soft Dice, conditional-focus, suppression, and inference/dump softmax operate over all 9 channels.
- **`strict_masked`**: Masks every inactive conditional slot prior to softmax consistently across CE, Soft Dice, conditional-focus, suppression, online validation, inference, and 63-channel probability dumps.

Note on label supervision: following Section IV-A of the manuscript, the AnchorSlot trainers supervise on the stored exclusive label map (without class-specific partial-annotation masking) using crop-level present/absent (80/20) query sampling and CE + Soft Dice + conditional-focus ($\lambda_{\mathrm{focus}}=0.25$) + suppression ($\lambda_{\mathrm{sup}}=0.1$) + group-head ($\lambda_{\mathrm{grp}}=0.5$) losses.

---

## Repository Structure

### 1. Core AnchorSlot Architecture & Trainers (`nnunetv2/training/nnUNetTrainer/variants/structured_conditional/`)
- [`network_structured_conditional.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/network_structured_conditional.py): `StructuredConditionalUNet` with FiLM query conditioning applied directly to the main decoder feature stream at every stage, plus `encode()` / `decode_from_skips()` for encoder caching.
- [`label_mapping_er_dynamic.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/label_mapping_er_dynamic.py): Role-structured partition (4 fixed anchors `ecs/pm/cyto/nucpl`, 13 dynamic query groups covering all 27 remaining labels, $K=3$ slots, `other` channel).
- [`dataloader_structured_conditional_er_dynamic.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/dataloader_structured_conditional_er_dynamic.py): 3D patch sampler with crop-level 80/20 present/absent query sampling.
- [`structured_loss_er_dynamic.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/structured_loss_er_dynamic.py): Masked CE + Soft Dice + conditional-focus + suppression loss supporting `paper_legacy` and `strict_masked` protocols.
- [`trainer_structured_conditional_er_dynamic.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/trainer_structured_conditional_er_dynamic.py): Base AnchorSlot trainer (`nnUNetTrainerStructuredConditionalERDynamic`).
- [`trainer_structured_conditional_er_dynamic_group_head.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/trainer_structured_conditional_er_dynamic_group_head.py): **Primary TMI trainer** (`nnUNetTrainerStructuredConditionalERDynamicGroupHead`, $\lambda_{\mathrm{grp}} = 0.5$) with Group-Head-aware `decode_from_skips()`.
- [`trainer_structured_conditional_er_dynamic_mednext.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/trainer_structured_conditional_er_dynamic_mednext.py) & [`network_structured_conditional_mednext.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/network_structured_conditional_mednext.py): AnchorSlot on MedNeXt-S/B/L backbones (requires the optional `nnunet_mednext` package).
- [`trainer_synapse_consistency.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/trainer_synapse_consistency.py): AnchorSlot on BTCV Synapse abdominal CT (`nnUNetTrainerSynapseMasked`; role partition in [`label_mapping_synapse.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/label_mapping_synapse.py), inactive-slot masking in [`synapse_consistency.py`](nnunetv2/training/nnUNetTrainer/variants/structured_conditional/synapse_consistency.py)).

### 2. Inference, Group-Head Probability Dump & Two-Stage Consensus Reconstruction (`nnunetv2/anchorslot/`)
- [`predict_structured_conditional.py`](nnunetv2/anchorslot/predict_structured_conditional.py): Sliding-window predictor supporting `--cache_encoder` (encodes each mirrored $160^3$ tile once, cutting compute by 26.8% and GPU network time by ~8% with Group-Head-aware cached decoding) and automatic checkpoint `--loss_protocol` detection.
- [`predict_dump_group_head.py`](nnunetv2/anchorslot/predict_dump_group_head.py) & [`merge_group_head.py`](nnunetv2/anchorslot/merge_group_head.py): Compact 63-channel float16 probability dump (enforcing 27-channel logits / 63-channel dumps for Group Head models) and geometric fusion (`Gmix0.5`).
- [`decode_consensus_v2.py`](nnunetv2/anchorslot/decode_consensus_v2.py): **Two-Stage Hierarchical Decoding** (`TS_w0.5`) and **Dual-Weight Hysteresis + Consensus Veto** (`TS_w0.65_g0.15`, `TS_w0.65_g0.15_veto`; 6-connected hysteresis/veto).
- [`evaluate_cv5_consensus.py`](nnunetv2/anchorslot/evaluate_cv5_consensus.py): Self-contained 5-fold cross-validation evaluator with **source-volume paired bootstrap** ($N=17$ volumes, 10,000 draws, fixed seed 20261008) using [`configs/cellmap/crop_to_source_219.json`](configs/cellmap/crop_to_source_219.json).

### 3. Official CellMap Export & Spatial Validation
- [`nnunetv2/evaluation/cellmap_challenge.py`](nnunetv2/evaluation/cellmap_challenge.py): Official CellMap Zarr-2 submission exporter and validator enforcing shape, integer label bounds (`0..31`), axis-aligned affine, voxel spacing, and origin consistency against the manifest prior to export.
- [`configs/cellmap/source_roi_audit_16crop.json`](configs/cellmap/source_roi_audit_16crop.json) & [`configs/cellmap/crop_to_source_219.json`](configs/cellmap/crop_to_source_219.json): Source-volume audit and crop-to-source mapping.

---

## Installation

```bash
conda env create -f environment.yml
conda activate anchorslot
pip install -e '.[cellmap]'
```

Standard wheel installation (`pip install '.[cellmap]'`) is also supported via `[tool.setuptools.packages.find]` in [`pyproject.toml`](pyproject.toml).

Configure nnU-Net environment variables:

```bash
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

---

## Paper Recipe: Training, Inference & Reconstruction

### 1. Train AnchorSlot + Group Head (Dataset205)
```bash
# Fold 0 or 5-fold CV (folds 3..7), global batch size 4 across 4 GPUs, 3000 epochs:
NNUNET_STRUCTCOND_BATCH_SIZE=4 NUM_GPUS=4 bash train_anchorslot.sh 205 3d_lowres_large_patch 0

# Specimen-disjoint Fold 8 (13 train / 4 test volumes, 1 GPU BS=2, 3000 epochs):
NUM_GPUS=1 bash train_anchorslot.sh 205 3d_lowres_large_patch 8
```

### 2. Run Encoder-Cached 13-Query Inference & 63-Channel Group-Head Dump
```bash
python -m nnunetv2.anchorslot.predict_dump_group_head /path/to/group_head_dump -- \
  -i "$nnUNet_raw/Dataset205_Dataset101_CellMap_model_high_res_truegeom/imagesTs" \
  -o /path/to/predictions \
  -m /path/to/model_folder \
  -f 0 -c 3d_lowres_large_patch \
  --group_id all --cache_encoder --loss_protocol auto
```

### 3. Run Geometric Fusion & Two-Stage Consensus-Veto Reconstruction
```bash
python -m nnunetv2.anchorslot.decode_consensus_v2 \
  --dump /path/to/group_head_dump \
  --model-folder /path/to/model_folder \
  --out-root /path/to/decoded_variants \
  --variants Gmix0.5 TS_w0.65_g0.15 TS_w0.65_g0.15_veto
```

### 4. Evaluate 5-Fold Cross-Validation with Source-Volume Paired Bootstrap
```bash
python -m nnunetv2.anchorslot.evaluate_cv5_consensus \
  --cv5-eval-dir /path/to/cv5/eval \
  --v2-eval-dir /path/to/step1_cv5_validation/eval \
  --out-json /path/to/cv5_source_bootstrap.json
```

### 5. Official CellMap Zarr-2 Export & Validation
```bash
anchorslot_export_cellmap_submission \
  --predictions /path/to/decoded_predictions \
  --manifest /path/to/test_crop_manifest.csv \
  --output /path/to/submission.zarr

anchorslot_validate_cellmap_submission \
  --submission /path/to/submission.zarr \
  --manifest /path/to/test_crop_manifest.csv
```

---

## Running Unit & Regression Tests

All unit tests run on CPU without requiring CellMap image volumes:

```bash
pytest -q nnunetv2/tests/test_anchorslot_group_head.py \
          nnunetv2/tests/test_cached_encoder_inference.py \
          nnunetv2/tests/test_p1_audit_regressions.py \
          nnunetv2/tests/test_structured_conditional_text_conditioning.py \
          nnunetv2/tests/test_synapse_consistency.py \
          nnunetv2/tests/test_cellmap_challenge_submission.py \
          nnunetv2/tests/test_cellmap_pipeline.py \
          nnunetv2/tests/test_decode_consensus_v2.py
```

---

## Citation & License

This repository is distributed under the Apache-2.0 License (see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). If you use AnchorSlot in your research, please cite our paper and nnU-Net (see [`CITATION.cff`](CITATION.cff)).
