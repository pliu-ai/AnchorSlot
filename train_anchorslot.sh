#!/usr/bin/env bash
# Main IEEE TMI training recipe for AnchorSlot + Group Head on CellMap (Dataset205).
#
# Paper defaults:
#   - Fold 0 / 5-fold CV (folds 3..7): global batch size 4 (e.g., 4 GPUs x BS=1 or 2 GPUs x BS=2),
#     3000 epochs, initial LR 1e-3, lambda_group=0.5, loss_protocol=paper_legacy.
#     The plan batch size is 2, so set NNUNET_STRUCTCOND_BATCH_SIZE=4 for this recipe.
#   - Specimen-disjoint Fold 8 (13 train / 4 test volumes): 1 GPU BS=2, 3000 epochs.
#
# Usage:
#   bash train_anchorslot.sh [DATASET_ID=205] [CONFIG=3d_lowres_large_patch] [FOLD=0]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ID="${1:-205}"
CONFIGURATION="${2:-3d_lowres_large_patch}"
FOLD="${3:-0}"
PLANS="${PLANS:-nnUNetPlans}"
TRAINER="${TRAINER:-nnUNetTrainerStructuredConditionalERDynamicGroupHead}"
NUM_GPUS="${NUM_GPUS:-1}"

: "${nnUNet_raw:?Set nnUNet_raw before training}"
: "${nnUNet_preprocessed:?Set nnUNet_preprocessed before training}"
: "${nnUNet_results:?Set nnUNet_results before training}"

export NNUNET_STRUCTCOND_LOSS_PROTOCOL="${NNUNET_STRUCTCOND_LOSS_PROTOCOL:-paper_legacy}"
export NNUNET_STRUCTCOND_LAMBDA_GROUP="${NNUNET_STRUCTCOND_LAMBDA_GROUP:-0.5}"
export NNUNET_STRUCTCOND_NUM_EPOCHS="${NNUNET_STRUCTCOND_NUM_EPOCHS:-3000}"
export NNUNET_STRUCTCOND_INITIAL_LR="${NNUNET_STRUCTCOND_INITIAL_LR:-0.001}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "[AnchorSlot] dataset=${DATASET_ID} configuration=${CONFIGURATION} fold=${FOLD}"
echo "[AnchorSlot] trainer=${TRAINER} plans=${PLANS} protocol=${NNUNET_STRUCTCOND_LOSS_PROTOCOL}"
echo "[AnchorSlot] epochs=${NNUNET_STRUCTCOND_NUM_EPOCHS} lr=${NNUNET_STRUCTCOND_INITIAL_LR} lambda_group=${NNUNET_STRUCTCOND_LAMBDA_GROUP}"

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  nnUNetv2_train "${DATASET_ID}" "${CONFIGURATION}" "${FOLD}" \
    -tr "${TRAINER}" -p "${PLANS}" -num_gpus "${NUM_GPUS}"
else
  nnUNetv2_train "${DATASET_ID}" "${CONFIGURATION}" "${FOLD}" \
    -tr "${TRAINER}" -p "${PLANS}"
fi
