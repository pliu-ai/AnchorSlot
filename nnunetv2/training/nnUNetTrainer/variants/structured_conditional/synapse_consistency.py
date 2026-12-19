"""Inactive-slot masking for the Synapse AnchorSlot loss and inference."""
from __future__ import annotations

import torch

from .inference_structured_conditional_synapse import reconstruct_original_labels_from_all_groups
from .label_mapping_synapse import (
    COND_SLOT_1_CHANNEL, COND_SLOT_3_CHANNEL, NUM_OUTPUT_CHANNELS, get_group_spec,
)
from .structured_loss_synapse import StructuredConditionalLoss


def active_slots_for_group(group_id: int, batch_size: int, device) -> torch.Tensor:
    slots = torch.arange(3, device=device) < get_group_spec(group_id).num_slots
    return slots.unsqueeze(0).expand(batch_size, -1)


def mask_inactive_slots(logits: torch.Tensor, active_slots: torch.Tensor) -> torch.Tensor:
    """Remove ALL inactive slots from competition, without mutating raw logits.

    Finite minimum rather than -inf keeps zero-loss/invalid-voxel paths finite.
    The loss evaluates FP16/BF16 inputs in FP32, preserving stable reductions.
    Background, anchors and 'other' always remain in the probability denominator.
    """
    if logits.ndim < 3 or logits.shape[1] != NUM_OUTPUT_CHANNELS:
        raise ValueError(f"Expected [B, {NUM_OUTPUT_CHANNELS}, ...], got {tuple(logits.shape)}")
    if not logits.is_floating_point():
        raise TypeError("logits must be floating point")
    if tuple(active_slots.shape) != (logits.shape[0], 3):
        raise ValueError("active_slots must have shape [B, 3]")
    active = torch.ones(logits.shape[:2], device=logits.device, dtype=torch.bool)
    active[:, COND_SLOT_1_CHANNEL:COND_SLOT_3_CHANNEL + 1] = active_slots.to(logits.device).bool()
    active = active.reshape(*active.shape, *([1] * (logits.ndim - 2)))
    return logits.masked_fill(~active, torch.finfo(logits.dtype).min)


def mask_group_logits(logits: torch.Tensor, group_id: int) -> torch.Tensor:
    return mask_inactive_slots(logits, active_slots_for_group(group_id, logits.shape[0], logits.device))


@torch.no_grad()
def reconstruct_consistent(logits_by_group, fixed_merge_mode="mean"):
    return reconstruct_original_labels_from_all_groups(
        {g: mask_group_logits(x, g) for g, x in logits_by_group.items()}, fixed_merge_mode
    )


class ConsistentSynapseLoss(StructuredConditionalLoss):
    """Identical component weights, with one mask before every loss component."""

    def _mask_unused_cond3_channel_for_ce(self, logits, active_conditional_slots):
        # All inactive slots have already been masked in forward. Do not replace
        # the mask by the legacy -1e4 constant for just the third slot.
        return logits

    def forward(self, logits, target, valid_mask, active_conditional_slots, return_components=False):
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        logits = mask_inactive_slots(logits, active_conditional_slots)
        return super().forward(logits, target, valid_mask, active_conditional_slots, return_components)
