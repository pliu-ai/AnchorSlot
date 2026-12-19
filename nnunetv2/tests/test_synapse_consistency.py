from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from nnunetv2.training.nnUNetTrainer.variants.structured_conditional.label_mapping_synapse import (
    DYNAMIC_GROUP_SPECS, remap_original_to_structured,
)
from nnunetv2.training.nnUNetTrainer.variants.structured_conditional.synapse_consistency import (
    ConsistentSynapseLoss, mask_inactive_slots, reconstruct_consistent,
)


def test_masked_reconstruction_recovers_every_label():
    labels = torch.arange(14).reshape(1, 1, 1, 2, 7)
    logits = {}
    for g in range(len(DYNAMIC_GROUP_SPECS)):
        target, _, _ = remap_original_to_structured(labels, torch.tensor([g]))
        logits[g] = F.one_hot(target[:, 0].long(), 9).movedim(-1, 1).float() * 30
    _, scores = reconstruct_consistent(logits)
    assert torch.equal(scores.argmax(1, keepdim=True), labels)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_loss_is_finite_and_ignores_inactive_slots(dtype):
    torch.manual_seed(0)
    loss_fn = ConsistentSynapseLoss()
    for g, spec in enumerate(DYNAMIC_GROUP_SPECS):
        logits = torch.randn(2, 9, 2, 3, 4, dtype=dtype, requires_grad=True)
        ids = torch.full((2,), g, dtype=torch.long)
        target, valid, active = remap_original_to_structured(torch.randint(0, 14, (2, 1, 2, 3, 4)), ids)
        loss = loss_fn(logits, target, valid, active)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(logits.grad).all() and torch.count_nonzero(logits.grad) > 0
        assert torch.count_nonzero(logits.grad[:, 5 + spec.num_slots:8]) == 0


def test_mask_rejects_wrong_shapes():
    with pytest.raises(ValueError):
        mask_inactive_slots(torch.zeros(1, 8, 2, 2, 2), torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError):
        mask_inactive_slots(torch.zeros(2, 9, 2, 2, 2), torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(TypeError):
        mask_inactive_slots(torch.zeros(1, 9, 2, 2, 2, dtype=torch.long), torch.ones(1, 3, dtype=torch.bool))
