"""AnchorSlot (structured conditional) nnU-Net trainer components."""

from .trainer_structured_conditional_er_dynamic import nnUNetTrainerStructuredConditionalERDynamic
from .trainer_structured_conditional_er_dynamic_group_head import (
    nnUNetTrainerStructuredConditionalERDynamicGroupHead,
)

try:
    from .trainer_structured_conditional_er_dynamic_mednext import (
        nnUNetTrainerStructuredConditionalERDynamicMedNeXt,
    )
except ImportError:
    nnUNetTrainerStructuredConditionalERDynamicMedNeXt = None

__all__ = [
    "nnUNetTrainerStructuredConditionalERDynamic",
    "nnUNetTrainerStructuredConditionalERDynamicGroupHead",
]

if nnUNetTrainerStructuredConditionalERDynamicMedNeXt is not None:
    __all__.append("nnUNetTrainerStructuredConditionalERDynamicMedNeXt")
