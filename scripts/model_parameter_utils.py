from __future__ import annotations

from typing import Any


def count_trainable_parameters(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters() if getattr(p, "requires_grad", False)))


def count_all_parameters(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters()))
