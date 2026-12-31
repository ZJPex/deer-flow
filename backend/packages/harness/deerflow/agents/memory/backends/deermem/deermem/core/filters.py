"""Shared pre-limit fact filters for canonical and indexed retrieval."""

import math
from typing import Any


def validate_min_confidence(value: float | None) -> None:
    if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("min_confidence must be finite and between 0 and 1")


def matches_filters(fact: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    for key, value in (filters or {}).items():
        if key == "min_confidence":
            if value is None:
                continue
            try:
                confidence = float(fact["confidence"])
            except (KeyError, TypeError, ValueError):
                return False
            if not math.isfinite(confidence) or confidence < value:
                return False
        elif key not in fact or fact[key] != value:
            return False
    return True
