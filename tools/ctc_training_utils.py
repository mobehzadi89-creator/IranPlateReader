"""Pure validation helpers for CTC training (no PyTorch dependency)."""
from __future__ import annotations


def minimum_ctc_timesteps(label: str) -> int:
    """Minimum CTC frames: one per character plus one between adjacent repeats."""
    if not isinstance(label, str) or not label:
        raise ValueError("CTC label must be a non-empty string")
    repeats = sum(left == right for left, right in zip(label, label[1:]))
    return len(label) + repeats


def validate_ctc_alignment(label: str, resized_width: int, downsample_factor: int = 4) -> int:
    """Return model time steps or reject a crop too narrow for its target."""
    if isinstance(resized_width, bool) or not isinstance(resized_width, int) or resized_width < 1:
        raise ValueError("resized_width must be a positive integer")
    if isinstance(downsample_factor, bool) or not isinstance(downsample_factor, int) or downsample_factor < 1:
        raise ValueError("downsample_factor must be a positive integer")
    time_steps = (resized_width + downsample_factor - 1) // downsample_factor
    required = minimum_ctc_timesteps(label)
    if time_steps < required:
        raise ValueError(
            f"crop is too narrow for CTC label {label!r}: "
            f"{time_steps} time steps available, {required} required"
        )
    return time_steps
