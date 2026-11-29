"""Adaptive median filter used as an impulse detector and initializer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class AMFResult:
    filtered: np.ndarray
    candidate_mask: np.ndarray
    terminal_window: np.ndarray
    unresolved_at_max: np.ndarray


def adaptive_median_filter(
    image: np.ndarray,
    max_window: int,
    *,
    restrict_to_extremes: bool = True,
    boundary_mode: str = "reflect",
) -> AMFResult:
    """Vectorized Hwang-Haddad adaptive median filtering.

    For fixed-valued salt-and-pepper noise, only exact 0/1 pixels are eligible
    candidates by default.  Pixels changed by the filter form the detected set.
    """
    y = np.asarray(image, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if max_window < 3 or max_window % 2 == 0:
        raise ValueError("max_window must be an odd integer >= 3")
    if np.min(y) < 0.0 or np.max(y) > 1.0 or not np.all(np.isfinite(y)):
        raise ValueError("image values must be finite and lie in [0, 1]")

    eligible = ((y == 0.0) | (y == 1.0)) if restrict_to_extremes else np.ones_like(y, bool)
    unresolved = eligible.copy()
    filtered = y.copy()
    candidate = np.zeros_like(eligible)
    terminal = np.zeros(y.shape, dtype=np.uint8)
    last_median = y.copy()

    for size in range(3, max_window + 1, 2):
        z_min = ndimage.minimum_filter(y, size=size, mode=boundary_mode)
        z_max = ndimage.maximum_filter(y, size=size, mode=boundary_mode)
        z_med = ndimage.median_filter(y, size=size, mode=boundary_mode)
        last_median = z_med

        stage_a = (z_med > z_min) & (z_med < z_max)
        resolved = unresolved & stage_a
        stage_b = (y > z_min) & (y < z_max)
        replace = resolved & ~stage_b
        filtered[replace] = z_med[replace]
        candidate[replace] = filtered[replace] != y[replace]
        terminal[resolved] = size
        unresolved &= ~stage_a

    unresolved_at_max = unresolved.copy()
    filtered[unresolved] = last_median[unresolved]
    candidate[unresolved] = filtered[unresolved] != y[unresolved]
    terminal[unresolved] = max_window
    candidate &= eligible

    return AMFResult(
        filtered=filtered,
        candidate_mask=candidate,
        terminal_window=terminal,
        unresolved_at_max=unresolved_at_max,
    )
