from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter, median_filter, minimum_filter


@dataclass(frozen=True)
class AMFResult:
    initial: np.ndarray
    candidate_mask: np.ndarray
    endpoint_mask: np.ndarray
    resolved_window: np.ndarray


def detection_adaptive_median(
    noisy: np.ndarray,
    max_window: int,
    *,
    min_window: int = 3,
    boundary_mode: str = "reflect",
    endpoint_tolerance: float = 0.0,
) -> AMFResult:
    """仅在观测端点 0/1 上执行的检测型自适应中值滤波。

    candidate_mask 只标记被中值替换且数值确实改变的位置；initial 是优化初值。
    """
    y = np.asarray(noisy, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("noisy 必须为二维")
    if min_window < 3 or min_window % 2 == 0 or max_window < min_window or max_window % 2 == 0:
        raise ValueError("窗口必须为不小于 3 的奇数，且 max_window >= min_window")
    if endpoint_tolerance < 0:
        raise ValueError("endpoint_tolerance 不可为负")
    endpoint = (y <= endpoint_tolerance) | (y >= 1.0 - endpoint_tolerance)
    unresolved = endpoint.copy()
    out = y.copy()
    candidate = np.zeros_like(endpoint)
    resolved_window = np.zeros(y.shape, dtype=np.uint8)

    last_med = y
    for size in range(min_window, max_window + 1, 2):
        zmin = minimum_filter(y, size=size, mode=boundary_mode)
        zmed = median_filter(y, size=size, mode=boundary_mode)
        zmax = maximum_filter(y, size=size, mode=boundary_mode)
        last_med = zmed
        stage_a = (zmin < zmed) & (zmed < zmax)
        now = unresolved & stage_a
        if np.any(now):
            stage_b_keep = (zmin < y) & (y < zmax)
            replace = now & ~stage_b_keep
            changed = replace & (zmed != y)
            out[replace] = zmed[replace]
            candidate[changed] = True
            resolved_window[now] = size
            unresolved[now] = False
    if np.any(unresolved):
        changed = unresolved & (last_med != y)
        out[unresolved] = last_med[unresolved]
        candidate[changed] = True
        resolved_window[unresolved] = max_window
    return AMFResult(out, candidate, endpoint, resolved_window)
