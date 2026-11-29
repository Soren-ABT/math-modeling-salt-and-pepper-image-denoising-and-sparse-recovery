"""原 LASSO 的严格对偶证书、KKT 残差与四项间隙分解（指南 §7.3-7.4, §9）。

原始 P(x)=0.5||Ax-b||^2 + lam||x||_1
对偶 max_y -0.5||y||^2 - b^T y  s.t. ||A^T y||_inf <= lam
构造 y = r/s, s = max(1, ||A^T r||_inf/lam) → 严格可行。
四项分解：G = T1+T2+T3+T4，任何近似点均成立（见 §9）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHI = 0.5 * (1.0 + np.sqrt(5.0))  # golden ratio
PHI_M52 = float(PHI ** (-2.5))  # ~0.300283，max_{u in[0,1)} f(u)

_EPS = np.finfo(np.float64).eps


@dataclass(frozen=True)
class Certificate:
    primal: float
    dual: float
    gap: float
    gap_rel: float
    scale: float
    dual_feas_inf: float


def lasso_certificate(
    x: np.ndarray,
    r: np.ndarray,
    atr: np.ndarray,
    b: np.ndarray,
    lam: float,
    tiny: float = 1.0e-30,
    roundoff_factor: float = 100.0,
    dual_feas_rel_tol: float = 1.0e-12,
) -> Certificate:
    if lam <= 0.0:
        raise ValueError("The LASSO certificate requires lam > 0")

    primal = 0.5 * float(r @ r) + lam * float(np.abs(x).sum())
    inf_atr = float(np.linalg.norm(atr, ord=np.inf))
    scale = max(1.0, inf_atr / lam)
    y = r / scale
    dual = -0.5 * float(y @ y) - float(b @ y)
    gap = primal - dual

    # 只允许清除浮点舍入导致的极小负值，不能掩盖真实错误。
    roundoff = roundoff_factor * _EPS * max(1.0, abs(primal), abs(dual))
    if gap < -roundoff:
        raise FloatingPointError(f"Negative duality gap: {gap}")
    gap = max(gap, 0.0)

    dual_feas_inf = float(np.linalg.norm(atr / scale, ord=np.inf))
    if dual_feas_inf > lam * (1.0 + dual_feas_rel_tol):
        raise FloatingPointError("Constructed dual point is not feasible")

    return Certificate(
        primal=primal,
        dual=dual,
        gap=gap,
        gap_rel=gap / max(1.0, primal),
        scale=scale,
        dual_feas_inf=dual_feas_inf,
    )


def kkt_residual(x: np.ndarray, atr: np.ndarray, lam: float) -> tuple[float, float]:
    """近端 KKT 残差：x - S_lam(x - A^T(Ax-b))；||A||_2^2=1 时步长 1 合法。"""
    from .objectives import soft_threshold

    R = x - soft_threshold(x - atr, lam)
    abs_norm = float(np.linalg.norm(R))
    rel_norm = abs_norm / max(1.0, float(np.linalg.norm(x)))
    return abs_norm, rel_norm


@dataclass(frozen=True)
class GapDecomposition:
    B_struct: float
    T1: float
    T2: float
    T3: float
    T4: float
    reconstructed_gap: float
    identity_error: float
    identity_rel_error: float
    perturbation_ratio: float
    cache_error_inf: float


def gap_decomposition(
    x: np.ndarray,
    r: np.ndarray,
    atr: np.ndarray,
    h: np.ndarray,
    w: np.ndarray,
    lam: float,
    mu: float,
    certified_gap: float,
    tiny: float = 1.0e-30,
) -> GapDecomposition:
    """四项精确分解（指南 §9）。注意 w 必须等于 atr + lam*h（参数被核对）。"""
    inf_atr = float(np.linalg.norm(atr, ord=np.inf))
    s = max(1.0, inf_atr / lam)
    ax = np.abs(x)
    q = np.hypot(x, mu)
    coord = ax * (mu * mu) / (q * (q + ax))  # 稳定：|x| - x^2/q
    B_struct = lam * float(coord.sum())

    T1 = B_struct / s
    T2 = (1.0 - 1.0 / s) * lam * float(ax.sum())
    T3 = float(x @ w) / s
    rr = float(r @ r)
    T4 = 0.5 * rr * (1.0 - 1.0 / s) ** 2
    reconstructed = T1 + T2 + T3 + T4
    identity_error = reconstructed - certified_gap

    scale_err = max(1.0, abs(certified_gap), abs(T1), abs(T2), abs(T3), abs(T4), 1.0e-30)
    identity_rel_error = abs(identity_error) / scale_err

    perturb_num = abs(B_struct - T1) + abs(T2) + abs(T3) + T4
    perturbation_ratio = perturb_num / max(certified_gap, tiny)
    cache_error_inf = float(np.linalg.norm(w - (atr + lam * h), ord=np.inf))

    return GapDecomposition(
        B_struct=B_struct,
        T1=T1,
        T2=T2,
        T3=T3,
        T4=T4,
        reconstructed_gap=reconstructed,
        identity_error=identity_error,
        identity_rel_error=identity_rel_error,
        perturbation_ratio=perturbation_ratio,
        cache_error_inf=cache_error_inf,
    )


def bound_at_smooth_min(n: int, lam: float, mu: float) -> float:
    """精确光滑极小点处的先验上界 G <= n*lam*mu*phi^{-5/2}（仅诊断，非证书）。"""
    return n * lam * mu * PHI_M52
