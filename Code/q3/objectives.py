"""原目标与光滑目标（指南 §7.1-7.2, §8）。

平方根光滑：rho_mu(t)=sqrt(t^2+mu^2)-mu，稳定公式 rho = x^2/(q+mu)。
Huber（仅消融）：psi_mu(t)，mu 由调用方按证书预算匹配口径换算。
所有主实验用 float64；梯度/值/残差缓存必须来自同一个 x。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .operator import DenseOperator


def soft_threshold(z: np.ndarray, tau: float) -> np.ndarray:
    if tau < 0.0:
        raise ValueError("tau must be nonnegative")
    return np.sign(z) * np.maximum(np.abs(z) - tau, 0.0)


def lasso_objective_from_residual(x: np.ndarray, r: np.ndarray, lam: float) -> float:
    return 0.5 * float(r @ r) + lam * float(np.abs(x).sum())


@dataclass(frozen=True)
class SmoothEval:
    value: float
    grad: np.ndarray
    residual: np.ndarray
    atr: np.ndarray
    h: np.ndarray  # 罚函数导数（逐坐标），grad = atr + lam*h


def _finish(
    value: float, grad: np.ndarray, r: np.ndarray, atr: np.ndarray, h: np.ndarray
) -> SmoothEval:
    if not (
        np.isfinite(value)
        and np.all(np.isfinite(grad))
        and np.all(np.isfinite(atr))
        and np.all(np.isfinite(h))
    ):
        raise FloatingPointError("Non-finite smooth evaluation")
    return SmoothEval(float(value), grad, r, atr, h)


def eval_sqrt_smooth(
    op: DenseOperator,
    x: np.ndarray,
    b: np.ndarray,
    lam: float,
    mu: float,
    residual: Optional[np.ndarray] = None,
    atr: Optional[np.ndarray] = None,
) -> SmoothEval:
    if mu <= 0.0:
        raise ValueError("mu must be positive")
    if residual is None:
        r = op.matvec(x) - b
    else:
        r = residual
    if atr is None:
        atr = op.rmatvec(r)
    q = np.hypot(x, mu)
    rho = (x * x) / (q + mu)
    h = x / q
    value = 0.5 * float(r @ r) + lam * float(rho.sum())
    grad = atr + lam * h
    return _finish(value, grad, r, atr, h)


def eval_huber_smooth(
    op: DenseOperator,
    x: np.ndarray,
    b: np.ndarray,
    lam: float,
    mu: float,
    residual: Optional[np.ndarray] = None,
    atr: Optional[np.ndarray] = None,
) -> SmoothEval:
    """Huber 光滑（指南 §8.3）：psi_mu(t)；仅用于消融。"""
    if mu <= 0.0:
        raise ValueError("mu must be positive")
    if residual is None:
        r = op.matvec(x) - b
    else:
        r = residual
    if atr is None:
        atr = op.rmatvec(r)
    ax = np.abs(x)
    inside = ax <= mu
    val = np.where(inside, 0.5 * x * x / mu, ax - 0.5 * mu)
    h = np.where(inside, x / mu, np.sign(x))
    value = 0.5 * float(r @ r) + lam * float(val.sum())
    grad = atr + lam * h
    return _finish(value, grad, r, atr, h)


def smooth_eval(
    op: DenseOperator,
    x: np.ndarray,
    b: np.ndarray,
    lam: float,
    mu: float,
    residual: Optional[np.ndarray] = None,
    atr: Optional[np.ndarray] = None,
    kind: str = "sqrt",
) -> SmoothEval:
    if kind == "sqrt":
        return eval_sqrt_smooth(op, x, b, lam, mu, residual, atr)
    if kind == "huber":
        return eval_huber_smooth(op, x, b, lam, mu, residual, atr)
    raise ValueError(f"unknown smoothing kind: {kind}")


def sqrt_hess_vec(
    op: DenseOperator,
    x: np.ndarray,
    v: np.ndarray,
    lam: float,
    mu: float,
) -> np.ndarray:
    """Hv = A^T(A v) + diag(lam*mu^2/(x^2+mu^2)^{3/2}) * v（诊断/参考用）。"""
    if mu <= 0.0:
        raise ValueError("mu must be positive")
    q = np.hypot(x, mu)
    diag = lam * (mu * mu) / (q * q * q)
    return op.rmatvec(op.matvec(v)) + diag * v
