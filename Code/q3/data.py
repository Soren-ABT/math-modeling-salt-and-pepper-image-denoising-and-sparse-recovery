"""数据生成与实例固化（指南 §5）。

主实验采用 b = A x_true + eps：
  A in R^{m x n},  AA^T = I_m,  eps ~ N(0, sigma^2 I_m)
  x_true 稀疏度 s0，取值 ±1，位置无放回。
λmax = ||A^T b||_inf，lam = lambda_ratio * λmax。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_F64 = np.float64


@dataclass(frozen=True)
class SparseInstance:
    A: np.ndarray
    b: np.ndarray
    x_true: np.ndarray
    support: np.ndarray
    noise: np.ndarray
    lambda_max: float
    lam: float
    seed: int
    n: int
    m: int
    sparsity: int
    sigma: float
    lambda_ratio: float
    orth_err: float


def generate_instance(
    seed: int,
    n: int = 4096,
    m: int = 1024,
    sparsity: int = 160,
    sigma: float = 0.01,
    lambda_ratio: float = 0.1,
    amplitude: float = 1.0,
    check_orth_tol: float = 1.0e-10,
) -> SparseInstance:
    rng = np.random.Generator(np.random.PCG64(seed))

    G = rng.standard_normal((n, m), dtype=np.float64)
    Q, R = np.linalg.qr(G, mode="reduced")

    # 固定 QR 的列符号，提高跨运行复现性（指南 §5.1）。
    signs = np.where(np.diag(R) >= 0.0, 1.0, -1.0)
    Q = Q * signs
    A = np.ascontiguousarray(Q.T, dtype=np.float64)

    support = np.sort(rng.choice(n, size=sparsity, replace=False))
    x_true = np.zeros(n, dtype=np.float64)
    vals = rng.choice(
        np.array([-amplitude, amplitude], dtype=np.float64), size=sparsity, replace=True
    )
    x_true[support] = vals

    noise = (sigma * rng.standard_normal(m)).astype(np.float64)
    b = A @ x_true + noise

    lambda_max = float(np.linalg.norm(A.T @ b, ord=np.inf))
    lam = lambda_ratio * lambda_max

    orth_err = float(np.linalg.norm(A @ A.T - np.eye(m), ord=np.inf))
    if orth_err > check_orth_tol:
        raise RuntimeError(f"AA^T orthogonality error too large: {orth_err:.3e}")

    return SparseInstance(
        A=A,
        b=b,
        x_true=x_true,
        support=support,
        noise=noise,
        lambda_max=lambda_max,
        lam=lam,
        seed=seed,
        n=n,
        m=m,
        sparsity=sparsity,
        sigma=sigma,
        lambda_ratio=lambda_ratio,
        orth_err=orth_err,
    )


def sanity_check(inst: SparseInstance, tol_orth: float = 1.1e-11) -> None:
    """指南 §5.3 数据合理性检查。"""
    assert inst.A.shape == (inst.m, inst.n)
    assert inst.b.shape == (inst.m,)
    assert inst.A.dtype == np.float64 and inst.b.dtype == np.float64
    assert np.count_nonzero(inst.x_true) == inst.sparsity
    assert set(np.unique(inst.x_true)).issubset({-1.0, 0.0, 1.0})
    assert np.allclose(inst.A @ inst.A.T, np.eye(inst.m), atol=tol_orth, rtol=tol_orth)
    assert np.isclose(inst.lam, inst.lambda_ratio * inst.lambda_max)
