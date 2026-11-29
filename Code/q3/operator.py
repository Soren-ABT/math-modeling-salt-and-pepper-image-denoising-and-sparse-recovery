"""线性算子封装与矩阵乘计数（指南 §6）。

不得显式形成 A^T A。A 保存为 C-contiguous float64；
每次 A@x 与 A^T@y 分别计数，避免所有算法在多算一次乘积上作弊。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MatvecCounter:
    A_calls: int = 0
    AT_calls: int = 0


class DenseOperator:
    def __init__(self, A: np.ndarray):
        self.A = np.asarray(A, dtype=np.float64, order="C")
        self.m, self.n = self.A.shape
        self.counter = MatvecCounter()

    def matvec(self, x: np.ndarray) -> np.ndarray:
        self.counter.A_calls += 1
        return self.A @ x

    def rmatvec(self, y: np.ndarray) -> np.ndarray:
        self.counter.AT_calls += 1
        return self.A.T @ y

    @property
    def pair_equivalents(self) -> float:
        return 0.5 * (self.counter.A_calls + self.counter.AT_calls)

    @property
    def macs(self) -> int:
        return (self.counter.A_calls + self.counter.AT_calls) * self.m * self.n

    def snapshot(self) -> dict:
        return {
            "A_calls": self.counter.A_calls,
            "AT_calls": self.counter.AT_calls,
            "pair_equivalents": self.pair_equivalents,
            "macs": self.macs,
        }

    def reset(self) -> None:
        self.counter = MatvecCounter()

    def copy_counters(self) -> dict:
        return {"A": self.counter.A_calls, "AT": self.counter.AT_calls}

    def restore_counters(self, snap: dict) -> None:
        self.counter.A_calls = int(snap["A"])
        self.counter.AT_calls = int(snap["AT"])
