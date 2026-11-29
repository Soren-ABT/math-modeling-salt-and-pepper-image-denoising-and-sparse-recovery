from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

NAMES = ("charbonnier", "power", "logcosh", "fair", "huber")
ALIASES = {
    "c": "charbonnier",
    "charb": "charbonnier",
    "charbonnier": "charbonnier",
    "p": "power",
    "power": "power",
    "lp": "power",
    "l": "logcosh",
    "log-cosh": "logcosh",
    "logcosh": "logcosh",
    "f": "fair",
    "fair": "fair",
    "h": "huber",
    "huber": "huber",
}


def _canonical_name(name: str) -> str:
    try:
        return ALIASES[name.strip().lower()]
    except KeyError as exc:
        raise ValueError(f"未知势函数 {name!r}；可选：{', '.join(NAMES)}") from exc


@dataclass(frozen=True)
class Potential:
    """保边势函数及其一阶导（影响函数）。

    epsilon 只用于 Power 的可选光滑敏感性路径；主实验应保持 epsilon=0。
    """

    name: str
    tau: float = 16.0 / 255.0
    p: float = 1.3
    epsilon: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _canonical_name(self.name))
        if not np.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau 必须为有限正数")
        if self.name == "power" and not (1.0 < self.p <= 2.0):
            raise ValueError("Power 指数必须满足 1 < p <= 2")
        if self.epsilon < 0 or not np.isfinite(self.epsilon):
            raise ValueError("epsilon 必须为有限非负数")
        if self.epsilon > 0 and self.name != "power":
            raise ValueError("epsilon 光滑仅适用于 Power")

    def value(self, t: np.ndarray | float) -> np.ndarray:
        x = np.asarray(t, dtype=np.float64)
        a = np.abs(x)
        tau = self.tau
        if self.name == "charbonnier":
            # 有理化写法避免 |t| << tau 时的消减误差。
            return np.square(x) / (np.hypot(x, tau) + tau)
        if self.name == "logcosh":
            q = x / tau
            aq = np.abs(q)
            logcosh = aq + np.log1p(np.exp(-2.0 * aq)) - np.log(2.0)
            return tau * logcosh
        if self.name == "fair":
            return a - tau * np.log1p(a / tau)
        if self.name == "huber":
            return np.where(a <= tau, np.square(x) / (2.0 * tau), a - tau / 2.0)
        scale = self.p * tau ** (self.p - 1.0)
        if self.epsilon > 0:
            return (
                (np.square(x) + self.epsilon**2) ** (self.p / 2.0) - self.epsilon**self.p
            ) / scale
        return np.power(a, self.p) / scale

    def influence(self, t: np.ndarray | float) -> np.ndarray:
        x = np.asarray(t, dtype=np.float64)
        a = np.abs(x)
        tau = self.tau
        if self.name == "charbonnier":
            return x / np.hypot(x, tau)
        if self.name == "logcosh":
            return np.tanh(x / tau)
        if self.name == "fair":
            return x / (tau + a)
        if self.name == "huber":
            return np.where(a <= tau, x / tau, np.sign(x))
        if self.epsilon > 0:
            return (
                x * (np.square(x) + self.epsilon**2) ** (self.p / 2.0 - 1.0) / tau ** (self.p - 1.0)
            )
        # 该表达式在 t=0 时自然给 0，避免 0**负数。
        return np.sign(x) * np.power(a / tau, self.p - 1.0)

    def diffusion_weight(self, t: np.ndarray | float) -> np.ndarray:
        """w(t)=psi(t)/t；t=0 取连续极限（Power p<2 时为 +inf）。"""
        x = np.asarray(t, dtype=np.float64)
        psi = self.influence(x)
        out = np.empty_like(x)
        nz = x != 0
        out[nz] = psi[nz] / x[nz]
        if self.name in {"charbonnier", "logcosh", "fair", "huber"}:
            out[~nz] = 1.0 / self.tau
        elif self.p == 2.0:
            out[~nz] = 1.0 / self.tau
        elif self.epsilon > 0:
            out[~nz] = self.epsilon ** (self.p - 2.0) / self.tau ** (self.p - 1.0)
        else:
            out[~nz] = np.inf
        return out

    @property
    def convex(self) -> bool:
        return True

    @property
    def power_smoothing_uniform_error(self) -> float:
        if self.name != "power" or self.epsilon <= 0:
            return 0.0
        return self.epsilon**self.p / (self.p * self.tau ** (self.p - 1.0))

    def as_dict(self) -> Dict[str, float | str]:
        return {
            "name": self.name,
            "tau": float(self.tau),
            "p": float(self.p),
            "epsilon": float(self.epsilon),
        }
