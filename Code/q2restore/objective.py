from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .graph import CandidateGraph
from .potentials import Potential


def rho_mu(t: np.ndarray, mu: float) -> np.ndarray:
    """sqrt(t^2+mu^2)-mu 的稳定写法。"""
    t = np.asarray(t, dtype=np.float64)
    return np.square(t) / (np.hypot(t, mu) + mu)


@dataclass
class RestorationObjective:
    graph: CandidateGraph
    observed_variables: np.ndarray
    potential: Potential
    lam: float
    mu: float

    def __post_init__(self) -> None:
        self.observed_variables = np.asarray(self.observed_variables, dtype=np.float64)
        if self.observed_variables.shape != (self.graph.n_variables,):
            raise ValueError("observed_variables 与候选变量数不一致")
        if self.lam < 0 or self.mu <= 0:
            raise ValueError("要求 lambda >= 0 且 mu > 0")

    @property
    def n_variables(self) -> int:
        return self.graph.n_variables

    def value(self, z: np.ndarray) -> float:
        d = self.graph.differences(z)
        reg = float(np.sum(self.potential.value(d)))
        if self.lam == 0:
            return reg
        residual = np.asarray(z) - self.observed_variables
        return reg + self.lam * float(np.sum(rho_mu(residual, self.mu)))

    def value_grad(self, z: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.asarray(z, dtype=np.float64)
        d = self.graph.differences(z)
        reg_values = self.potential.value(d)
        g = self.graph.adjoint(self.potential.influence(d))
        f = float(np.sum(reg_values))
        if self.lam > 0:
            residual = z - self.observed_variables
            f += self.lam * float(np.sum(rho_mu(residual, self.mu)))
            g = g + self.lam * residual / np.hypot(residual, self.mu)
        return f, g

    def exact_value(self, z: np.ndarray) -> float:
        """原始目标：数据项用 |.|，Power 若被 epsilon 光滑则还原精确 Power。"""
        d = self.graph.differences(z)
        pot = self.potential
        if pot.name == "power" and pot.epsilon > 0:
            pot = Potential("power", tau=pot.tau, p=pot.p, epsilon=0.0)
        reg = float(np.sum(pot.value(d)))
        data = self.lam * float(np.sum(np.abs(np.asarray(z) - self.observed_variables)))
        return reg + data

    @staticmethod
    def fw_gap(z: np.ndarray, gradient: np.ndarray) -> float:
        z = np.asarray(z, dtype=np.float64)
        g = np.asarray(gradient, dtype=np.float64)
        positive = g > 0
        negative = g < 0
        return float(
            np.sum(g[positive] * z[positive]) + np.sum((-g[negative]) * (1.0 - z[negative]))
        )

    def certificate(self, z: np.ndarray, gradient: np.ndarray | None = None) -> Dict[str, float]:
        if gradient is None:
            smooth_value, gradient = self.value_grad(z)
        else:
            smooth_value = self.value(z)
        gap = self.fw_gap(z, gradient)
        data_bias = self.lam * self.n_variables * self.mu
        power_bias = self.graph.n_edges * self.potential.power_smoothing_uniform_error
        total = gap + data_bias + power_bias
        denom = max(1, self.n_variables)
        return {
            "smooth_objective": float(smooth_value),
            "exact_objective": float(self.exact_value(z)),
            "fw_gap": gap,
            "fw_gap_per_candidate": gap / denom,
            "relative_fw_gap": gap / max(1.0, abs(float(smooth_value))),
            "data_smoothing_bound": data_bias,
            "power_smoothing_bound": power_bias,
            "exact_suboptimality_bound": total,
            "exact_suboptimality_bound_per_candidate": total / denom,
        }
