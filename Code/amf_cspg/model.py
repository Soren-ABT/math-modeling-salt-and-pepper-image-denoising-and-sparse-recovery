"""Matrix-free four-neighbour image restoration objective."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def smooth_abs(t: np.ndarray, scale: float) -> np.ndarray:
    """Stable evaluation of sqrt(t**2 + scale**2) - scale."""
    return np.square(t) / (np.hypot(t, scale) + scale)


@dataclass
class GraphImageModel:
    observed: np.ndarray
    candidate_mask: np.ndarray
    gamma: float
    delta: float
    mu: float = 8e-5
    weights: np.ndarray | None = None
    data_term: bool = True

    def __post_init__(self) -> None:
        self.observed = np.asarray(self.observed, dtype=np.float64)
        self.candidate_mask = np.asarray(self.candidate_mask, dtype=bool)
        if self.observed.ndim != 2 or self.observed.shape != self.candidate_mask.shape:
            raise ValueError("observed and candidate_mask must be equally shaped 2-D arrays")
        if np.min(self.observed) < 0 or np.max(self.observed) > 1:
            raise ValueError("observed image must lie in [0, 1]")
        if not np.isfinite(self.gamma) or not np.isfinite(self.delta):
            raise ValueError("gamma and delta must be finite")
        if self.gamma <= 0 or self.delta <= 0:
            raise ValueError("gamma and delta must be positive")
        if self.data_term and (not np.isfinite(self.mu) or self.mu <= 0):
            raise ValueError("mu must be positive when the data term is enabled")

        self.edge_h = self.candidate_mask[:, :-1] | self.candidate_mask[:, 1:]
        self.edge_v = self.candidate_mask[:-1, :] | self.candidate_mask[1:, :]
        self.y_var = self.observed[self.candidate_mask].copy()
        if self.weights is None:
            self.weights = np.ones(self.y_var.size, dtype=np.float64)
        else:
            self.weights = np.asarray(self.weights, dtype=np.float64).reshape(-1)
            if self.weights.size != self.y_var.size:
                raise ValueError("weights must have one entry per candidate")
            if np.min(self.weights, initial=0.0) < 0 or not np.all(np.isfinite(self.weights)):
                raise ValueError("weights must be finite and nonnegative")
        if not self.data_term:
            self.weights = np.zeros_like(self.y_var)

        degree = np.zeros_like(self.observed, dtype=np.int8)
        degree[:, :-1] += self.edge_h
        degree[:, 1:] += self.edge_h
        degree[:-1, :] += self.edge_v
        degree[1:, :] += self.edge_v
        self.degree_var = degree[self.candidate_mask].astype(np.float64)
        self.n_edges = int(np.count_nonzero(self.edge_h) + np.count_nonzero(self.edge_v))

    @property
    def n_variables(self) -> int:
        return int(np.count_nonzero(self.candidate_mask))

    @property
    def force_scale(self) -> float:
        if self.n_variables == 0:
            return 1.0
        return float(np.max(self.weights + self.gamma * self.degree_var))

    @property
    def mean_weight(self) -> float:
        return float(np.mean(self.weights)) if self.weights.size else 0.0

    @property
    def strict_convexity_certified(self) -> bool:
        """Sufficient-and-exact component anchoring test for this grid model."""
        if self.n_variables == 0:
            return True
        if np.all(self.weights > 0.0):
            return True
        # A candidate component is anchored by either a positive data weight
        # or an edge to a fixed (clean) pixel.  Every such component then has
        # positive curvature in its constant direction.  Mark all anchored
        # labels in O(MN); do not dilate a full image once per component.
        from scipy import ndimage

        labels, count = ndimage.label(
            self.candidate_mask,
            structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8),
        )
        anchored = np.zeros(count + 1, dtype=bool)

        positive_weight = self.weights > 0.0
        if np.any(positive_weight):
            anchored[labels[self.candidate_mask][positive_weight]] = True

        # Horizontal/vertical XOR pairs are precisely candidate--fixed edges.
        left_candidate = self.candidate_mask[:, :-1]
        right_candidate = self.candidate_mask[:, 1:]
        crossing_h = left_candidate ^ right_candidate
        if np.any(crossing_h):
            candidate_labels_h = np.where(
                left_candidate[crossing_h],
                labels[:, :-1][crossing_h],
                labels[:, 1:][crossing_h],
            )
            anchored[candidate_labels_h] = True

        top_candidate = self.candidate_mask[:-1, :]
        bottom_candidate = self.candidate_mask[1:, :]
        crossing_v = top_candidate ^ bottom_candidate
        if np.any(crossing_v):
            candidate_labels_v = np.where(
                top_candidate[crossing_v],
                labels[:-1, :][crossing_v],
                labels[1:, :][crossing_v],
            )
            anchored[candidate_labels_v] = True

        return bool(np.all(anchored[1:]))

    def compose(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        if z.size != self.n_variables:
            raise ValueError("z has the wrong number of variables")
        u = self.observed.copy()
        u[self.candidate_mask] = z
        return u

    def initial_from_image(self, initializer: np.ndarray) -> np.ndarray:
        initializer = np.asarray(initializer, dtype=np.float64)
        if initializer.shape != self.observed.shape:
            raise ValueError("initializer must have the image shape")
        return np.clip(initializer[self.candidate_mask], 0.0, 1.0)

    def value(self, z: np.ndarray) -> float:
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        u = self.compose(z)
        total = 0.0
        if self.data_term:
            residual = z - self.y_var
            total += float(np.dot(self.weights, smooth_abs(residual, self.mu)))
        dh = u[:, :-1] - u[:, 1:]
        dv = u[:-1, :] - u[1:, :]
        total += self.gamma * (
            float(np.sum(smooth_abs(dh[self.edge_h], self.delta)))
            + float(np.sum(smooth_abs(dv[self.edge_v], self.delta)))
        )
        return total

    def value_grad(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        u = self.compose(z)
        grad_full = np.zeros_like(u)
        total = 0.0

        if self.data_term:
            residual = z - self.y_var
            total += float(np.dot(self.weights, smooth_abs(residual, self.mu)))
            grad_data = self.weights * residual / np.hypot(residual, self.mu)
        else:
            grad_data = np.zeros_like(z)

        dh = u[:, :-1] - u[:, 1:]
        active_h = self.edge_h
        total += self.gamma * float(np.sum(smooth_abs(dh[active_h], self.delta)))
        ph = np.zeros_like(dh)
        ph[active_h] = dh[active_h] / np.hypot(dh[active_h], self.delta)
        grad_full[:, :-1] += self.gamma * ph
        grad_full[:, 1:] -= self.gamma * ph

        dv = u[:-1, :] - u[1:, :]
        active_v = self.edge_v
        total += self.gamma * float(np.sum(smooth_abs(dv[active_v], self.delta)))
        pv = np.zeros_like(dv)
        pv[active_v] = dv[active_v] / np.hypot(dv[active_v], self.delta)
        grad_full[:-1, :] += self.gamma * pv
        grad_full[1:, :] -= self.gamma * pv

        grad = grad_data + grad_full[self.candidate_mask]
        return total, grad

    def hess_vec(self, z: np.ndarray, vector: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        vector = np.asarray(vector, dtype=np.float64).reshape(-1)
        if z.size != self.n_variables or vector.size != self.n_variables:
            raise ValueError("z and vector must match the variable dimension")
        u = self.compose(z)
        h = np.zeros_like(u)
        h[self.candidate_mask] = vector
        out_full = np.zeros_like(u)

        if self.data_term:
            residual = z - self.y_var
            data_diag = self.weights * self.mu**2 / np.power(residual**2 + self.mu**2, 1.5)
            out_data = data_diag * vector
        else:
            out_data = np.zeros_like(vector)

        dh = u[:, :-1] - u[:, 1:]
        eh = h[:, :-1] - h[:, 1:]
        wh = np.zeros_like(dh)
        wh[self.edge_h] = self.delta**2 / np.power(dh[self.edge_h] ** 2 + self.delta**2, 1.5)
        flow_h = self.gamma * wh * eh
        out_full[:, :-1] += flow_h
        out_full[:, 1:] -= flow_h

        dv = u[:-1, :] - u[1:, :]
        ev = h[:-1, :] - h[1:, :]
        wv = np.zeros_like(dv)
        wv[self.edge_v] = self.delta**2 / np.power(dv[self.edge_v] ** 2 + self.delta**2, 1.5)
        flow_v = self.gamma * wv * ev
        out_full[:-1, :] += flow_v
        out_full[1:, :] -= flow_v

        return out_data + out_full[self.candidate_mask]

    def nonsmooth_data_value(self, z: np.ndarray) -> float:
        """F_0: only the data term is returned to |.|; delta remains fixed."""
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        u = self.compose(z)
        total = float(np.dot(self.weights, np.abs(z - self.y_var))) if self.data_term else 0.0
        dh = u[:, :-1] - u[:, 1:]
        dv = u[:-1, :] - u[1:, :]
        total += self.gamma * (
            float(np.sum(smooth_abs(dh[self.edge_h], self.delta)))
            + float(np.sum(smooth_abs(dv[self.edge_v], self.delta)))
        )
        return total
