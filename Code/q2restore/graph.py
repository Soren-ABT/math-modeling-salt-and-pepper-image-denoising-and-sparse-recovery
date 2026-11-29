from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CandidateGraph:
    """含至少一个候选像素的无向四邻域边，每条边只计一次。"""

    shape: tuple[int, int]
    candidate_mask: np.ndarray
    variable_index: np.ndarray
    left: np.ndarray
    right: np.ndarray
    constant: np.ndarray

    @property
    def n_variables(self) -> int:
        return int(np.count_nonzero(self.candidate_mask))

    @property
    def n_edges(self) -> int:
        return int(self.left.size)

    def differences(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if z.shape != (self.n_variables,):
            raise ValueError(f"z 形状应为 {(self.n_variables,)}，实际为 {z.shape}")
        d = self.constant.copy()
        ml = self.left >= 0
        mr = self.right >= 0
        d[ml] += z[self.left[ml]]
        d[mr] -= z[self.right[mr]]
        return d

    def adjoint(self, edge_values: np.ndarray) -> np.ndarray:
        e = np.asarray(edge_values, dtype=np.float64)
        if e.shape != (self.n_edges,):
            raise ValueError("edge_values 长度与边数不一致")
        g = np.zeros(self.n_variables, dtype=np.float64)
        ml = self.left >= 0
        mr = self.right >= 0
        if np.any(ml):
            g += np.bincount(self.left[ml], weights=e[ml], minlength=self.n_variables)
        if np.any(mr):
            g -= np.bincount(self.right[mr], weights=e[mr], minlength=self.n_variables)
        return g

    def compose(self, fixed_image: np.ndarray, z: np.ndarray) -> np.ndarray:
        out = np.asarray(fixed_image, dtype=np.float64).copy()
        out[self.candidate_mask] = np.asarray(z, dtype=np.float64)
        return out


def build_candidate_graph(initial: np.ndarray, candidate_mask: np.ndarray) -> CandidateGraph:
    x = np.asarray(initial, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    if x.ndim != 2 or mask.shape != x.shape:
        raise ValueError("initial 与 candidate_mask 必须是同形二维数组")
    idx = np.full(x.shape, -1, dtype=np.int64)
    idx[mask] = np.arange(np.count_nonzero(mask), dtype=np.int64)

    left_parts = []
    right_parts = []
    const_parts = []
    for a_sl, b_sl in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        active = mask[a_sl] | mask[b_sl]
        ai = idx[a_sl][active]
        bi = idx[b_sl][active]
        av = x[a_sl][active]
        bv = x[b_sl][active]
        const = np.where(ai < 0, av, 0.0) - np.where(bi < 0, bv, 0.0)
        left_parts.append(ai)
        right_parts.append(bi)
        const_parts.append(const)
    left = np.concatenate(left_parts).astype(np.int64, copy=False)
    right = np.concatenate(right_parts).astype(np.int64, copy=False)
    constant = np.concatenate(const_parts).astype(np.float64, copy=False)
    return CandidateGraph(x.shape, mask, idx, left, right, constant)
