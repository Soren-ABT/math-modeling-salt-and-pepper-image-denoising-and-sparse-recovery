"""运行簿记：预算、迭代日志、精度档追踪、分段时间、矩阵计数快照。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- 预算
@dataclass
class Budget:
    max_total_iter: int = 30_000
    wall_seconds: float = 1800.0
    max_pairs: float = 200_000.0
    _t0: float = field(default_factory=time.perf_counter)

    def wall_elapsed(self) -> float:
        return time.perf_counter() - self._t0

    def expired(self, iterations: int, pairs: float) -> str | None:
        """返回超限原因字符串或 None。"""
        if iterations >= self.max_total_iter:
            return "max_iter"
        if pairs >= self.max_pairs:
            return "max_pairs"
        if self.wall_elapsed() >= self.wall_seconds:
            return "wall"
        return None


# ---------------------------------------------------------------- 迭代日志
class IterLog:
    """每次迭代一行（标量），运行结束时整体转 DataFrame。"""

    COMMON = [
        "run_id",
        "seed",
        "method",
        "stage",
        "inner_iter",
        "mu",
        "lambda",
        "F_mu",
        "P",
        "D",
        "gap",
        "gap_rel",
        "grad_norm2",
        "kkt_abs",
        "kkt_rel",
        "dual_scale",
        "dual_feas_inf",
        "A_calls",
        "AT_calls",
        "core_A_calls",
        "cert_A_calls",
        "pair_equivalents",
        "macs",
        "elapsed_total",
        "elapsed_core",
        "elapsed_certificate",
    ]
    EXTRA = [
        "alpha",
        "beta",
        "direction_cosine",
        "descent_ratio",
        "restart",
        "restart_reason",
        "line_search_evals",
        "line_search_status",
        "accepted_ls_evals",
        "zoom_iters",
        "bracket_iters",
        "tier",
    ]

    def __init__(self, run_id: str = "", seed: int = 0, method: str = ""):
        self.run_id = run_id
        self.seed = seed
        self.method = method
        self.rows: list[dict] = []

    def push(self, row: dict) -> None:
        self.rows.append(dict(row))

    def __len__(self) -> int:
        return len(self.rows)


# ---------------------------------------------------------------- 精度档
@dataclass
class TierCheckpoint:
    tier: float
    reached: bool = False
    iteration: int = -1
    stage: int = -1
    mu: float = float("nan")
    gap_rel: float = float("nan")
    gap: float = float("nan")
    primal: float = float("nan")
    elapsed: float = float("nan")
    pair_equivalents: float = float("nan")
    A_calls: int = 0
    AT_calls: int = 0
    x: np.ndarray | None = None
    r: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


class TierTracker:
    """同一运行记录首次达到每档 gap_rel 阈值的状态（指南 §18.2）。"""

    def __init__(self, tiers):
        self.tiers = sorted((float(t) for t in tiers), reverse=True)
        self.checkpoints = {t: TierCheckpoint(t) for t in self.tiers}

    def crossed_tiers(self) -> list[float]:
        return [t for t in self.tiers if self.checkpoints[t].reached]

    def update(
        self,
        x,
        r,
        gap_rel,
        gap,
        primal,
        mu,
        stage,
        iteration,
        elapsed,
        pairs,
        A_calls,
        AT_calls,
        extra=None,
    ) -> list[float]:
        """gap_rel 小于某档且该档未记录 → 记录快照。返回本次新越过的档位。"""
        crossed = []
        for t in self.tiers:
            cp = self.checkpoints[t]
            if not cp.reached and gap_rel <= t:
                cp.reached = True
                cp.iteration = iteration
                cp.stage = stage
                cp.mu = mu
                cp.gap_rel = gap_rel
                cp.gap = gap
                cp.primal = primal
                cp.elapsed = elapsed
                cp.pair_equivalents = pairs
                cp.A_calls = A_calls
                cp.AT_calls = AT_calls
                cp.x = np.array(x, copy=True)
                cp.r = np.array(r, copy=True) if r is not None else None
                cp.extra = dict(extra or {})
                crossed.append(t)
        return crossed

    def all_done(self, target: float) -> bool:
        cp = self.checkpoints.get(target)
        return cp is not None and cp.reached


# ---------------------------------------------------------------- 分段计时
class PhaseTimer:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.core_ns = 0
        self.cert_ns = 0
        self.log_ns = 0

    def total(self) -> float:
        return time.perf_counter() - self.t0

    def wall_at(self) -> float:
        return time.perf_counter() - self.t0

    def section(self, name: str):
        return _Section(self, name)

    def add(self, name: str, ns: int) -> None:
        if name == "core":
            self.core_ns += ns
        elif name == "certificate":
            self.cert_ns += ns
        elif name == "logging":
            self.log_ns += ns

    def as_dict(self) -> dict:
        return {
            "elapsed_total": self.total(),
            "elapsed_core": self.core_ns / 1e9,
            "elapsed_certificate": self.cert_ns / 1e9,
            "elapsed_logging": self.log_ns / 1e9,
        }


class _Section:
    def __init__(self, timer: PhaseTimer, name: str):
        self.timer = timer
        self.name = name
        self.t = 0

    def __enter__(self):
        self.t = time.perf_counter_ns()
        return self

    def __exit__(self, *exc):
        self.timer.add(self.name, time.perf_counter_ns() - self.t)
        return False
