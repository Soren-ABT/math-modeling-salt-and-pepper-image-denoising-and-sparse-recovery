from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import List, Sequence

import numpy as np

from .graph import CandidateGraph
from .objective import RestorationObjective
from .potentials import Potential


@dataclass(frozen=True)
class SPGOptions:
    max_iterations_per_stage: int = 4000
    alpha_min: float = 1e-6
    alpha_max: float = 1e6
    alpha_initial: float = 1.0
    auto_initial_step: bool = True
    initial_scale_mode: str = "influence"
    memory: int = 10
    armijo_c1: float = 1e-4
    backtrack: float = 0.5
    max_backtracks: int = 50
    gap_floor_per_candidate: float = 2e-6
    gap_mu_factor: float = 0.05
    direction_tolerance: float = 1e-14
    return_best_gap: bool = True

    def __post_init__(self) -> None:
        if self.max_iterations_per_stage <= 0 or self.memory <= 0 or self.max_backtracks <= 0:
            raise ValueError("迭代数、记忆长度和回溯次数必须为正")
        if not (0 < self.alpha_min <= self.alpha_initial <= self.alpha_max):
            raise ValueError("谱步长范围非法")
        if not (0 < self.armijo_c1 < 1 and 0 < self.backtrack < 1):
            raise ValueError("Armijo/回溯参数非法")
        if self.gap_floor_per_candidate < 0 or self.gap_mu_factor < 0:
            raise ValueError("FW gap 容差必须非负")
        if self.initial_scale_mode not in {"influence", "q1_degree_bound"}:
            raise ValueError("initial_scale_mode 必须为 influence 或 q1_degree_bound")


@dataclass
class StageResult:
    mu: float
    epsilon: float
    tolerance_per_candidate: float
    converged: bool
    status: str
    iterations: int
    returned_iteration: int
    returned_best_gap: bool
    objective_evaluations: int
    gradient_evaluations: int
    line_search_evaluations: int
    objective: float
    fw_gap: float
    fw_gap_per_candidate: float
    projected_direction_inf: float
    natural_kkt_inf: float
    terminal_objective: float
    terminal_fw_gap: float
    terminal_fw_gap_per_candidate: float
    initial_alpha: float
    elapsed_seconds: float


@dataclass
class SPGResult:
    x: np.ndarray
    converged: bool
    status: str
    stages: List[StageResult] = field(default_factory=list)
    certificate: dict = field(default_factory=dict)
    iterations: int = 0
    objective_evaluations: int = 0
    gradient_evaluations: int = 0
    elapsed_seconds: float = 0.0
    all_stages_converged: bool = True

    def summary_dict(self) -> dict:
        return {
            "converged": bool(self.converged),
            "all_stages_converged": bool(self.all_stages_converged),
            "status": self.status,
            "iterations": int(self.iterations),
            "objective_evaluations": int(self.objective_evaluations),
            "gradient_evaluations": int(self.gradient_evaluations),
            "elapsed_seconds": float(self.elapsed_seconds),
            **{k: float(v) for k, v in self.certificate.items()},
            "stages": [asdict(s) for s in self.stages],
        }


def _natural_kkt_inf(z: np.ndarray, gradient: np.ndarray) -> float:
    if z.size == 0:
        return 0.0
    residual = np.asarray(gradient, dtype=np.float64).copy()
    residual[z == 0.0] = np.minimum(residual[z == 0.0], 0.0)
    residual[z == 1.0] = np.maximum(residual[z == 1.0], 0.0)
    return float(np.max(np.abs(residual)))


def _force_scale(objective: RestorationObjective, options: SPGOptions) -> float:
    graph = objective.graph
    degree = np.zeros(graph.n_variables, dtype=np.int64)
    left = graph.left[graph.left >= 0]
    right = graph.right[graph.right >= 0]
    if left.size:
        degree += np.bincount(left, minlength=graph.n_variables)
    if right.size:
        degree += np.bincount(right, minlength=graph.n_variables)
    max_degree = int(degree.max(initial=0))
    if options.initial_scale_mode == "q1_degree_bound":
        # 问题一正式实现使用势函数影响力的统一上界 1，而非端点处的实际值。
        influence_scale = 1.0
    else:
        endpoint = np.array([-1.0, 1.0], dtype=np.float64)
        influence_scale = float(np.max(np.abs(objective.potential.influence(endpoint))))
    return max(float(objective.lam) + max_degree * influence_scale, np.finfo(float).eps)


def _initial_alpha(objective: RestorationObjective, options: SPGOptions) -> float:
    value = (
        1.0 / _force_scale(objective, options)
        if options.auto_initial_step
        else options.alpha_initial
    )
    return float(np.clip(value, options.alpha_min, options.alpha_max))


def _spectral_step(
    s: np.ndarray,
    y: np.ndarray,
    use_bb1: bool,
    options: SPGOptions,
    fallback: float,
) -> float:
    sty = float(np.dot(s, y))
    sts = float(np.dot(s, s))
    yty = float(np.dot(y, y))
    curvature_floor = 1e-16 * max(1.0, np.sqrt(sts * yty))
    if not np.isfinite(sty) or sty <= curvature_floor:
        return fallback
    value = sts / sty if use_bb1 else sty / max(yty, np.finfo(float).tiny)
    if not np.isfinite(value) or value <= 0:
        return fallback
    return float(np.clip(value, options.alpha_min, options.alpha_max))


def _projected_diagnostics(
    z: np.ndarray, gradient: np.ndarray, objective: RestorationObjective
) -> tuple[float, float, float]:
    projected_inf = float(np.max(np.abs(np.clip(z - gradient, 0.0, 1.0) - z))) if z.size else 0.0
    gap = objective.fw_gap(z, gradient)
    return projected_inf, _natural_kkt_inf(z, gradient), gap


def _solve_stage(
    z0: np.ndarray,
    objective: RestorationObjective,
    options: SPGOptions,
) -> tuple[np.ndarray, StageResult]:
    start = time.perf_counter()
    z = np.clip(np.asarray(z0, dtype=np.float64), 0.0, 1.0)
    m = objective.n_variables
    tol = max(options.gap_floor_per_candidate, options.gap_mu_factor * objective.mu)
    f, g = objective.value_grad(z)
    f_evals = 1
    g_evals = 1
    ls_evals = 0
    values = [f]
    fallback_alpha = _initial_alpha(objective, options)
    alpha = fallback_alpha
    status = "max_iterations"
    converged = False
    iterations = 0
    best_gap_per = float("inf")
    best_iteration = 0
    best_z = z.copy()
    best_f = float(f)
    best_g = g.copy()

    for k in range(options.max_iterations_per_stage + 1):
        gap = objective.fw_gap(z, g)
        gap_per = gap / max(1, m)
        if gap_per < best_gap_per:
            best_gap_per = float(gap_per)
            best_iteration = k
            best_z = z.copy()
            best_f = float(f)
            best_g = g.copy()
        if gap_per <= tol:
            converged = True
            status = "gap_tolerance"
            iterations = k
            break
        if k == options.max_iterations_per_stage:
            iterations = k
            break

        direction = np.clip(z - alpha * g, 0.0, 1.0) - z
        projected_inf = float(np.max(np.abs(direction))) if m else 0.0
        gtd = float(np.dot(g, direction))
        descent_bound = -float(np.dot(direction, direction)) / max(alpha, np.finfo(float).tiny)
        descent_slack = 1e-10 * max(1.0, abs(descent_bound))
        if (
            projected_inf <= options.direction_tolerance
            or not np.isfinite(gtd)
            or gtd > descent_bound + descent_slack
        ):
            alpha = fallback_alpha
            direction = np.clip(z - alpha * g, 0.0, 1.0) - z
            projected_inf = float(np.max(np.abs(direction))) if m else 0.0
            gtd = float(np.dot(g, direction))
            descent_bound = -float(np.dot(direction, direction)) / max(alpha, np.finfo(float).tiny)
            descent_slack = 1e-10 * max(1.0, abs(descent_bound))
        if projected_inf <= options.direction_tolerance:
            status = "projected_direction_stagnation"
            iterations = k
            break
        if not np.isfinite(gtd) or gtd > descent_bound + descent_slack:
            status = "projection_descent_check_failed"
            iterations = k
            break

        accepted = False
        trial = z
        trial_f = f
        for recovery, reference in enumerate((max(values[-options.memory :]), f)):
            if recovery:
                alpha = fallback_alpha
                direction = np.clip(z - alpha * g, 0.0, 1.0) - z
                gtd = float(np.dot(g, direction))
            step = 1.0
            for _ in range(options.max_backtracks):
                trial = z + step * direction
                trial_f = objective.value(trial)
                f_evals += 1
                ls_evals += 1
                if np.isfinite(trial_f) and trial_f <= reference + options.armijo_c1 * step * gtd:
                    accepted = True
                    break
                step *= options.backtrack
            if accepted:
                break
        if not accepted:
            status = "line_search_failed_after_monotone_recovery"
            iterations = k
            break

        new_f, new_g = objective.value_grad(trial)
        f_evals += 1
        g_evals += 1
        s = trial - z
        y = new_g - g
        alpha = _spectral_step(s, y, use_bb1=(k % 2 == 0), options=options, fallback=fallback_alpha)
        z, f, g = trial, new_f, new_g
        values.append(f)
        iterations = k + 1

    terminal_f = float(f)
    terminal_gap = float(objective.fw_gap(z, g))
    returned_best = bool(options.return_best_gap and best_iteration != iterations)
    if options.return_best_gap:
        z, f, g = best_z, best_f, best_g
    projected_inf, kkt_inf, gap = _projected_diagnostics(z, g, objective)
    result = StageResult(
        mu=float(objective.mu),
        epsilon=float(objective.potential.epsilon),
        tolerance_per_candidate=float(tol),
        converged=bool(gap / max(1, m) <= tol),
        status=status,
        iterations=int(iterations),
        returned_iteration=int(best_iteration if options.return_best_gap else iterations),
        returned_best_gap=returned_best,
        objective_evaluations=int(f_evals),
        gradient_evaluations=int(g_evals),
        line_search_evaluations=int(ls_evals),
        objective=float(f),
        fw_gap=float(gap),
        fw_gap_per_candidate=float(gap / max(1, m)),
        projected_direction_inf=projected_inf,
        natural_kkt_inf=kkt_inf,
        terminal_objective=terminal_f,
        terminal_fw_gap=terminal_gap,
        terminal_fw_gap_per_candidate=float(terminal_gap / max(1, m)),
        initial_alpha=fallback_alpha,
        elapsed_seconds=float(time.perf_counter() - start),
    )
    return z, result


def _empty_result(z: np.ndarray, elapsed: float) -> SPGResult:
    return SPGResult(
        x=z,
        converged=True,
        status="no_candidate_variables",
        certificate={
            "smooth_objective": 0.0,
            "exact_objective": 0.0,
            "fw_gap": 0.0,
            "fw_gap_per_candidate": 0.0,
            "relative_fw_gap": 0.0,
            "data_smoothing_bound": 0.0,
            "power_smoothing_bound": 0.0,
            "exact_suboptimality_bound": 0.0,
            "exact_suboptimality_bound_per_candidate": 0.0,
        },
        elapsed_seconds=elapsed,
        all_stages_converged=True,
    )


def solve_continuation(
    graph: CandidateGraph,
    observed_variables: np.ndarray,
    initial_variables: np.ndarray,
    potential: Potential,
    lam: float,
    mu_sequence: Sequence[float],
    options: SPGOptions | None = None,
) -> SPGResult:
    """μ 延拓盒约束 SPG；最终阶段决定主收敛状态。"""
    options = options or SPGOptions()
    if not mu_sequence or any(mu <= 0 for mu in mu_sequence):
        raise ValueError("mu_sequence 必须是非空正数序列")
    start = time.perf_counter()
    z = np.clip(np.asarray(initial_variables, dtype=np.float64), 0.0, 1.0)
    if graph.n_variables == 0:
        return _empty_result(z, time.perf_counter() - start)

    sequence = [float(mu_sequence[-1])] if lam == 0 else [float(x) for x in mu_sequence]
    stages: List[StageResult] = []
    for mu in sequence:
        obj = RestorationObjective(graph, observed_variables, potential, float(lam), mu)
        z, stage = _solve_stage(z, obj, options)
        stages.append(stage)

    final_obj = RestorationObjective(graph, observed_variables, potential, float(lam), sequence[-1])
    _, final_grad = final_obj.value_grad(z)
    certificate = final_obj.certificate(z, final_grad)
    converged = bool(stages[-1].converged)
    all_converged = all(s.converged for s in stages)
    if converged and all_converged:
        status = "converged"
    elif converged:
        status = "converged_final_stage_with_warnings"
    else:
        status = ";".join(f"mu={s.mu:g}:{s.status}" for s in stages if not s.converged)
    return SPGResult(
        x=z,
        converged=converged,
        all_stages_converged=all_converged,
        status=status,
        stages=stages,
        certificate=certificate,
        iterations=sum(s.iterations for s in stages),
        objective_evaluations=sum(s.objective_evaluations for s in stages),
        gradient_evaluations=sum(s.gradient_evaluations for s in stages) + 1,
        elapsed_seconds=float(time.perf_counter() - start),
    )


def solve_power_certified_smoothing(
    graph: CandidateGraph,
    observed_variables: np.ndarray,
    initial_variables: np.ndarray,
    *,
    tau: float,
    p: float,
    lam: float,
    mu_sequence: Sequence[float],
    epsilon_sequence: Sequence[float],
    options: SPGOptions | None = None,
) -> SPGResult:
    """Power ε 延拓，并把最终均匀光滑误差计入原目标证书。"""
    options = options or SPGOptions()
    mus = [float(x) for x in mu_sequence]
    epsilons = [float(x) for x in epsilon_sequence]
    if not mus or not epsilons or any(e <= 0 for e in epsilons):
        raise ValueError("mu_sequence 与正 epsilon_sequence 均不可为空")
    if any(epsilons[i + 1] >= epsilons[i] for i in range(len(epsilons) - 1)):
        raise ValueError("epsilon_sequence 必须严格递减")
    start = time.perf_counter()
    z = np.asarray(initial_variables, dtype=np.float64)
    parts: List[SPGResult] = []
    for eps in epsilons:
        part = solve_continuation(
            graph,
            observed_variables,
            z,
            Potential("power", tau=tau, p=p, epsilon=eps),
            lam,
            [mus[0]],
            options,
        )
        parts.append(part)
        z = part.x
    # λ=0 时 μ 不改变目标，但最终 μ 仍承载正式的最严 gap 容差；只保留一次收紧。
    followup_mus = mus[1:] if lam > 0 else ([mus[-1]] if len(mus) > 1 else [])
    for mu in followup_mus:
        part = solve_continuation(
            graph,
            observed_variables,
            z,
            Potential("power", tau=tau, p=p, epsilon=epsilons[-1]),
            lam,
            [mu],
            options,
        )
        parts.append(part)
        z = part.x
    final = parts[-1]
    all_converged = all(x.all_stages_converged for x in parts)
    converged = final.converged
    status = (
        "converged"
        if converged and all_converged
        else "converged_final_stage_with_warnings"
        if converged
        else ";".join(x.status for x in parts if not x.converged)
    )
    return SPGResult(
        x=z,
        converged=converged,
        all_stages_converged=all_converged,
        status=status,
        stages=[stage for part in parts for stage in part.stages],
        certificate=final.certificate,
        iterations=sum(x.iterations for x in parts),
        objective_evaluations=sum(x.objective_evaluations for x in parts),
        gradient_evaluations=sum(x.gradient_evaluations for x in parts),
        elapsed_seconds=float(time.perf_counter() - start),
    )
