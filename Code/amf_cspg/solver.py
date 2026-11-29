"""Spectral projected-gradient solvers and smoothing continuation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Literal

import numpy as np

from .model import GraphImageModel


@dataclass(frozen=True)
class SPGOptions:
    max_iter: int = 4000
    memory: int = 10
    armijo_c: float = 1e-4
    backtrack: float = 0.5
    alpha_min: float = 1e-6
    alpha_max: float = 1e6
    fw_tol_per_variable: float = 1e-5
    min_lambda: float = 2.0**-40
    use_bb: bool = True
    nonmonotone: bool = True
    bb_variant: Literal["bb1", "bb2", "alternate", "adaptive"] = "alternate"
    return_best_gap: bool = True
    record_history: bool = True

    def __post_init__(self) -> None:
        if self.max_iter < 0 or self.memory < 1:
            raise ValueError("max_iter must be nonnegative and memory must be positive")
        if not 0.0 < self.armijo_c < 1.0:
            raise ValueError("armijo_c must lie in (0,1)")
        if not 0.0 < self.backtrack < 1.0:
            raise ValueError("backtrack must lie in (0,1)")
        if not 0.0 < self.alpha_min <= self.alpha_max:
            raise ValueError("spectral-step bounds must satisfy 0 < alpha_min <= alpha_max")
        if self.fw_tol_per_variable < 0.0 or self.min_lambda <= 0.0:
            raise ValueError("tolerances and minimum line-search step must be nonnegative/positive")


@dataclass
class SPGResult:
    x: np.ndarray
    objective: float
    gradient: np.ndarray
    q_inf: float
    r_kkt: float
    pg_inf: float
    fw_gap: float
    fw_gap_per_variable: float
    iterations: int
    nfev: int
    ngev: int
    backtracks: int
    elapsed_sec: float
    converged: bool
    all_stages_converged: bool | None
    status: str
    history: list[dict[str, float]] = field(default_factory=list)
    stages: list[dict[str, float | int | bool | str]] = field(default_factory=list)


def natural_kkt_residual(z: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """Exact normal-cone residual for iterates produced by box projection.

    No boundary tolerance is used because doing so can understate the rigorous
    certificate.  Separate, tolerance-based active-set diagnostics may be used
    elsewhere.
    """
    z = np.asarray(z, dtype=np.float64)
    g = np.asarray(gradient, dtype=np.float64)
    if z.shape != g.shape:
        raise ValueError("z and gradient must have the same shape")
    q = g.copy()
    at_lower = z == 0.0
    at_upper = z == 1.0
    q[at_lower] = np.minimum(g[at_lower], 0.0)
    q[at_upper] = np.maximum(g[at_upper], 0.0)
    return q


def projected_gradient_mapping(z: np.ndarray, gradient: np.ndarray, step: float) -> np.ndarray:
    """Continuous projected-gradient mapping in gradient-force units."""
    if step <= 0:
        raise ValueError("step must be positive")
    z = np.asarray(z, dtype=np.float64)
    g = np.asarray(gradient, dtype=np.float64)
    return (z - np.clip(z - step * g, 0.0, 1.0)) / step


def frank_wolfe_gap(z: np.ndarray, gradient: np.ndarray) -> float:
    """Box Frank--Wolfe gap, an upper bound on convex objective error.

    This diagnostic does not imply that the algorithm is a Frank--Wolfe
    method.  It is simply the support-function gap
    max_{s in [0,1]^m} <g, z-s>.
    """
    z = np.asarray(z, dtype=np.float64)
    g = np.asarray(gradient, dtype=np.float64)
    positive = g > 0.0
    gap = np.dot(g[positive], z[positive])
    gap += np.dot(-g[~positive], 1.0 - z[~positive])
    return float(max(gap, 0.0))


def _diagnostics(
    model: GraphImageModel, x: np.ndarray, gradient: np.ndarray
) -> tuple[float, float, float, float, float]:
    q_inf = float(np.linalg.norm(natural_kkt_residual(x, gradient), ord=np.inf))
    r_kkt = q_inf / model.force_scale
    pg_step = 1.0 / max(model.force_scale, 1e-12)
    pg_inf = float(np.linalg.norm(projected_gradient_mapping(x, gradient, pg_step), ord=np.inf))
    fw_gap = frank_wolfe_gap(x, gradient)
    fw_per_variable = fw_gap / max(1, model.n_variables)
    return q_inf, r_kkt, pg_inf, fw_gap, fw_per_variable


def spg_solve(
    model: GraphImageModel,
    x0: np.ndarray,
    options: SPGOptions | None = None,
) -> SPGResult:
    opts = options or SPGOptions()
    x = np.clip(np.asarray(x0, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if x.size != model.n_variables:
        raise ValueError("x0 does not match model dimension")
    if x.size == 0:
        return SPGResult(
            x=x,
            objective=0.0,
            gradient=x.copy(),
            q_inf=0.0,
            r_kkt=0.0,
            pg_inf=0.0,
            fw_gap=0.0,
            fw_gap_per_variable=0.0,
            iterations=0,
            nfev=0,
            ngev=0,
            backtracks=0,
            elapsed_sec=0.0,
            converged=True,
            all_stages_converged=True,
            status="empty_candidate_set",
        )

    start = perf_counter()
    f, g = model.value_grad(x)
    nfev = 1
    ngev = 1
    total_backtracks = 0
    history_values = [f]
    trace: list[dict[str, float]] = []
    prev_x: np.ndarray | None = None
    prev_g: np.ndarray | None = None
    alpha = float(np.clip(1.0 / max(model.force_scale, 1e-12), opts.alpha_min, opts.alpha_max))
    converged = False
    status = "maximum_iterations"
    best: tuple[float, np.ndarray, float, np.ndarray, int] | None = None

    for iteration in range(opts.max_iter + 1):
        q_inf, r_kkt, pg_inf, fw_gap, fw_per_variable = _diagnostics(model, x, g)
        if best is None or fw_per_variable < best[0]:
            best = (fw_per_variable, x.copy(), float(f), g.copy(), iteration)
        if opts.record_history:
            trace.append(
                {
                    "iteration": float(iteration),
                    "objective": float(f),
                    "q_inf": q_inf,
                    "r_kkt": r_kkt,
                    "pg_inf": pg_inf,
                    "fw_gap": fw_gap,
                    "fw_gap_per_variable": fw_per_variable,
                    "alpha": float(alpha),
                }
            )
        if fw_per_variable <= opts.fw_tol_per_variable:
            converged = True
            status = "frank_wolfe_gap_tolerance"
            break
        if iteration == opts.max_iter:
            break

        if opts.use_bb and prev_x is not None and prev_g is not None:
            s = x - prev_x
            y = g - prev_g
            sty = float(np.dot(s, y))
            if sty > 0.0:
                sts = float(np.dot(s, s))
                yty = float(np.dot(y, y))
                bb1 = sts / sty
                bb2 = sty / yty if yty > 0.0 else bb1
                if opts.bb_variant == "bb1":
                    spectral = bb1
                elif opts.bb_variant == "bb2":
                    spectral = bb2
                elif opts.bb_variant == "alternate":
                    spectral = bb1 if iteration % 2 else bb2
                elif opts.bb_variant == "adaptive":
                    spectral = bb2 if bb2 / bb1 < 0.2 else bb1
                else:  # pragma: no cover - guarded by the type and tests
                    raise ValueError(f"unknown BB variant: {opts.bb_variant}")
                alpha = float(np.clip(spectral, opts.alpha_min, opts.alpha_max))
            else:
                alpha = float(
                    np.clip(1.0 / max(model.force_scale, 1e-12), opts.alpha_min, opts.alpha_max)
                )

        projected = np.clip(x - alpha * g, 0.0, 1.0)
        direction = projected - x
        gtd = float(np.dot(g, direction))
        if np.linalg.norm(direction, ord=np.inf) == 0.0:
            converged = True
            status = "projection_fixed_point"
            break
        descent_bound = -float(np.dot(direction, direction)) / alpha
        if gtd > descent_bound + 1e-10 * max(1.0, abs(descent_bound)):
            status = "projection_descent_check_failed"
            break

        reference = max(history_values[-opts.memory :]) if opts.nonmonotone else f
        lam = 1.0
        local_backtracks = 0
        while True:
            trial = x + lam * direction
            f_trial = model.value(trial)
            nfev += 1
            if f_trial <= reference + opts.armijo_c * lam * gtd:
                break
            lam *= opts.backtrack
            local_backtracks += 1
            if lam < opts.min_lambda:
                status = "line_search_failed"
                break
        total_backtracks += local_backtracks
        if status == "line_search_failed":
            break

        old_x = x
        old_g = g
        x = np.clip(x + lam * direction, 0.0, 1.0)
        f, g = model.value_grad(x)
        nfev += 1
        ngev += 1
        prev_x = old_x
        prev_g = old_g
        history_values.append(float(f))

    if opts.return_best_gap and not converged and best is not None and best[0] < fw_per_variable:
        _, x, f, g, best_iteration = best
        status = f"{status}_returned_best_gap_at_{best_iteration}"
    q_inf, r_kkt, pg_inf, fw_gap, fw_per_variable = _diagnostics(model, x, g)
    return SPGResult(
        x=x,
        objective=float(f),
        gradient=g,
        q_inf=q_inf,
        r_kkt=r_kkt,
        pg_inf=pg_inf,
        fw_gap=fw_gap,
        fw_gap_per_variable=fw_per_variable,
        iterations=iteration,
        nfev=nfev,
        ngev=ngev,
        backtracks=total_backtracks,
        elapsed_sec=perf_counter() - start,
        converged=converged,
        all_stages_converged=None,
        status=status,
        history=trace,
    )


def continuation_solve(
    model: GraphImageModel,
    x0: np.ndarray,
    mu_schedule: tuple[float, ...] = (1e-2, 2e-3, 4e-4, 8e-5),
    *,
    q_tolerance_factor: float = 0.05,
    q_tolerance_floor: float = 1e-8,
    base_options: SPGOptions | None = None,
) -> SPGResult:
    """Solve M1 with warm starts while resetting all BB/nonmonotone history."""
    if not model.data_term:
        raise ValueError("M2 has no mu continuation; call spg_solve directly")
    opts0 = base_options or SPGOptions()
    x = np.asarray(x0, dtype=np.float64).reshape(-1)
    all_history: list[dict[str, float]] = []
    stages: list[dict[str, float | int | bool | str]] = []
    totals = {"iterations": 0, "nfev": 0, "ngev": 0, "backtracks": 0, "elapsed": 0.0}
    last: SPGResult | None = None

    for stage, mu in enumerate(mu_schedule):
        model.mu = float(mu)
        gap_target = max(q_tolerance_floor, q_tolerance_factor * float(mu))
        stage_options = SPGOptions(
            **{**asdict(opts0), "fw_tol_per_variable": max(opts0.fw_tol_per_variable, gap_target)}
        )
        last = spg_solve(model, x, stage_options)
        x = last.x
        totals["iterations"] += last.iterations
        totals["nfev"] += last.nfev
        totals["ngev"] += last.ngev
        totals["backtracks"] += last.backtracks
        totals["elapsed"] += last.elapsed_sec
        stages.append(
            {
                "stage": stage,
                "mu": float(mu),
                "fw_gap_target_per_variable": float(stage_options.fw_tol_per_variable),
                "objective": last.objective,
                "q_inf": last.q_inf,
                "r_kkt": last.r_kkt,
                "pg_inf": last.pg_inf,
                "fw_gap": last.fw_gap,
                "fw_gap_per_variable": last.fw_gap_per_variable,
                "iterations": last.iterations,
                "nfev": last.nfev,
                "ngev": last.ngev,
                "backtracks": last.backtracks,
                "elapsed_sec": last.elapsed_sec,
                "converged": last.converged,
                "status": last.status,
            }
        )
        for row in last.history:
            all_history.append({**row, "stage": float(stage), "mu": float(mu)})

    assert last is not None
    return SPGResult(
        x=last.x,
        objective=last.objective,
        gradient=last.gradient,
        q_inf=last.q_inf,
        r_kkt=last.r_kkt,
        pg_inf=last.pg_inf,
        fw_gap=last.fw_gap,
        fw_gap_per_variable=last.fw_gap_per_variable,
        iterations=int(totals["iterations"]),
        nfev=int(totals["nfev"]),
        ngev=int(totals["ngev"]),
        backtracks=int(totals["backtracks"]),
        elapsed_sec=float(totals["elapsed"]),
        converged=last.converged,
        all_stages_converged=all(bool(s["converged"]) for s in stages),
        status=last.status,
        history=all_history,
        stages=stages,
    )


def per_candidate_certificate(model: GraphImageModel, result: SPGResult) -> float:
    """Exact computable bound on (F_0(x)-F_0*)/m, delta fixed."""
    if model.n_variables == 0:
        return 0.0
    smoothing_exact = (
        model.nonsmooth_data_value(result.x) - result.objective if model.data_term else 0.0
    )
    smoothing_exact = max(float(smoothing_exact), 0.0)
    return float((smoothing_exact + result.fw_gap) / model.n_variables)


def uniform_per_candidate_certificate(model: GraphImageModel, result: SPGResult) -> float:
    """Uniform (usually looser) bound mu*mean(w) + FW-gap/m."""
    smoothing = model.mu * model.mean_weight if model.data_term else 0.0
    return float(smoothing + result.fw_gap_per_variable)
