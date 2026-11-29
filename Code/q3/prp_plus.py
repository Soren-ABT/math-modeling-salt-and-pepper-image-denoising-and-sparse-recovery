"""带三重保护的 PRP+ 内层求解器（指南 §11）。

单阶段求解：固定 mu 下从 x_start 出发，迭代直至：
  - gap_rel <= 目标档位（原 LASSO 证书）→ GLOBAL_SUCCESS
  - ||g||_2 <= gamma_stage*mu            → STAGE_SOLVED
  - 阶段迭代数 / 全局预算耗尽            → MAX_ITER_STAGE / BUDGET_EXIT
  - 停滞：连续 2×stagnation_window 步无显著下降（第 1 个窗口末强制重启一次）
                                          → STAGNATED
  - 强 Wolfe 失败且最速下降重试仍失败    → LS_FAILED

方向三重保护（充分下降 / 角度 / 周期重启）；每个接受步满足强 Wolfe；
x/r/atr/h/g 恒属同一迭代点；跨阶段历史不继承。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .certificates import Certificate, kkt_residual, lasso_certificate
from .line_search import SmoothLine, strong_wolfe_search
from .objectives import smooth_eval
from .runtime import Budget, IterLog, PhaseTimer, TierTracker

_EPS = np.finfo(np.float64).eps

STAGE_SOLVED = "STAGE_SOLVED"
GLOBAL_SUCCESS = "GLOBAL_SUCCESS"
MAX_ITER_STAGE = "MAX_ITER_STAGE"
STAGNATED = "STAGNATED"
LS_FAILED = "LS_FAILED"
BUDGET_EXIT = "BUDGET_EXIT"


@dataclass(frozen=True)
class DirectionInfo:
    direction: np.ndarray
    beta: float
    restarted: bool
    reason: str
    cosine: float
    descent_ratio: float


def safeguarded_prp_direction(
    g_new: np.ndarray,
    g_old: np.ndarray,
    d_old: np.ndarray,
    inner_iter: int,
    descent_eta: float = 1.0e-4,
    angle_eta: float = 1.0e-3,
    restart_period: int = 50,
    angle_protect: bool = True,
) -> DirectionInfo:
    """指南 §11.1-11.2。任一保护失败、方向非有限或零范数 → 重启为最速下降。"""
    gg_old = float(g_old @ g_old)
    gg_new = float(g_new @ g_new)
    denom_floor = 100.0 * _EPS * max(1.0, gg_new)

    if inner_iter % restart_period == 0:
        return DirectionInfo(-g_new, 0.0, True, "periodic", 1.0, 1.0)
    if gg_old <= denom_floor or gg_new == 0.0:
        return DirectionInfo(-g_new, 0.0, True, "tiny_gradient", 1.0, 1.0)

    y = g_new - g_old
    beta = max(0.0, float(g_new @ y) / gg_old)
    d = -g_new + beta * d_old
    gd = float(g_new @ d)
    dnorm = float(np.linalg.norm(d))
    gnorm = np.sqrt(gg_new)

    if not (np.isfinite(beta) and np.all(np.isfinite(d)) and dnorm > 0.0):
        return DirectionInfo(-g_new, 0.0, True, "nonfinite", 1.0, 1.0)

    cosine = -gd / (gnorm * dnorm)
    descent_ratio = -gd / gg_new
    if gd > -descent_eta * gg_new:
        return DirectionInfo(-g_new, 0.0, True, "descent", 1.0, 1.0)
    if angle_protect and cosine < angle_eta:
        return DirectionInfo(-g_new, 0.0, True, "angle", 1.0, 1.0)
    return DirectionInfo(d, float(beta), False, "none", float(cosine), float(descent_ratio))


@dataclass
class StageState:
    """同一迭代点的完整状态。"""

    x: np.ndarray
    r: np.ndarray
    atr: np.ndarray
    h: np.ndarray
    f_smooth: float
    g: np.ndarray
    mu: float


@dataclass
class StageResult:
    status: str
    state: StageState
    cert: Certificate | None
    inner_iterations: int
    restart_counts: dict
    ls_evals: int
    ls_failures: int
    stagnation_restarts: int
    reason: str = ""
    kkt_abs: float = float("nan")
    kkt_rel: float = float("nan")


def _opts(cfg_prp: dict, cfg_ls: dict) -> dict:
    o = {
        "max_iter": int(cfg_prp.get("max_iter_per_stage", 5000)),
        "gamma": float(cfg_prp.get("gamma_stage", 1.0)),
        "stag_window": int(cfg_prp.get("stagnation_window", 20)),
        "stag_ftol": float(cfg_prp.get("stagnation_ftol", 1.0e-14)),
        "restart_period": int(cfg_prp.get("periodic_restart", 50)),
        "eta_d": float(cfg_prp.get("descent_eta", 1.0e-4)),
        "eta_th": float(cfg_prp.get("angle_eta", 1.0e-3)),
        "angle_protect": bool(cfg_prp.get("angle_protect", True)),
        "use_bb_init": bool(cfg_prp.get("use_bb_init", True)),
        "c1": float(cfg_ls.get("c1", 1.0e-4)),
        "c2": float(cfg_ls.get("c2", 0.1)),
        "expansion": float(cfg_ls.get("expansion", 2.0)),
        "alpha_min": float(cfg_ls.get("alpha_min", 1.0e-16)),
        "alpha_max": float(cfg_ls.get("alpha_max", 1.0e8)),
        "max_bracket": int(cfg_ls.get("max_bracket_iter", 40)),
        "max_zoom": int(cfg_ls.get("max_zoom_iter", 40)),
        "interval_tol": float(cfg_ls.get("interval_tol", 1.0e-14)),
    }
    return o


def run_inner_stage(
    op,
    b: np.ndarray,
    lam: float,
    mu: float,
    x_start: np.ndarray,
    *,
    opts: dict,
    target_gap_rel: float,
    warm_r: np.ndarray | None = None,
    warm_atr: np.ndarray | None = None,
    tiers: TierTracker | None = None,
    iterlog: IterLog | None = None,
    timer: PhaseTimer | None = None,
    budget: Budget | None = None,
    kind: str = "sqrt",
    seed: int = 0,
    stage: int = 0,
    global_iter_start: int = 0,
    run_id: str = "",
) -> StageResult:
    """固定 mu 的内层求解。x_start 已经外层挑选（与 0 比较取 F_mu 较小者）。"""
    x = np.array(x_start, dtype=np.float64, copy=True)
    if warm_r is not None and warm_atr is not None:
        r0 = np.array(warm_r, copy=True)
        ev0 = smooth_eval(op, x, b, lam, mu, residual=r0, atr=warm_atr, kind=kind)
    else:
        if np.any(x != 0.0):
            r0 = op.matvec(x) - b
            ev0 = smooth_eval(op, x, b, lam, mu, residual=r0, kind=kind)
        else:
            # x=0：r=-b，atr=-A^T b 需要一次 A^T
            r0 = -b.copy()
            ev0 = smooth_eval(op, x, b, lam, mu, residual=r0, kind=kind)
    st = StageState(
        x=x, r=ev0.residual, atr=ev0.atr, h=ev0.h, f_smooth=ev0.value, g=ev0.grad, mu=mu
    )

    max_iter = int(opts["max_iter"])
    gamma = opts["gamma"]
    stag_window = opts["stag_window"]
    stag_ftol = opts["stag_ftol"]
    restart_period = opts["restart_period"]
    eta_d, eta_th = opts["eta_d"], opts["eta_th"]
    angle_protect = opts["angle_protect"]
    use_bb_init = opts["use_bb_init"]
    c1, c2 = opts["c1"], opts["c2"]
    expansion = opts["expansion"]
    alpha_min, alpha_max = opts["alpha_min"], opts["alpha_max"]
    max_bracket, max_zoom, interval_tol = (
        opts["max_bracket"],
        opts["max_zoom"],
        opts["interval_tol"],
    )

    restart_counts = {
        k: 0 for k in ["periodic", "descent", "angle", "tiny_gradient", "nonfinite", "stagnation"]
    }
    ls_evals_total = 0
    ls_failures = 0
    stagnation_restarts = 0
    stall = 0  # 连续无显著下降步数
    restart_issued = False  # 本次停滞段是否已强制重启

    g_old = None
    d_old = None
    alpha_prev: float | None = None
    bb_s = None
    bb_y = None
    # 上一被接受步的元数据（供下一行日志）
    last = {
        "alpha": float("nan"),
        "beta": float("nan"),
        "cosine": float("nan"),
        "dratio": float("nan"),
        "restart": 0,
        "reason": "none",
        "ls_status": "none",
    }

    for k in range(max_iter):
        g = st.g
        cert = lasso_certificate(
            st.x, st.r, st.atr, b, lam, roundoff_factor=100.0, dual_feas_rel_tol=1.0e-12
        )
        kkt_a, kkt_r = kkt_residual(st.x, st.atr, lam)
        grad_n2 = float(g @ g)
        snap = op.snapshot()
        elapsed = timer.total() if timer is not None else float("nan")

        if tiers is not None:
            crossed = tiers.update(
                st.x,
                st.r,
                cert.gap_rel,
                cert.gap,
                cert.primal,
                mu,
                stage,
                global_iter_start + k,
                elapsed,
                snap["pair_equivalents"],
                snap["A_calls"],
                snap["AT_calls"],
            )
            tier_now = crossed[0] if crossed else None
        else:
            tier_now = None

        if iterlog is not None:
            row = {
                "run_id": run_id,
                "seed": seed,
                "stage": stage,
                "inner_iter": k,
                "global_iter": global_iter_start + k,
                "mu": mu,
                "lambda": lam,
                "F_mu": st.f_smooth,
                "P": cert.primal,
                "D": cert.dual,
                "gap": cert.gap,
                "gap_rel": cert.gap_rel,
                "grad_norm2": grad_n2,
                "kkt_abs": kkt_a,
                "kkt_rel": kkt_r,
                "dual_scale": cert.scale,
                "dual_feas_inf": cert.dual_feas_inf,
                "A_calls": snap["A_calls"],
                "AT_calls": snap["AT_calls"],
                "core_A_calls": snap["A_calls"],
                "cert_A_calls": 0,
                "pair_equivalents": snap["pair_equivalents"],
                "macs": snap["macs"],
                "alpha": last["alpha"],
                "beta": last["beta"],
                "direction_cosine": last["cosine"],
                "descent_ratio": last["dratio"],
                "restart": last["restart"],
                "restart_reason": last["reason"],
                "line_search_evals": ls_evals_total,
                "line_search_status": last["ls_status"],
                "tier": tier_now,
            }
            if timer is not None:
                row["elapsed_total"] = timer.total()
                row["elapsed_core"] = timer.core_ns / 1e9
                row["elapsed_certificate"] = timer.cert_ns / 1e9
            iterlog.push(row)

        # ---------- 停止判定 ----------
        if stall >= 2 * stag_window:
            return StageResult(
                STAGNATED,
                st,
                cert,
                k + 1,
                restart_counts,
                ls_evals_total,
                ls_failures,
                stagnation_restarts,
                "stagnation_2w",
                kkt_a,
                kkt_r,
            )
        if cert.gap_rel <= target_gap_rel:
            return StageResult(
                GLOBAL_SUCCESS,
                st,
                cert,
                k + 1,
                restart_counts,
                ls_evals_total,
                ls_failures,
                stagnation_restarts,
                "gap_target",
                kkt_a,
                kkt_r,
            )
        if grad_n2 <= (gamma * mu) ** 2:
            return StageResult(
                STAGE_SOLVED,
                st,
                cert,
                k + 1,
                restart_counts,
                ls_evals_total,
                ls_failures,
                stagnation_restarts,
                "gradient_threshold",
                kkt_a,
                kkt_r,
            )
        if budget is not None:
            bd = budget.expired(global_iter_start + k + 1, snap["pair_equivalents"])
            if bd is not None:
                return StageResult(
                    BUDGET_EXIT,
                    st,
                    cert,
                    k + 1,
                    restart_counts,
                    ls_evals_total,
                    ls_failures,
                    stagnation_restarts,
                    bd,
                    kkt_a,
                    kkt_r,
                )

        # ---------- 方向 ----------
        force_steepest = (stall >= stag_window and not restart_issued) or k == 0 or g_old is None
        if force_steepest:
            d = -g.copy()
            beta_used, cos_used, drat_used = 0.0, 1.0, 1.0
            reason_used = "none"
            if stall >= stag_window:
                restart_issued = True
                stagnation_restarts += 1
                restart_counts["stagnation"] += 1
                reason_used = "stagnation"
        else:
            dinfo = safeguarded_prp_direction(
                g, g_old, d_old, k, eta_d, eta_th, restart_period, angle_protect
            )
            d = dinfo.direction
            beta_used, cos_used, drat_used = dinfo.beta, dinfo.cosine, dinfo.descent_ratio
            reason_used = dinfo.reason
            if dinfo.reason in restart_counts and dinfo.restarted:
                restart_counts[dinfo.reason] += 1
        gd = float(g @ d)
        if gd >= 0.0:
            d = -g.copy()
            gd = float(g @ d)
            restart_counts["descent"] += 1
            reason_used = "descent"
            beta_used, cos_used, drat_used = 0.0, 1.0, 1.0

        # ---------- 强 Wolfe 线搜索（一次 A@d） ----------
        Ad = op.matvec(d)
        ls = SmoothLine(st.x, st.r, d, Ad, lam, mu, kind)
        if alpha_prev is not None:
            alpha_init = float(np.clip(alpha_prev, alpha_min, alpha_max))
        elif use_bb_init and bb_s is not None and bb_y is not None:
            sy = float(bb_s @ bb_y)
            if sy > 1.0e-300 and np.isfinite(sy):
                alpha_init = float(np.clip((bb_s @ bb_s) / sy, alpha_min, alpha_max))
            else:
                alpha_init = 1.0 / (1.0 + lam / mu)
        else:
            alpha_init = 1.0 / (1.0 + lam / mu)
        alpha_init = float(np.clip(alpha_init, alpha_min, alpha_max))

        res = strong_wolfe_search(
            ls,
            st.f_smooth,
            gd,
            alpha_init,
            c1=c1,
            c2=c2,
            expansion=expansion,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            max_bracket_iter=max_bracket,
            max_zoom_iter=max_zoom,
            interval_tol=interval_tol,
        )
        ls_evals_total += ls.evaluations
        ls_status = res.status
        if res.status != "success":
            ls_failures += 1
            d2 = -g.copy()
            gd2 = float(g @ d2)
            if gd2 >= 0.0:
                return StageResult(
                    LS_FAILED,
                    st,
                    cert,
                    k + 1,
                    restart_counts,
                    ls_evals_total,
                    ls_failures,
                    stagnation_restarts,
                    "steepest_not_descent",
                    kkt_a,
                    kkt_r,
                )
            Ad2 = op.matvec(d2)
            ls2 = SmoothLine(st.x, st.r, d2, Ad2, lam, mu, kind)
            res2 = strong_wolfe_search(
                ls2,
                st.f_smooth,
                gd2,
                alpha_init,
                c1=c1,
                c2=c2,
                expansion=expansion,
                alpha_min=alpha_min,
                alpha_max=alpha_max,
                max_bracket_iter=max_bracket,
                max_zoom_iter=max_zoom,
                interval_tol=interval_tol,
            )
            ls_evals_total += ls2.evaluations
            if res2.status != "success":
                return StageResult(
                    LS_FAILED,
                    st,
                    cert,
                    k + 1,
                    restart_counts,
                    ls_evals_total,
                    ls_failures,
                    stagnation_restarts,
                    "steepest_failed",
                    kkt_a,
                    kkt_r,
                )
            d, Ad, ls, res, gd, ls_status = d2, Ad2, ls2, res2, gd2, "retry"
            restart_counts["descent"] += 1
            reason_used = "ls_retry_steepest"
            beta_used, cos_used, drat_used = 0.0, 1.0, 1.0

        # ---------- 新点更新（一次 A^T r_new） ----------
        x_new = res.x
        r_new = res.residual
        ev1 = smooth_eval(op, x_new, b, lam, mu, residual=r_new, kind=kind)
        g_new = ev1.atr + lam * ev1.h
        f_new = ev1.value

        rel_scale = max(1.0, abs(st.f_smooth), abs(f_new))
        if (st.f_smooth - f_new) <= stag_ftol * rel_scale:
            stall += 1
        else:
            stall = 0
            restart_issued = False

        bb_s = x_new - st.x
        bb_y = g_new - g
        alpha_prev = float(res.alpha)

        st = StageState(x=x_new, r=r_new, atr=ev1.atr, h=ev1.h, f_smooth=f_new, g=g_new, mu=mu)
        g_old = g
        d_old = d
        last = {
            "alpha": alpha_prev,
            "beta": beta_used,
            "cosine": cos_used,
            "dratio": drat_used,
            "restart": 1 if reason_used not in ("none", "ls_retry_steepest") else 0,
            "reason": reason_used,
            "ls_status": ls_status,
        }

    return StageResult(
        MAX_ITER_STAGE,
        st,
        None,
        max_iter,
        restart_counts,
        ls_evals_total,
        ls_failures,
        stagnation_restarts,
        "max_iter_stage",
        kkt_a,
        kkt_r,
    )
