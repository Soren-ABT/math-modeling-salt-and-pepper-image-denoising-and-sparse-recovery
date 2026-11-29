"""自适应 μ 延拓控制器与外层闭环（指南 §12, §17）。

- mu0 = lambda（实算值，不硬编码量级）
- 延拓只改变 μ，λ 全程固定
- 每阶段开始取 {上一阶段解, 0} 中 F_mu 较小者（外层有界性成为算法性质）
- 可靠阶段门控 → 两点/多点回归估计幂律 p → 截断预测步长；
  不可靠时回退固定 0.2 倍。
- 最终成功只由原 LASSO 对偶间隙判定。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .certificates import (
    bound_at_smooth_min,
    gap_decomposition,
    lasso_certificate,
)
from .prp_plus import (
    GLOBAL_SUCCESS,
    MAX_ITER_STAGE,
    STAGE_SOLVED,
    STAGNATED,
    StageResult,
    StageState,
    run_inner_stage,
)
from .prp_plus import (
    _opts as _stage_opts,
)
from .runtime import Budget, IterLog, PhaseTimer, TierTracker

_GAP_IDENTITY_REL_GATE = 1.0e-9


@dataclass
class PrpRunResult:
    status: str  # GLOBAL_SUCCESS | FAILED_*
    reason: str
    x_final: np.ndarray | None
    cert_final: dict | None
    final_mu: float | None
    n_stages: int
    total_iterations: int
    stage_summaries: list = field(default_factory=list)
    tiers: dict = field(default_factory=dict)
    total_restarts: dict = field(default_factory=dict)
    total_ls_evals: int = 0
    total_ls_failures: int = 0
    elapsed_total: float = float("nan")


# ---------------------------------------------------------------- 幂律估计
def two_point_power(mu_hi: float, G_hi: float, mu_lo: float, G_lo: float):
    """p = (log G_lo - log G_hi) / (log mu_lo - log mu_hi)，要求 mu 严格递减。"""
    if not (mu_hi > mu_lo > 0.0 and G_hi > 0.0 and G_lo > 0.0):
        return None
    if G_lo >= G_hi:
        return None  # 非递减 → 不使用两点斜率（§12.4）
    return (math.log(G_lo) - math.log(G_hi)) / (math.log(mu_lo) - math.log(mu_hi))


def _get(p, key, default=None):
    """历史条目是 dict（阶段 summary）。"""
    return p[key] if isinstance(p, dict) else getattr(p, key, default)


def regression_power(points, window: int = 3):
    """对最近 min(window, len) 个点回归 log G = a + p log mu。返回 (p, R2)。"""
    pts = points[-window:]
    if len(pts) < 3:
        return None
    lg_mu = np.array([math.log(_get(p, "mu")) for p in pts])
    lg_G = np.array([math.log(_get(p, "G")) for p in pts])
    if np.ptp(lg_mu) < 1.0e-300:
        return None
    coef = np.polyfit(lg_mu, lg_G, 1)
    p, a = float(coef[0]), float(coef[1])
    pred = a + p * lg_mu
    ss_res = float(np.sum((lg_G - pred) ** 2))
    ss_tot = float(np.sum((lg_G - lg_G.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return p, r2


# ---------------------------------------------------------------- 控制器
class MuController:
    """基于可靠阶段历史的自适应 μ 选择（含门控与回退原因记录）。"""

    def __init__(self, cfg_mu: dict, target_gap_rel: float):
        self.enabled = bool(cfg_mu.get("enabled", True))
        self.min_valid = int(cfg_mu.get("min_valid_stages", 2))
        self.reg_window = int(cfg_mu.get("regression_window", 3))
        self.p_ratio_max = float(cfg_mu.get("perturbation_ratio_max", 0.10))
        self.p_min = float(cfg_mu.get("p_min_numeric", 0.25))
        self.p_max = float(cfg_mu.get("p_max_numeric", 3.0))
        self.q_min = float(cfg_mu.get("q_min", 0.05))
        self.q_max = float(cfg_mu.get("q_max", 0.50))
        self.r2_min = float(cfg_mu.get("r2_min", 0.95))
        self.fallback = 0.2
        self.target_gap_rel = target_gap_rel
        self.history: list = []  # valid stage markers: dict(mu, G, P, ...)
        self.last_reason = "none"

    def _valid(self, stage: dict) -> bool:
        if stage["status"] != STAGE_SOLVED:
            return False
        G = stage.get("G", 0.0)
        if not (G > 0.0 and np.isfinite(G)):
            return False
        if stage.get("identity_rel_error", 1.0) > _GAP_IDENTITY_REL_GATE:
            return False
        if stage.get("perturbation_ratio", 1.0) > self.p_ratio_max:
            return False
        hist = self.history
        if hist and stage["mu"] >= hist[-1]["mu"]:
            return False  # μ 未严格下降
        if hist and stage["G"] >= hist[-1]["G"]:
            return False  # 间隙未下降 → 不用两点斜率
        return True

    def next_mu(self, stage: dict) -> float:
        """输入当前阶段 summary（含 mu/G/P/status/...），返回下一阶段 μ。

        可靠阶段才进入幂律预测（两点/多点回归 + R² 门控），预测经
        [q_min, q_max]·μ 截断；不可靠自动回退固定 0.2 倍。
        fallback_reason 枚举见指南 §20.2。
        """
        mu = float(stage["mu"])
        G = float(stage.get("G", 0.0))
        P = float(stage.get("P", 0.0))

        def fallback(reason: str) -> float:
            stage["fallback_reason"] = reason
            stage.setdefault("p_used", None)
            stage.setdefault("p_R2", None)
            stage.setdefault("mu_predicted", None)
            stage["mu_next"] = self.fallback * mu
            return self.fallback * mu

        if not self.enabled:
            return fallback("controller_disabled")
        if not self._valid(stage):
            if stage["status"] != STAGE_SOLVED:
                return fallback("inner_not_solved")
            if (
                not (G > 0.0 and np.isfinite(G))
                or stage.get("identity_rel_error", 1.0) > _GAP_IDENTITY_REL_GATE
            ):
                return fallback("perturbation_too_large")
            if stage.get("perturbation_ratio", 1.0) > self.p_ratio_max:
                return fallback("perturbation_too_large")
            return fallback("nondecreasing_gap")

        self.history.append(stage)
        hist = self.history

        eps_abs = self.target_gap_rel * max(1.0, P)
        p_used = None
        r2_used = None
        reason_clip = "none"
        if len(hist) >= self.reg_window:
            res = regression_power(hist, self.reg_window)
            if res is not None:
                p_used, r2_used = res
                if (
                    not (self.p_min <= p_used <= self.p_max)
                    or not np.isfinite(r2_used)
                    or r2_used < self.r2_min
                ):
                    p_used = None
                    r2_used = None
                    reason_clip = "poor_regression_fit"
        if p_used is None and len(hist) >= self.min_valid:
            p2 = two_point_power(hist[-2]["mu"], hist[-2]["G"], hist[-1]["mu"], hist[-1]["G"])
            if p2 is not None and self.p_min <= p2 <= self.p_max:
                p_used, r2_used = p2, None
                reason_clip = "none"
            elif len(hist) < self.reg_window:
                reason_clip = "invalid_power"
        if p_used is None or not np.isfinite(p_used) or p_used <= 0.0:
            if reason_clip in ("none", "invalid_power"):
                if len(hist) < self.min_valid:
                    reason_clip = "insufficient_history"
                elif reason_clip == "none":
                    reason_clip = "invalid_power"
            return fallback(reason_clip)

        # p>0：G ≈ C·mu^p → 达标所需 mu（仅预测下一阶段，不是证书）
        mu_hat = mu * max((eps_abs / max(G, 1.0e-300)), 1.0e-300) ** (1.0 / p_used)
        if not np.isfinite(mu_hat):
            return fallback("invalid_power")
        mu_next = float(np.clip(mu_hat, self.q_min * mu, self.q_max * mu))
        if abs(mu_hat - mu_next) > 1.0e-12 * mu:
            reason_clip = "prediction_clipped" if reason_clip == "none" else reason_clip
        stage["fallback_reason"] = reason_clip
        stage["p_used"] = p_used
        stage["p_R2"] = r2_used
        stage["mu_predicted"] = mu_hat
        stage["mu_next"] = mu_next
        return mu_next


# ---------------------------------------------------------------- 外层
def _decomp_diag(st: StageState, lam: float, cert_gap: float) -> dict:
    dec = gap_decomposition(st.x, st.r, st.atr, st.h, st.g, lam, st.mu, cert_gap)
    return {
        "B_struct": dec.B_struct,
        "T1": dec.T1,
        "T2": dec.T2,
        "T3": dec.T3,
        "T4": dec.T4,
        "identity_error": dec.identity_error,
        "identity_rel_error": dec.identity_rel_error,
        "perturbation_ratio": dec.perturbation_ratio,
        "cache_error_inf": dec.cache_error_inf,
        "bound_nlam_mu": bound_at_smooth_min(st.x.size, lam, st.mu),
    }


def solve_prp_continuation(
    op,
    b: np.ndarray,
    lam: float,
    cfg: dict,
    *,
    tiers: TierTracker | None = None,
    iterlog: IterLog | None = None,
    timer: PhaseTimer | None = None,
    budget: Budget | None = None,
    kind: str = "sqrt",
    seed: int = 0,
    run_id: str = "",
) -> PrpRunResult:
    """完整外层：mu0=lambda → 阶段循环 → 自适应/固定延拓 → 证书停止。"""
    cfg_prp = cfg["prp"]
    cfg_ls = cfg["line_search"]
    cfg_mu = cfg["mu_controller"]
    cfg_cert = cfg["certificate"]
    opts = _stage_opts(cfg_prp, cfg_ls)
    target_gap_rel = float(cfg_cert["gap_tiers"][-1])
    mu_min = float(cfg_prp.get("mu_min", 1.0e-12))
    max_stages = int(cfg_prp.get("max_stages", 12))
    fallback = float(cfg_prp.get("fallback_ratio", 0.2))
    max_unsolved = int(cfg_prp.get("max_unsolved_stages", 3))
    mu0_mode = cfg_prp.get("mu0_mode", "lambda")
    use_warm = bool(cfg_prp.get("use_warm_start", True))
    tiny = float(cfg_cert.get("tiny", 1.0e-30))

    controller = MuController(cfg_mu, target_gap_rel)
    controller.fallback = fallback

    if mu0_mode == "lambda":
        mu = float(lam)
    elif mu0_mode == "custom":
        mu = float(cfg_prp.get("mu0_value", lam))
    else:
        raise ValueError(f"unknown mu0_mode {mu0_mode}")
    # Huber 证书预算匹配口径（指南 §8.3）：mu_H = 4·phi^{-5/2}·mu_sq ≈ 1.20113033·mu_sq
    huber_scale = (
        float(cfg.get("smoothing", {}).get("huber_scale", 1.20113033)) if kind == "huber" else 1.0
    )
    mu = mu * huber_scale

    if tiers is None:
        tiers = TierTracker(cfg_cert["gap_tiers"])
    b2 = 0.5 * float(b @ b)  # F_mu(0) 对两种光滑都是 ½||b||²

    x_prev = np.zeros(op.n, dtype=np.float64)
    prev_state: StageState | None = None  # 缓存的 (r, atr) 供暖启动复用
    stage_summaries: list = []
    total_restarts = {}
    total_ls_evals = 0
    total_ls_failures = 0
    total_iter = 0
    unsolved_streak = 0
    final_state: StageState | None = None
    final_cert = None
    status = "FAILED"
    reason = "max_stages"
    final_mu = None

    for stage in range(max_stages):
        mu = float(mu)
        # ---- 阶段初值：{x_prev, 0} 中 F_mu 较小者（外层有界性的代码保证）----
        if not use_warm or stage == 0 or prev_state is None:
            x_start = np.zeros(op.n, dtype=np.float64)
            warm_r = warm_atr = None
            if stage == 0:
                # x_prev == 0
                pass
        else:
            # 暖启动：x_prev 与 0 比较（r/atr 缓存在 prev_state，同一 x 依然有效）
            ev_w = smooth_eval_light(op, prev_state, b, lam, mu, kind)
            if ev_w <= b2:
                x_start = prev_state.x
                warm_r, warm_atr = prev_state.r, prev_state.atr
            else:
                x_start = np.zeros(op.n, dtype=np.float64)
                warm_r = warm_atr = None

        res: StageResult = run_inner_stage(
            op,
            b,
            lam,
            mu,
            x_start,
            opts=opts,
            target_gap_rel=target_gap_rel,
            warm_r=warm_r,
            warm_atr=warm_atr,
            tiers=tiers,
            iterlog=iterlog,
            timer=timer,
            budget=budget,
            kind=kind,
            seed=seed,
            stage=stage,
            global_iter_start=total_iter,
            run_id=run_id,
        )
        st = res.state
        total_iter += res.inner_iterations
        for key, val in res.restart_counts.items():
            total_restarts[key] = total_restarts.get(key, 0) + val
        total_ls_evals += res.ls_evals
        total_ls_failures += res.ls_failures

        # ---- 阶段级诊断与日志 ----
        cert = (
            res.cert
            if res.cert is not None
            else lasso_certificate(st.x, st.r, st.atr, b, lam, tiny=tiny)
        )
        dec = _decomp_diag(st, lam, cert.gap)
        kkt = (res.kkt_abs, res.kkt_rel)
        snap = op.snapshot()
        summary = {
            "stage": stage,
            "mu": mu,
            "lambda": lam,
            "mu_nominal": mu / huber_scale if huber_scale != 1.0 else mu,
            "huber_scale": huber_scale,
            "P": cert.primal,
            "D": cert.dual,
            "G": cert.gap,
            "gap_rel": cert.gap_rel,
            "F_mu": st.f_smooth,
            "grad_norm2": float(st.g @ st.g),
            "kkt_abs": kkt[0],
            "kkt_rel": kkt[1],
            "dual_scale": cert.scale,
            "dual_feas_inf": cert.dual_feas_inf,
            "B_struct": dec["B_struct"],
            "T1": dec["T1"],
            "T2": dec["T2"],
            "T3": dec["T3"],
            "T4": dec["T4"],
            "identity_error": dec["identity_error"],
            "identity_rel_error": dec["identity_rel_error"],
            "perturbation_ratio": dec["perturbation_ratio"],
            "cache_error_inf": dec["cache_error_inf"],
            "bound_nlam_mu": dec["bound_nlam_mu"],
            "status": res.status,
            "reason": res.reason,
            "iterations": res.inner_iterations,
            "ls_evals": res.ls_evals,
            "ls_failures": res.ls_failures,
            "restarts": dict(res.restart_counts),
            "A_calls": snap["A_calls"],
            "AT_calls": snap["AT_calls"],
            "pair_equivalents": snap["pair_equivalents"],
            "macs": snap["macs"],
            "elapsed": timer.total() if timer is not None else float("nan"),
        }
        if timer is not None:
            summary["wall_total"] = timer.total()
            summary["wall_certificate"] = timer.cert_ns / 1e9
            summary["wall_line_search"] = timer.core_ns / 1e9
        stage_summaries.append(summary)

        if res.status == GLOBAL_SUCCESS:
            status = "GLOBAL_SUCCESS"
            reason = "gap_target"
            final_state = st
            final_cert = {
                "P": cert.primal,
                "D": cert.dual,
                "gap": cert.gap,
                "gap_rel": cert.gap_rel,
                "kkt_abs": kkt[0],
                "kkt_rel": kkt[1],
            }
            final_mu = mu
            break

        if res.status != STAGE_SOLVED:
            if res.status == "BUDGET_EXIT":
                status = "BUDGET_EXIT"
                reason = res.reason
                final_state = st
                final_cert = {
                    "P": cert.primal,
                    "D": cert.dual,
                    "gap": cert.gap,
                    "gap_rel": cert.gap_rel,
                }
                final_mu = mu
                break
            if res.status in (MAX_ITER_STAGE, STAGNATED) and unsolved_streak < max_unsolved:
                # pilot（n=4096）实测：深层 μ 阶段可单次 >30k 迭代仍未到
                # ||g||<=γμ；硬性判失败使 3/5 种子整体失败。依 pilot 冻结策略：
                # 允许有限次“未解阶段”以固定 0.2 倍延拓（证书/门控语义不变）。
                unsolved_streak += 1
                mu_next = fallback * mu
                summary["fallback_reason"] = "inner_not_solved"
                summary["mu_next"] = mu_next
                if mu_next < mu_min:
                    status = "MU_FLOOR"
                    reason = "mu_min_reached_without_certificate"
                    final_state = st
                    final_cert = {
                        "P": cert.primal,
                        "D": cert.dual,
                        "gap": cert.gap,
                        "gap_rel": cert.gap_rel,
                    }
                    final_mu = mu
                    break
                prev_state = st
                x_prev = st.x
                mu = mu_next
                continue
            status = "FAILED_STAGE"
            reason = f"{res.status}:{res.reason}"
            final_state = st
            final_cert = {
                "P": cert.primal,
                "D": cert.dual,
                "gap": cert.gap,
                "gap_rel": cert.gap_rel,
            }
            final_mu = mu
            break

        unsolved_streak = 0
        # ---- 控制器（有效阶段入史并预测；否则 0.2 回退）----
        mu_next = controller.next_mu(summary)
        if mu_next < mu_min:
            status = "MU_FLOOR"
            reason = "mu_min_reached_without_certificate"
            final_state = st
            final_cert = {
                "P": cert.primal,
                "D": cert.dual,
                "gap": cert.gap,
                "gap_rel": cert.gap_rel,
            }
            final_mu = mu
            break
        prev_state = st
        x_prev = st.x
        mu = mu_next
        # 跨阶段：共轭历史/BB/线搜索区间全部在 run_inner_stage 内新建，天然清空

    else:
        status = "MAX_STAGES"
        reason = "max_stages_without_certificate"

    return PrpRunResult(
        status=status,
        reason=reason,
        x_final=final_state.x if final_state is not None else None,
        cert_final=final_cert,
        final_mu=final_mu,
        n_stages=len(stage_summaries),
        total_iterations=total_iter,
        stage_summaries=stage_summaries,
        tiers={t: tiers.checkpoints[t] for t in tiers.checkpoints},
        total_restarts=total_restarts,
        total_ls_evals=total_ls_evals,
        total_ls_failures=total_ls_failures,
        elapsed_total=timer.total() if timer is not None else float("nan"),
    )


def smooth_eval_light(op, state: StageState, b, lam, mu, kind: str) -> float:
    """用缓存的 r/atr 重算 F_mu(x)（同一 x、新 μ，零矩阵乘）。"""
    from .objectives import smooth_eval

    ev = smooth_eval(op, state.x, b, lam, mu, residual=state.r, atr=state.atr, kind=kind)
    return ev.value
