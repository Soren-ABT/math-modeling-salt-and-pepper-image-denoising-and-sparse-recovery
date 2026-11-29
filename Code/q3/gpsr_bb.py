"""GPSR-BB（非单调）基线 Python 端口（指南 §14）。

变量分裂 x = u - v, u,v >= 0；BB1 步长 + 非单调 Armijo(M=10)；
停止规则换成与 PRP 完全相同的原 LASSO 严格对偶间隙（主停止），
原 GPSR 的投影梯度停止量作为附加日志保存；关闭 debias。
梯度需要的 r/atr 全部缓存：每迭代 1 次 A(d_u-d_v) + 1 次 A^T r。
"""

from __future__ import annotations

import numpy as np

from .certificates import kkt_residual, lasso_certificate
from .runtime import Budget, IterLog, PhaseTimer, TierTracker


def solve_gpsr_bb(
    op,
    op_cert,
    b: np.ndarray,
    lam: float,
    cfg: dict,
    *,
    tiers: TierTracker | None = None,
    iterlog: IterLog | None = None,
    timer: PhaseTimer | None = None,
    budget: Budget | None = None,
    seed: int = 0,
    run_id: str = "",
) -> dict:
    cfg_g = cfg["gpsr"]
    cfg_cert = cfg["certificate"]
    target = float(cfg_cert["gap_tiers"][-1])
    max_iter = int(cfg_g.get("max_iter", 30000))
    M = int(cfg_g.get("nonmonotone_window", 10))
    bb_min = float(cfg_g.get("bb_alpha_min", 1.0e-12))
    bb_max = float(cfg_g.get("bb_alpha_max", 1.0e12))
    c1 = float(cfg_g.get("c1", 1.0e-4))
    rho_ls = float(cfg_g.get("ls_backtrack", 0.5))
    ls_max = int(cfg_g.get("ls_max", 80))
    eta_gd = float(cfg_g.get("eta_proj_gd", 1.0e-30))

    n = op.n
    u = np.zeros(n, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    # r = A(u-v) - b = -b；atr 单独算一次（初始，计入 core）
    r = -b.copy()
    atr = op.rmatvec(r)
    Q = 0.5 * float(r @ r) + lam * float(u.sum() + v.sum())
    Q_hist = [Q]
    alpha = 1.0
    g_u_old = g_v_old = None
    su = sv = None
    kkt_a = kkt_r = float("nan")
    ls_total = 0
    ls_backtracks = 0

    status, reason = "MAX_ITER", "max_iter"
    final_x = None
    cert_final = None
    iters_done = 0
    x = u - v
    cert = None
    rx = r
    atrx = atr

    def row(kk, xx, rr, atrr, cc, pg_norm, extra=None):
        if iterlog is None:
            return
        snap = op.snapshot()
        rowd = {
            "run_id": run_id,
            "seed": seed,
            "stage": -1,
            "inner_iter": kk,
            "global_iter": kk,
            "mu": 0.0,
            "lambda": lam,
            "F_mu": float("nan"),
            "P": cc.primal,
            "D": cc.dual,
            "gap": cc.gap,
            "gap_rel": cc.gap_rel,
            "grad_norm2": pg_norm,
            "kkt_abs": kkt_a,
            "kkt_rel": kkt_r,
            "dual_scale": cc.scale,
            "dual_feas_inf": cc.dual_feas_inf,
            "A_calls": snap["A_calls"],
            "AT_calls": snap["AT_calls"],
            "core_A_calls": snap["A_calls"],
            "cert_A_calls": 0,
            "pair_equivalents": snap["pair_equivalents"],
            "macs": snap["macs"],
            "alpha": alpha,
            "beta": float("nan"),
            "direction_cosine": float("nan"),
            "descent_ratio": float("nan"),
            "restart": 0,
            "restart_reason": "none",
            "line_search_evals": ls_total,
            "line_search_status": "none",
        }
        if timer is not None:
            rowd["elapsed_total"] = timer.total()
            rowd["elapsed_core"] = timer.core_ns / 1e9
            rowd["elapsed_certificate"] = timer.cert_ns / 1e9
        if extra:
            rowd.update(extra)
        iterlog.push(rowd)

    for k in range(max_iter):
        x = u - v
        # ---- 证书（r/atr 均为当前点缓存，零额外矩阵乘）----
        cert = lasso_certificate(x, r, atr, b, lam)
        kkt_a, kkt_r = kkt_residual(x, atr, lam)
        # 原 GPSR 停止量（附加日志，非主停止）
        gu = atr + lam
        gv = -atr + lam
        pg_norm = float(np.linalg.norm(np.minimum(u, -gu)) + np.linalg.norm(np.minimum(v, -gv)))
        if tiers is not None:
            snap = op.snapshot()
            crossed = tiers.update(
                x,
                r,
                cert.gap_rel,
                cert.gap,
                cert.primal,
                0.0,
                -1,
                k,
                timer.total() if timer is not None else float("nan"),
                snap["pair_equivalents"],
                snap["A_calls"],
                snap["AT_calls"],
            )
            tier_now = crossed[0] if crossed else None
        else:
            tier_now = None
        row(k, x, r, atr, cert, pg_norm, extra={"tier": tier_now})
        if cert.gap_rel <= target:
            status, reason = "SUCCESS", "gap_target"
            final_x = x.copy()
            cert_final = {
                "P": cert.primal,
                "D": cert.dual,
                "gap": cert.gap,
                "gap_rel": cert.gap_rel,
                "kkt_abs": kkt_a,
                "kkt_rel": kkt_r,
            }
            iters_done = k + 1
            break
        if budget is not None:
            snap = op.snapshot()
            bd = budget.expired(k + 1, snap["pair_equivalents"])
            if bd is not None:
                status, reason = "BUDGET_EXIT", bd
                final_x = x.copy()
                cert_final = {
                    "P": cert.primal,
                    "D": cert.dual,
                    "gap": cert.gap,
                    "gap_rel": cert.gap_rel,
                }
                iters_done = k + 1
                break

        # ---- BB1 步长（s/z 为实际接受步，y 为相邻梯度差）----
        alpha = alpha
        if (
            k >= 1
            and su is not None
            and sv is not None
            and g_u_old is not None
            and g_v_old is not None
        ):
            ss = float(su @ su + sv @ sv)
            syv = float(su @ (gu - g_u_old) + sv @ (gv - g_v_old))
            if syv > 1.0e-300 and np.isfinite(syv):
                alpha = float(np.clip(ss / syv, bb_min, bb_max))
            else:
                alpha = 1.0

        # ---- 投影方向（BB α 失效时折半至取得实质下降）----
        found_dir = False
        for _try in range(40):
            up = np.maximum(u - alpha * gu, 0.0)
            vp = np.maximum(v - alpha * gv, 0.0)
            du = up - u
            dv = vp - v
            gd = float(gu @ du + gv @ dv)
            scale_gd = max(float(gu @ gu + gv @ gv), 1.0e-30)
            if gd <= -eta_gd * scale_gd:
                found_dir = True
                break
            alpha *= 0.5
        if not found_dir:
            du = np.maximum(u - alpha * gu, 0.0) - u
            dv = np.maximum(v - alpha * gv, 0.0) - v
            dnorm = float(np.linalg.norm(du) + np.linalg.norm(dv))
            if dnorm <= 1.0e-300:
                status, reason = "SUCCESS", "fixed_point"
            else:
                status, reason = "FAILED", "bb_fallback_exhausted"
            final_x = (u - v).copy()
            cert_final = {
                "P": cert.primal,
                "D": cert.dual,
                "gap": cert.gap,
                "gap_rel": cert.gap_rel,
                "kkt_abs": kkt_a,
                "kkt_rel": kkt_r,
            }
            iters_done = k + 1
            break

        # ---- 非单调 Armijo 线搜索（q=A(du-dv) 一次）----
        q = op.matvec(du - dv)
        qn2 = float(q @ q)
        Qmax = max(Q_hist[-M:])
        lam_ls = 1.0
        ls_back = 0
        while lam_ls >= 1e-12:
            trial = Q + lam_ls * gd + 0.5 * lam_ls * lam_ls * qn2
            if trial <= Qmax + c1 * lam_ls * gd:
                break
            lam_ls *= rho_ls
            ls_back += 1
            if ls_back > ls_max:
                break
        ls_total += ls_back + 1
        if ls_back > ls_max:
            status, reason = "FAILED", "line_search"
            final_x = x.copy()
            iters_done = k + 1
            break

        # ---- 更新（r 增量更新；A^T r 一次）----
        g_u_old, g_v_old = gu, gv
        u_new = u + lam_ls * du
        v_new = v + lam_ls * dv
        r_new = r + lam_ls * q
        atr_new = op.rmatvec(r_new)
        Q_new = 0.5 * float(r_new @ r_new) + lam * float(u_new.sum() + v_new.sum())
        if not (np.all(np.isfinite(u_new)) and np.all(np.isfinite(v_new))):
            status, reason = "FAILED", "nonfinite"
            final_x = x.copy()
            cert_final = {
                "P": cert.primal,
                "D": cert.dual,
                "gap": cert.gap,
                "gap_rel": cert.gap_rel,
            }
            iters_done = k + 1
            break
        # BB 曲率对（在旧/新梯度之间）
        su = u_new - u
        sv = v_new - v
        u, v = u_new, v_new
        r = r_new
        atr = atr_new
        Q = Q_new
        Q_hist.append(Q)
        if len(Q_hist) > M:
            Q_hist.pop(0)
        alpha = float(np.clip(alpha, bb_min, bb_max))
        iters_done = k + 1
    else:
        status, reason = "MAX_ITER", "max_iter"
        final_x = (u - v).copy()
        cert_final = {
            "P": cert.primal,
            "D": cert.dual,
            "gap": cert.gap,
            "gap_rel": cert.gap_rel,
            "kkt_abs": kkt_a,
            "kkt_rel": kkt_r,
        }

    snap = op.snapshot()
    return {
        "status": status,
        "reason": reason,
        "iterations": iters_done,
        "x": final_x,
        "cert": cert_final,
        "tiers": {t: tiers.checkpoints[t] for t in tiers.checkpoints} if tiers is not None else {},
        "core_A": snap["A_calls"],
        "core_AT": snap["AT_calls"],
        "cert_A": 0,
        "cert_AT": 0,
        "pair_equivalents": snap["pair_equivalents"],
        "elapsed": timer.total() if timer is not None else float("nan"),
        "lambda": lam,
    }
