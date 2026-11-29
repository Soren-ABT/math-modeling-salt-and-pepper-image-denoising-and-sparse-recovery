"""强 Wolfe 线搜索：缓存公式 + bracket(区间扩张) + zoom（指南 §10）。

进入线搜索前只计算一次 q = A d；φ(α)、φ'(α) 全部由缓存向量算得，
zoom 内不再调用 A / A^T。返回时显式再验证两条强 Wolfe 不等式；
验证容差取“相对被比量”的机器精度尺度，避免在极小梯度处名存实亡。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = np.finfo(np.float64).eps
_EVAL_CACHE_LIMIT = 4096


@dataclass(frozen=True)
class LinePoint:
    alpha: float
    phi: float
    dphi: float
    x: np.ndarray
    residual: np.ndarray


class SmoothLine:
    """沿 x + alpha*d 的缓存线函数（一次 A@d 后所有试探只用向量运算）。"""

    def __init__(self, x, r, d, Ad, lam, mu, kind: str = "sqrt"):
        self.x = x
        self.r = r
        self.d = d
        self.Ad = Ad
        self.lam = lam
        self.mu = mu
        self.kind = kind
        self.evaluations = 0
        self._cache: dict[float, LinePoint] = {}

    def eval(self, alpha: float) -> LinePoint:
        self.evaluations += 1
        hit = self._cache.get(alpha)
        if hit is not None:
            return hit
        xa = self.x + alpha * self.d
        ra = self.r + alpha * self.Ad
        lam = self.lam
        if self.kind == "sqrt":
            q = np.hypot(xa, self.mu)
            rho = xa * xa / (q + self.mu)
            h = xa / q
        else:  # huber
            m = self.mu
            ax = np.abs(xa)
            inside = ax <= m
            rho = np.where(inside, 0.5 * xa * xa / m, ax - 0.5 * m)
            h = np.where(inside, xa / m, np.sign(xa))
        phi = 0.5 * float(ra @ ra) + lam * float(rho.sum())
        dphi = float(self.Ad @ ra) + lam * float(self.d @ h)
        pt = LinePoint(float(alpha), float(phi), float(dphi), xa, ra)
        if len(self._cache) < _EVAL_CACHE_LIMIT:
            self._cache[alpha] = pt
        return pt

    @staticmethod
    def from_state(x, r, g, d, Ad, lam, mu, kind="sqrt") -> "SmoothLine":
        """用当前点构造线函数（φ(0), φ'(0) 由状态给出，不重复计算）。"""
        return SmoothLine(x, r, d, Ad, lam, mu, kind)


@dataclass(frozen=True)
class LineSearchResult:
    status: str  # success | fail
    alpha: float
    phi: float
    dphi: float
    x: np.ndarray | None
    residual: np.ndarray | None
    ls_evals: int
    bracket_iters: int
    zoom_iters: int
    nonfinite_trials: int
    reason: str = ""


def _interior(lo_a: float, hi_a: float, a: float) -> float:
    width = hi_a - lo_a
    amin = lo_a + 0.1 * width
    amax = hi_a - 0.1 * width
    return float(np.clip(a, amin, amax))


def _cubic_step(lo: LinePoint, hi: LinePoint) -> float:
    """Nocedal-Wright 有保护三次插值；端点值/导数非有限时退回中点。"""
    la, ha = lo.alpha, hi.alpha
    lo_ok = np.isfinite(lo.phi) and np.isfinite(lo.dphi)
    hi_ok = np.isfinite(hi.phi) and np.isfinite(hi.dphi)
    if not (lo_ok and hi_ok) or abs(la - ha) <= _EPS:
        return 0.5 * (la + ha)
    d1 = lo.dphi + hi.dphi - 3.0 * (lo.phi - hi.phi) / (la - ha)
    d2 = np.sign(ha - la) * np.sqrt(max(d1 * d1 - lo.dphi * hi.dphi, 0.0))
    den = hi.dphi - lo.dphi + 2.0 * d2
    if not np.isfinite(d1) or not np.isfinite(d2) or abs(den) <= _EPS:
        return 0.5 * (la + ha)
    a = ha - (hi.dphi + d2 - d1) / den * (ha - la)
    if not np.isfinite(a):
        return 0.5 * (la + ha)
    return _interior(la, ha, a)


def _zoom(
    ls,
    lo: LinePoint,
    hi: LinePoint,
    phi0: float,
    dphi0: float,
    c1: float,
    c2: float,
    expansion: float,
    alpha_min: float,
    alpha_max: float,
    max_zoom_iter: int,
    interval_tol: float,
    counters: dict,
) -> LineSearchResult:
    """zoom/细化阶段：以导数符号二分驱动（F_mu 严格凸 ⇒ φ' 单调递增）。

    φ 值在极小梯度处会出现 ~1e-16 量级的舍入平直，基于 φ 的比较不可靠；
    因此本实现只依赖：
      - Armijo（带噪声裕度，仅用于拦截“函数已太高”的端点）；
      - φ' 的符号（干净、单调），沿单调区间二分 → |φ'| → 0 → 强 Wolfe 可证。
    进入约定：lo 满足 Armijo；区间顺序任意（内部规整）。
    """
    if hi.alpha < lo.alpha:
        lo, hi = hi, lo
    if lo.dphi >= 0.0 > hi.dphi:
        lo, hi = hi, lo  # 让 lo 位于导数<0 的一侧
    if not (np.isfinite(lo.phi) and np.isfinite(lo.dphi)):
        # lo 非有限：用区间中点构造有限点后继续
        a = 0.5 * (lo.alpha + hi.alpha)
        pt = ls.eval(a)
        counters["zoom_iters"] += 1
        if not (np.isfinite(pt.phi) and np.isfinite(pt.dphi)):
            return LineSearchResult(
                "fail",
                hi.alpha,
                hi.phi,
                hi.dphi,
                hi.x,
                hi.residual,
                ls.evaluations,
                counters["bracket_iters"],
                counters["zoom_iters"],
                counters["nonfinite"],
                "zoom_nonfinite_lo",
            )
        if pt.phi > phi0 + c1 * pt.alpha * dphi0 + _tol_armijo(phi0, pt.phi):
            hi = pt
        else:
            lo = pt

    target = c2 * abs(dphi0)
    for _ in range(max_zoom_iter):
        if hi.alpha < lo.alpha:
            lo, hi = hi, lo
        # 扩张情形：两端导数均 <0（尚无过零点）→ 继续向外扩张
        if np.isfinite(hi.dphi) and hi.dphi < 0.0 and np.isfinite(lo.dphi) and lo.dphi < 0.0:
            a = hi.alpha * expansion
            if not np.isfinite(a) or a > alpha_max or a <= hi.alpha:
                # 到达 α 上限仍无过零：该方向在可行域内没有可证步长
                ok = abs(lo.dphi) <= target + _tol_curv(
                    dphi0, lo.dphi
                ) and lo.phi <= phi0 + c1 * lo.alpha * dphi0 + _tol_armijo(phi0, lo.phi)
                if ok:
                    return _verified(ls, lo, phi0, dphi0, c1, c2, counters, "zoom_expand_max")
                return LineSearchResult(
                    "fail",
                    lo.alpha,
                    lo.phi,
                    lo.dphi,
                    lo.x,
                    lo.residual,
                    ls.evaluations,
                    counters["bracket_iters"],
                    counters["zoom_iters"],
                    counters["nonfinite"],
                    "zoom_expand_max",
                )
            pt = ls.eval(a)
            counters["bracket_iters"] += 1
        else:
            width = hi.alpha - lo.alpha
            if width <= interval_tol * max(1.0, abs(hi.alpha), abs(lo.alpha)):
                ok = abs(lo.dphi) <= target + _tol_curv(
                    dphi0, lo.dphi
                ) and lo.phi <= phi0 + c1 * lo.alpha * dphi0 + _tol_armijo(phi0, lo.phi)
                if ok:
                    return _verified(ls, lo, phi0, dphi0, c1, c2, counters, "zoom_collapse")
                return LineSearchResult(
                    "fail",
                    lo.alpha,
                    lo.phi,
                    lo.dphi,
                    lo.x,
                    lo.residual,
                    ls.evaluations,
                    counters["bracket_iters"],
                    counters["zoom_iters"],
                    counters["nonfinite"],
                    "zoom_collapse",
                )
            a = _cubic_step(lo, hi)
            a = float(np.clip(a, alpha_min, alpha_max))
            if not (min(lo.alpha, hi.alpha) < a < max(lo.alpha, hi.alpha)):
                a = 0.5 * (lo.alpha + hi.alpha)
            pt = ls.eval(a)
            counters["zoom_iters"] += 1

        if not (np.isfinite(pt.phi) and np.isfinite(pt.dphi)):
            # 非有限试探 → 压缩右端点（占位 inf），下一轮回中/缩小
            counters["nonfinite"] += 1
            hi = LinePoint(pt.alpha, np.inf, np.inf, pt.x, pt.residual)
            continue
        # 1) Armijo（噪声裕度）：函数已过高 → 收缩右端点
        if pt.phi > phi0 + c1 * pt.alpha * dphi0 + _tol_armijo(phi0, pt.phi):
            hi = pt
            continue
        # 2) 曲率：|φ'| 足够小 → 接受并显式验证
        if abs(pt.dphi) <= target + _tol_curv(dphi0, pt.dphi):
            return _verified(ls, pt, phi0, dphi0, c1, c2, counters, "zoom_success")
        # 3) 导数符号二分（φ' 单调递增）
        if pt.dphi < 0.0:
            lo = pt
        else:
            hi = pt

    # 迭代耗尽：lo 满足强 Wolfe 则接受，否则失败。
    ok = abs(lo.dphi) <= target + _tol_curv(
        dphi0, lo.dphi
    ) and lo.phi <= phi0 + c1 * lo.alpha * dphi0 + _tol_armijo(phi0, lo.phi)
    if ok:
        return _verified(ls, lo, phi0, dphi0, c1, c2, counters, "zoom_max_iter")
    return LineSearchResult(
        "fail",
        lo.alpha,
        lo.phi,
        lo.dphi,
        lo.x,
        lo.residual,
        ls.evaluations,
        counters["bracket_iters"],
        counters["zoom_iters"],
        counters["nonfinite"],
        "zoom_max_iter",
    )


def _tol_armijo(phi0: float, phi_a: float) -> float:
    """Armijo 比较的舍入裕度：相对目标值量级。"""
    return 1.0e-12 * (1.0 + abs(phi0) + abs(phi_a))


def _tol_curv(dphi0: float, dphi_a: float) -> float:
    """曲率比较的舍入裕度：相对导数量级（不随目标值放大而名存实亡）。"""
    return 1.0e-9 * max(abs(dphi0), abs(dphi_a), _EPS)


def _verified(
    ls: SmoothLine,
    pt: LinePoint,
    phi0: float,
    dphi0: float,
    c1: float,
    c2: float,
    counters: dict,
    reason: str,
) -> LineSearchResult:
    """返回前显式再验证两条强 Wolfe 不等式（指南 §10.3）。"""
    tol_a = _tol_armijo(phi0, pt.phi)
    tol_c = _tol_curv(dphi0, pt.dphi)
    ok1 = pt.phi <= phi0 + c1 * pt.alpha * dphi0 + tol_a
    ok2 = abs(pt.dphi) <= c2 * abs(dphi0) + tol_c
    status = "success" if (ok1 and ok2) else "fail"
    return LineSearchResult(
        status,
        pt.alpha,
        pt.phi,
        pt.dphi,
        pt.x,
        pt.residual,
        ls.evaluations,
        counters["bracket_iters"],
        counters["zoom_iters"],
        counters["nonfinite"],
        reason if status == "success" else "verify_failed",
    )


def strong_wolfe_search(
    ls: SmoothLine,
    phi0: float,
    dphi0: float,
    alpha_init: float,
    c1: float = 1.0e-4,
    c2: float = 0.1,
    expansion: float = 2.0,
    alpha_min: float = 1.0e-16,
    alpha_max: float = 1.0e8,
    max_bracket_iter: int = 40,
    max_zoom_iter: int = 40,
    interval_tol: float = 1.0e-14,
) -> LineSearchResult:
    """强 Wolfe bracket+zoom。调用前必须 dphi0 < 0（此处再断言）。"""
    counters = {"bracket_iters": 0, "zoom_iters": 0, "nonfinite": 0}
    if not (np.isfinite(phi0) and np.isfinite(dphi0) and dphi0 < 0.0):
        return LineSearchResult(
            "fail", 0.0, phi0, dphi0, None, None, ls.evaluations, 0, 0, 0, "not_a_descent_direction"
        )
    if not (np.isfinite(alpha_init) and alpha_init > 0.0):
        alpha_init = 1.0
    alpha_init = float(np.clip(alpha_init, alpha_min, alpha_max))

    phi_prev, alpha_prev = phi0, 0.0
    alpha = alpha_init
    x0, r0 = ls.x, ls.r
    target = c2 * abs(dphi0)

    for _ in range(max_bracket_iter):
        counters["bracket_iters"] += 1
        pt = ls.eval(alpha)
        if not (np.isfinite(pt.phi) and np.isfinite(pt.dphi)):
            counters["nonfinite"] += 1
            alpha = max(alpha_min, alpha_prev + 0.5 * (alpha - alpha_prev))
            if alpha <= alpha_min:
                return LineSearchResult(
                    "fail",
                    alpha_prev,
                    phi_prev,
                    0.0,
                    None,
                    None,
                    ls.evaluations,
                    counters["bracket_iters"],
                    counters["zoom_iters"],
                    counters["nonfinite"],
                    "nonfinite_shrink",
                )
            continue
        # Armijo（带噪声裕度）；φ 值极小梯度下噪声达 ~1e-16，
        # 不做 phi>=phi_prev 触发（会由舍入噪声误触发 zoom）。
        if pt.phi > phi0 + c1 * pt.alpha * dphi0 + _tol_armijo(phi0, pt.phi):
            lo_pt = LinePoint(alpha_prev, phi_prev, dphi0 if alpha_prev == 0.0 else np.nan, x0, r0)
            if alpha_prev > 0.0:
                cached = ls.eval(alpha_prev)
                lo_pt = LinePoint(alpha_prev, cached.phi, cached.dphi, cached.x, cached.residual)
            return _zoom(
                ls,
                lo_pt,
                pt,
                phi0,
                dphi0,
                c1,
                c2,
                expansion,
                alpha_min,
                alpha_max,
                max_zoom_iter,
                interval_tol,
                counters,
            )
        if abs(pt.dphi) <= target + _tol_curv(dphi0, pt.dphi):
            return _verified(ls, pt, phi0, dphi0, c1, c2, counters, "bracket_success")
        if pt.dphi >= 0.0:
            lo_pt = pt
            hi_pt = LinePoint(alpha_prev, phi_prev, dphi0 if alpha_prev == 0.0 else np.nan, x0, r0)
            if alpha_prev > 0.0:
                cached = ls.eval(alpha_prev)
                hi_pt = LinePoint(alpha_prev, cached.phi, cached.dphi, cached.x, cached.residual)
            return _zoom(
                ls,
                lo_pt,
                hi_pt,
                phi0,
                dphi0,
                c1,
                c2,
                expansion,
                alpha_min,
                alpha_max,
                max_zoom_iter,
                interval_tol,
                counters,
            )
        phi_prev, alpha_prev = pt.phi, pt.alpha
        alpha = min(expansion * alpha, alpha_max)
        if alpha <= alpha_prev:
            break

    # 扩张耗尽：alpha_prev 满足强 Wolfe 则接受，否则失败。
    cached = ls.eval(alpha_prev)
    ok = cached.phi <= phi0 + c1 * cached.alpha * dphi0 and abs(cached.dphi) <= c2 * abs(dphi0)
    if ok:
        return _verified(ls, cached, phi0, dphi0, c1, c2, counters, "bracket_max_iter")
    return LineSearchResult(
        "fail",
        cached.alpha,
        cached.phi,
        cached.dphi,
        cached.x,
        cached.residual,
        ls.evaluations,
        counters["bracket_iters"],
        counters["zoom_iters"],
        counters["nonfinite"],
        "bracket_max_iter",
    )
