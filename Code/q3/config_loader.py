"""配置加载：deep-merge defaults + override，轻量键校验，哈希记录。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

_TOP_KEYS = {
    "problem",
    "numeric",
    "certificate",
    "prp",
    "line_search",
    "mu_controller",
    "smoothing",
    "gpsr",
    "fista",
    "budget",
    "experiment",
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path, defaults_path: str | Path | None = None) -> dict:
    """载入 YAML 配置。defaults 优先与 override deep-merge（override 生效）。"""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if defaults_path is not None:
        base = yaml.safe_load(Path(defaults_path).read_text(encoding="utf-8")) or {}
        cfg = _deep_merge(base, raw)
    else:
        cfg = raw
    for k in cfg:
        if k not in _TOP_KEYS:
            raise KeyError(f"config: 未知顶层键 {k!r} in {p}")
    return cfg


def config_text_hash(cfg: dict) -> str:
    """稳定文本表示 → SHA256（用于 manifest 与冻结记录）。"""
    canon = yaml.safe_dump(cfg, sort_keys=True, allow_unicode=True)
    return sha256_text(canon)
