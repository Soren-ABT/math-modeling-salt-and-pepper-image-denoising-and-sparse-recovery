"""以自适应中值掩膜和谱投影梯度恢复椒盐噪声图像。"""

import argparse
from pathlib import Path

from amf_cspg.amf import adaptive_median_filter
from amf_cspg.model import GraphImageModel
from amf_cspg.noise import inject_fixed_salt_pepper
from amf_cspg.solver import SPGOptions, continuation_solve, spg_solve
from q2restore.io import load_grayscale, save_grayscale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--noise", type=float, choices=(0.3, 0.5), default=0.3)
    parser.add_argument("--corrupt", action="store_true", help="先对输入的干净图像合成指定噪声")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--edge-only", action="store_true", help="优化时只使用保边项")
    args = parser.parse_args()
    observed = load_grayscale(args.input)
    if args.corrupt:
        observed = inject_fixed_salt_pepper(observed, args.noise, args.seed).noisy
    detected = adaptive_median_filter(observed, max_window=7 if args.noise < 0.4 else 9)
    model = GraphImageModel(
        observed, detected.candidate_mask, gamma=640, delta=16 / 255, data_term=not args.edge_only
    )
    initial = model.initial_from_image(detected.filtered)
    options = SPGOptions()
    if args.edge_only:
        result = spg_solve(model, initial, options=options)
    else:
        result = continuation_solve(model, initial, base_options=options)
    save_grayscale(model.compose(result.x), args.output)


if __name__ == "__main__":
    main()
