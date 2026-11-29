"""在统一候选掩膜上使用指定保边势函数恢复图像。"""

import argparse
from pathlib import Path

from amf_cspg.noise import inject_fixed_salt_pepper
from q2restore.amf import detection_adaptive_median
from q2restore.graph import build_candidate_graph
from q2restore.io import load_grayscale, save_grayscale
from q2restore.potentials import Potential
from q2restore.spg import solve_continuation, solve_power_certified_smoothing

MU_STEPS = (0.002, 0.00008)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--potential",
        choices=("charbonnier", "fair", "logcosh", "huber", "power"),
        default="charbonnier",
    )
    parser.add_argument("--lambda", type=float, dest="weight", default=0.0015625)
    parser.add_argument("--tau", type=float, default=16 / 255)
    parser.add_argument("--power", type=float, default=1.3)
    parser.add_argument("--noise", choices=(0.3, 0.5), type=float, default=0.3)
    parser.add_argument("--corrupt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    observed = load_grayscale(args.input)
    if args.corrupt:
        observed = inject_fixed_salt_pepper(observed, args.noise, args.seed).noisy
    detection = detection_adaptive_median(observed, max_window=7 if args.noise < 0.4 else 9)
    initial, mask = detection.initial, detection.candidate_mask
    graph = build_candidate_graph(initial, mask)
    potential = Potential(args.potential, tau=args.tau, p=args.power)
    if potential.name == "power" and potential.p < 2:
        result = solve_power_certified_smoothing(
            graph,
            observed[mask],
            initial[mask],
            tau=args.tau,
            p=args.power,
            lam=args.weight,
            mu_sequence=MU_STEPS,
            epsilon_sequence=(0.001, 0.00001, 0.000001),
        )
    else:
        result = solve_continuation(
            graph, observed[mask], initial[mask], potential, args.weight, MU_STEPS
        )
    save_grayscale(graph.compose(initial, result.x), args.output)


if __name__ == "__main__":
    main()
