"""用自适应光滑延拓 PRP+ 重构合成稀疏信号。"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from q3.continuation import solve_prp_continuation
from q3.data import generate_instance
from q3.gpsr_bb import solve_gpsr_bb
from q3.operator import DenseOperator

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "Data/sparse-instance.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/q3-signal.csv")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--method", choices=("prp", "gpsr"), default="prp")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    parameters = {
        k: config["problem"][k]
        for k in ("n", "m", "sparsity", "sigma", "lambda_ratio", "amplitude")
    }
    instance = generate_instance(args.seed, **parameters)
    operator = DenseOperator(instance.A)
    if args.method == "prp":
        result = solve_prp_continuation(operator, instance.b, instance.lam, config, seed=args.seed)
        signal, status = result.x_final, result.status
    else:
        result = solve_gpsr_bb(
            operator, DenseOperator(instance.A), instance.b, instance.lam, config, seed=args.seed
        )
        signal, status = result["x"], result["status"]
    if signal is None:
        raise RuntimeError(f"重构失败：{status}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.output,
        np.column_stack((instance.x_true, signal)),
        delimiter=",",
        header="true,reconstructed",
        comments="",
    )
    print(f"method={args.method}, status={status}, seed={args.seed}, output={args.output}")


if __name__ == "__main__":
    main()
