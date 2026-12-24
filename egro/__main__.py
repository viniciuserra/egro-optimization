"""Command-line use of the library: optimize the problem described in a Python file.

    python -m egro my_problem.py --method EGRO-CMA --max-evals 50000 --seed 0

The file defines the function ``cost(x)`` and the list ``bounds``, with one pair (lower, upper)
per variable. When it also defines ``constraints(x)``, whose values are negative or zero for a
feasible point, the violation is added to the cost as a penalty.
"""
import argparse
import ast
import importlib.util
import json
import pathlib
import sys

import numpy as np

from .groups import SEARCHES
from .optimizer import minimize, penalize


def load_problem(path):
    """Run the Python file ``path`` and return its namespace."""
    path = pathlib.Path(path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or not path.is_file():
        raise SystemExit(f"{path} is not a Python file.")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.resolve().parent))          # the file can import its own modules
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m egro",
                                     description="Minimize the function cost(x) of a Python file with EGRO.")
    parser.add_argument("problem", help="Python file with the function cost(x) and the list bounds")
    parser.add_argument("--method", default="EGRO-CMA", choices=sorted(SEARCHES), help="default: EGRO-CMA")
    parser.add_argument("--max-evals", type=int, default=None,
                        help="evaluation budget (default: 10,000 times the number of variables)")
    parser.add_argument("--seed", type=int, default=None, help="seed of the random numbers")
    parser.add_argument("--target", type=float, default=None, help="stop when the cost reaches this value")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="parameters",
                        help="parameter of the method, for example --set n_p=30 (repeatable)")
    parser.add_argument("--penalty", type=float, default=1e6, help="penalty per unit of violation (default: 1e6)")
    parser.add_argument("--output", default=None, help="file (.json) that receives the result")
    parser.add_argument("--verbose", action="store_true", help="print one line per cycle")
    args = parser.parse_args(argv)

    problem = load_problem(args.problem)
    missing = [name for name in ("cost", "bounds") if not hasattr(problem, name)]
    if missing:
        raise SystemExit(f"{args.problem} must define {' and '.join(missing)}.")
    constraints = getattr(problem, "constraints", None)
    objective = problem.cost if constraints is None else penalize(problem.cost, constraints, args.penalty)
    parameters = {}
    for item in args.parameters:
        name, _, value = item.partition("=")
        parameters[name.strip()] = ast.literal_eval(value.strip())

    result = minimize(objective, problem.bounds, args.method, max_evals=args.max_evals, seed=args.seed,
                      target=args.target, verbose=int(args.verbose), **parameters)
    print(result.summary())
    print("x =", np.array2string(result.x, precision=8, separator=", "))
    if constraints is not None:
        print(f"cost = {float(problem.cost(result.x)):.10g}, largest constraint = "
              f"{float(np.max(constraints(result.x))):.3g} (feasible when negative or zero)")
    if args.output:
        record = {"x": result.x.tolist(), "f": result.f, "evals": result.evals, "stop": result.stop,
                  "method": result.method, "seed": args.seed, "parameters": result.parameters}
        pathlib.Path(args.output).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"result written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
