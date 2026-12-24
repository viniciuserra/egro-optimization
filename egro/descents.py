"""Local descents: the first phase of each cycle and the final refinement of Case 1.

The method of the paper is L-BFGS-B. Other solvers of ``scipy.optimize.minimize`` that accept
bounds can be selected by name, and a function can replace them (see :func:`descend`).
"""
import warnings

import numpy as np
from scipy.optimize import minimize as scipy_minimize

SOLVERS = ("L-BFGS-B", "TNC", "SLSQP", "Powell", "Nelder-Mead")
GRADIENTS = ("forward", "central")
_LIMIT_OPTION = {"TNC": "maxfun", "SLSQP": "maxiter", "Powell": "maxfev", "Nelder-Mead": "maxfev"}
_WITHOUT_GRADIENT = ("Powell", "Nelder-Mead")


class _Limit(Exception):
    """Raised by an evaluation when the descent has spent its own limit."""


def descend(evaluator, start, solver, gradient, limit):
    """Descend from ``start`` and return the landing point and its value.

    Parameters
    ----------
    evaluator : egro._evaluator.Evaluator
    start : array
        Seed of the descent, in the search coordinates.
    solver : str or callable
        One of ``SOLVERS``, or a function ``solver(f, x0, bounds, gradient)``. The function receives
        the counted objective, the seed, one pair of bounds per variable, and the gradient of the
        user (``None`` when it was not given). The descent ends when the function returns or when
        ``limit`` evaluations have been spent, and its landing point is the best point evaluated.
    gradient : {"forward", "central"} or callable
        Finite differences, or the gradient of the user.
    limit : int
        Maximum number of evaluations of the descent, finite differences included.
    """
    start = np.clip(start, evaluator.lower, evaluator.upper)
    bounds = [(evaluator.lower, evaluator.upper)] * evaluator.dim
    limit = min(limit, evaluator.remaining)
    exact = evaluator.gradient if callable(gradient) else None
    jac = exact or {"forward": None, "central": "3-point"}[gradient]

    with warnings.catch_warnings():
        # infinite values of the objective make SciPy subtract infinities in its finite differences
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy")
        if solver == "L-BFGS-B":
            r = scipy_minimize(evaluator.evaluate, start, jac=jac, method=solver, bounds=bounds,
                               options={"maxfun": limit, "maxiter": limit})
            return np.clip(r.x, evaluator.lower, evaluator.upper), float(r.fun)

        best = {"x": start, "f": np.inf, "n": 0}

        def limited(x):
            if best["n"] >= limit:
                raise _Limit()
            best["n"] += 1
            x = np.clip(np.asarray(x, dtype=float), evaluator.lower, evaluator.upper)
            value = evaluator.evaluate(x)
            if value < best["f"]:
                best["x"], best["f"] = x.copy(), value
            return value

        try:
            if callable(solver):
                solver(limited, start.copy(), bounds, exact)
            else:
                scipy_minimize(limited, start, jac=None if solver in _WITHOUT_GRADIENT else jac, method=solver,
                               bounds=bounds, options={_LIMIT_OPTION[solver]: limit})
            if best["n"] == 0:                           # a descent without evaluations lands on its own seed
                limited(start)
        except _Limit:
            pass
        return best["x"], best["f"]
