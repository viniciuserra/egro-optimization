"""Evaluation counter shared by the methods of the library: bounds, budget, and best point."""
from collections import namedtuple

import numpy as np

Step = namedtuple("Step", "stage evals n_evals f_in f_out")
Step.__doc__ = """One application of a stage of the method.

``evals`` is the evaluation count of the run at the end of the step, ``n_evals`` the evaluations
spent in it, and ``f_in`` and ``f_out`` the best value known to the cycle before and after it. For
a descent, ``f_in`` is the value at the seed."""

Improvement = namedtuple("Improvement", "evals f stage")
Improvement.__doc__ = "One improvement of the best value of a run, with the stage that produced it."


class Stop(Exception):
    """Raised by an evaluation when the run has to end; ``args[0]`` is the reason."""


def parse_bounds(bounds, dim=None):
    """Return the lower and the upper bounds as two vectors.

    Parameters
    ----------
    bounds : sequence of pairs, pair of floats, or scipy.optimize.Bounds
        One pair ``(lower, upper)`` per variable, or a single pair that is applied to the ``dim``
        variables.
    dim : int or None
        Number of variables. Required with a single pair.
    """
    if hasattr(bounds, "lb") and hasattr(bounds, "ub"):                      # scipy.optimize.Bounds
        lower, upper = np.broadcast_arrays(np.asarray(bounds.lb, dtype=float), np.asarray(bounds.ub, dtype=float))
        lower, upper = np.atleast_1d(lower), np.atleast_1d(upper)
        table = np.column_stack([lower, upper])
    else:
        table = np.asarray(bounds, dtype=float)
    if table.shape == (2,):
        table = table[None, :]
        if dim is None:
            raise ValueError("A single pair of bounds needs the number of variables: pass dim.")
    if table.ndim != 2 or table.shape[1] != 2:
        raise ValueError("bounds must have one pair (lower, upper) per variable, for example [(0, 1), (-5, 5)]; "
                         f"got an array with shape {table.shape}.")
    if dim is not None:
        if len(table) == 1:
            table = np.repeat(table, int(dim), axis=0)
        elif len(table) != dim:
            raise ValueError(f"bounds has {len(table)} pairs, but dim = {dim}.")
    if not np.all(np.isfinite(table)):
        raise ValueError("Every bound must be finite: the search region is defined as a fraction of the box.")
    lower, upper = table[:, 0].copy(), table[:, 1].copy()
    if np.any(upper <= lower):
        i = int(np.argmax(upper <= lower))
        raise ValueError(f"Every upper bound must exceed its lower bound; variable {i} has ({lower[i]}, {upper[i]}).")
    return lower, upper


class Evaluator:
    """Calls the objective, counts the evaluations, and keeps the best point.

    The search runs in one of two coordinate systems. When the bounds are the same for all
    variables, the points of the search are the variables of the user. When they differ, or with
    ``normalize=True``, the points lie in the unit cube, which is mapped onto the box of the
    bounds. The attributes ``lower`` and ``upper`` are the bounds of the search coordinates.
    """

    def __init__(self, f, bounds, dim=None, max_evals=None, maximize=False, target=None, normalize=None,
                 gradient=None, gradient_cost=0):
        self.box_lower, self.box_upper = parse_bounds(bounds, dim)
        self.dim = len(self.box_lower)
        self.span = self.box_upper - self.box_lower
        uniform = np.all(self.box_lower == self.box_lower[0]) and np.all(self.box_upper == self.box_upper[0])
        if normalize is False and not uniform:
            raise ValueError("normalize=False requires the same bounds for all variables.")
        self.normalized = bool(normalize) or not uniform
        if self.normalized:
            self.lower, self.upper = 0.0, 1.0
        else:
            self.lower, self.upper = float(self.box_lower[0]), float(self.box_upper[0])

        if not callable(f):
            raise TypeError("The objective must be a function of a vector.")
        self.f, self.user_gradient = f, gradient
        self.gradient_cost = int(gradient_cost)
        self.sign = -1.0 if maximize else 1.0
        self.target = -np.inf if target is None else self.sign * float(target)
        self.max_evals = 10_000 * self.dim if max_evals is None else int(max_evals)
        if self.max_evals < 1:
            raise ValueError("max_evals must be a positive integer.")

        self.evals = 0
        self.gradient_evals = 0
        self.best_x, self.best_f = None, np.inf          # search coordinates, internal sign
        self.improvements = []
        self.stage = None
        self._steps = None

    # ---------------------------------------------------------- coordinates --
    def to_user(self, x):
        """Map a point of the search onto the variables of the user."""
        return self.box_lower + x * self.span if self.normalized else x

    def to_search(self, x):
        """Map the variables of the user onto the search coordinates, inside the bounds."""
        x = np.asarray(x, dtype=float)
        if self.normalized:
            x = (x - self.box_lower) / self.span
        return np.clip(x, self.lower, self.upper)

    def user_value(self, value):
        """Give a value of the search the sign of the objective of the user."""
        return self.sign * value + 0.0                   # the sum turns -0.0 into 0.0

    @property
    def remaining(self):
        """Evaluations left in the budget."""
        return self.max_evals - self.evals

    # ---------------------------------------------------------- evaluations --
    def evaluate(self, x):
        """Value of the objective at ``x`` (search coordinates), with the sign of a minimization.

        The point is first clipped to the bounds. A value that is not a number (NaN) counts as
        infinity, that is, as the worst possible value.
        """
        if self.evals >= self.max_evals:
            raise Stop("budget")
        x = np.clip(np.asarray(x, dtype=float), self.lower, self.upper)
        value = self.f(self.to_user(x))
        if not isinstance(value, float):
            value = _as_float(value)
        value = self.sign * value
        self.evals += 1
        if value != value:
            value = np.inf
        if self._steps is not None:
            self._n += 1
            if self._f_in is None:
                self._f_in = value
            if value < self._low:
                self._low = value
        if value < self.best_f or self.best_x is None:
            self.best_x, self.best_f = x.copy(), value
            self.improvements.append(Improvement(self.evals, value, self.stage))
            if value <= self.target:
                raise Stop("target")
        return value

    def gradient(self, x):
        """Gradient given by the user, in the search coordinates."""
        if self.evals + self.gradient_cost > self.max_evals:
            raise Stop("budget")
        self.evals += self.gradient_cost
        self.gradient_evals += 1
        x = np.clip(np.asarray(x, dtype=float), self.lower, self.upper)
        g = self.sign * np.asarray(self.user_gradient(self.to_user(x)), dtype=float)
        if g.shape != (self.dim,):
            raise ValueError(f"The gradient must have shape ({self.dim},); got {g.shape}.")
        return g * self.span if self.normalized else g

    # ---------------------------------------------------------------- steps --
    def begin(self, stage, steps, f_in=None):
        """Start a step: the next evaluations belong to ``stage`` and are recorded in ``steps``."""
        self.stage, self._steps = stage, steps
        self._n, self._f_in, self._low = 0, f_in, np.inf

    def end(self):
        """Close the current step and return the best value known after it."""
        if self._steps is None:
            return None
        f_in = self._f_in
        f_out = min(self._low, f_in) if f_in is not None else None
        if self._n:
            self._steps.append(Step(self.stage, self.evals, self._n, f_in, f_out))
        self._steps = None
        return f_out


def _as_float(value):
    """Convert the output of the objective to a float, with a clear message when it is not a number."""
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"The objective must return one number; got an array with shape {array.shape}.")
    return float(array.reshape(())[()])
