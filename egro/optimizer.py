"""The EGRO optimizer: queue of seeds, descents, rescue groups, and classification."""
import time
import warnings
from collections import deque

import numpy as np

from ._evaluator import Evaluator, Stop
from .descents import GRADIENTS, SOLVERS, descend
from .echo import Echo
from .groups import SEARCHES, Group
from .parameters import DEFAULTS, resolve
from .results import Cycle, Result

_ORIGIN_STAGE = {"initial": "initial descent", "case 2": "case-2 descent", "refill": "refill descent"}


class EGRO:
    """Echo-Guided Rescue Optimization of a function of bounded variables.

    The method alternates two phases. A gradient descent takes a seed to a landing point, and the
    path of the descent (its echo) defines an ellipsoid ahead of that point. A rescue group then
    searches this region with a population method and is classified by its isolation index. In
    Case 1 the group stayed inside the region: it keeps searching there, and a last descent
    refines its best position. In Case 2 the group was drawn out of the region: its best position
    becomes the seed of a new descent. The cycles repeat until the budget is spent.

    Parameters
    ----------
    method : {"EGRO-CMA", "EGRO-PSO"} or class, default "EGRO-CMA"
        Population search of the rescue groups: CMA-ES or particle swarm. A class with the
        methods ``explore`` and ``exploit`` is also accepted (see :mod:`egro.groups`).
    max_evals : int or None, default None
        Evaluation budget. Every evaluation is counted, including those of the finite
        differences. By default it is 10,000 times the number of variables, as in the paper.
    seed : int or None, default None
        Seed of the random numbers. A run is repeated by giving the same seed.
    gradient : {"forward", "central"} or callable, default "forward"
        Gradient used by the descents. Forward finite differences cost ``d + 1`` evaluations per
        gradient, and central differences ``2 d``. A function ``gradient(x)`` that returns the
        exact gradient makes the descents cheaper and more accurate.
    gradient_cost : int, default 0
        Evaluations charged to the budget for each call of the user's gradient. The value 1
        represents, for example, an adjoint solution that costs as much as the simulation.
    descent : str or callable, default "L-BFGS-B"
        Local method of the descents. The paper uses L-BFGS-B. The SciPy solvers ``"TNC"``,
        ``"SLSQP"``, ``"Powell"``, and ``"Nelder-Mead"`` can be selected by name, and the last
        two use no gradient. A function is also accepted (see :func:`egro.descents.descend`).
    target : float or None, default None
        The run ends as soon as the objective reaches this value.
    normalize : bool or None, default None
        Search in the unit cube, which is mapped onto the bounds. By default this is done when
        the bounds differ between the variables.
    callback : callable or None, default None
        Function called with the :class:`egro.results.Cycle` record after each cycle. The run ends
        when it returns ``True``.
    verbose : int, default 0
        With 1, one line per cycle is printed.
    **parameters
        Parameters of the method, listed by ``egro.defaults(method)`` and described in the README.

    Examples
    --------
    >>> import egro
    >>> optimizer = egro.EGRO("EGRO-CMA", max_evals=20_000, seed=0)
    >>> result = optimizer.minimize(lambda x: ((x - 1) ** 2).sum(), bounds=[(-5, 5)] * 4)
    >>> round(result.f, 6)
    0.0
    """

    def __init__(self, method="EGRO-CMA", *, max_evals=None, seed=None, gradient="forward", gradient_cost=0,
                 descent="L-BFGS-B", target=None, normalize=None, callback=None, verbose=0, **parameters):
        if isinstance(method, str):
            if method not in SEARCHES:
                raise ValueError(f"method must be one of {sorted(SEARCHES)}, or a class with the methods explore "
                                 f"and exploit; got {method!r}.")
            self.name, self.search, self._base = method, SEARCHES[method], DEFAULTS[method]
        else:
            if not all(callable(m) for m in (method, getattr(method, "explore", None), getattr(method, "exploit", None))):
                raise TypeError("A custom method must be a class with the methods explore(group) and exploit(group).")
            self.name, self.search = f"EGRO with {method.__name__}", method
            self._base = dict(DEFAULTS["EGRO-CMA"], **getattr(method, "parameters", {}))
        if not callable(gradient) and gradient not in GRADIENTS:
            raise ValueError(f"gradient must be one of {GRADIENTS} or a function; got {gradient!r}.")
        if not callable(descent) and descent not in SOLVERS:
            raise ValueError(f"descent must be one of {SOLVERS} or a function; got {descent!r}.")
        if isinstance(gradient_cost, bool) or int(gradient_cost) != gradient_cost or gradient_cost < 0:
            raise ValueError("gradient_cost must be a non-negative integer.")
        self.max_evals, self.seed, self.target, self.normalize = max_evals, seed, target, normalize
        self.gradient, self.gradient_cost, self.descent = gradient, int(gradient_cost), descent
        self.callback, self.verbose = callback, verbose
        self.parameters = dict(parameters)
        resolve(self._base, self.parameters, dim=2)                    # reports a wrong name or value right away

    def minimize(self, f, bounds, dim=None, x0=None):
        """Minimize ``f`` inside the bounds.

        Parameters
        ----------
        f : callable
            Objective ``f(x)``, in which ``x`` is an array with one value per variable. It
            returns one number. A value that is not a number (NaN) counts as the worst possible.
        bounds : sequence of pairs, pair of floats, or scipy.optimize.Bounds
            One pair ``(lower, upper)`` per variable, or a single pair for all of them, in which
            case ``dim`` is required.
        dim : int or None, default None
            Number of variables.
        x0 : array or None, default None
            Known starting point, or one per row. They are the first seeds of the queue.

        Returns
        -------
        egro.results.Result
        """
        return self._optimize(f, bounds, dim, x0, maximize=False)

    def maximize(self, f, bounds, dim=None, x0=None):
        """Maximize ``f`` inside the bounds. The arguments are those of :meth:`minimize`."""
        return self._optimize(f, bounds, dim, x0, maximize=True)

    # ------------------------------------------------------------- the run --
    def _optimize(self, f, bounds, dim, x0, maximize):
        start_time = time.time()
        run = Evaluator(f, bounds, dim, self.max_evals, maximize, self.target, self.normalize,
                        self.gradient if callable(self.gradient) else None, self.gradient_cost)
        minimum = getattr(self.search, "minimum_dim", 1)
        if run.dim < minimum:
            raise ValueError(f"{self.name} needs at least {minimum} variables; use method='EGRO-PSO'.")
        p = resolve(self._base, self.parameters, run.dim)
        if self.gradient == "forward" and self.descent == "L-BFGS-B" and p.T_g < 2 * (run.dim + 1):
            warnings.warn(f"T_g = {p.T_g} does not cover two finite-difference gradients in {run.dim} variables "
                          f"({run.dim + 1} evaluations each). Increase T_g or provide the gradient.", stacklevel=3)

        rng = np.random.default_rng(self.seed)
        given = [] if x0 is None else [run.to_search(x) for x in np.atleast_2d(np.asarray(x0, dtype=float))]
        if any(x.shape != (run.dim,) for x in given):
            raise ValueError(f"x0 must have {run.dim} values per starting point.")
        n_random = max(p.n_s - len(given), 0)
        queue = deque((x, "initial", None) for x in given)
        queue.extend((x, "initial", None) for x in rng.uniform(run.lower, run.upper, (n_random, run.dim)))
        cycles, pushed, reason = [], 0, "budget"
        width = run.upper - run.lower

        try:
            while run.remaining > 0:
                if not queue:
                    queue.append((rng.uniform(run.lower, run.upper, run.dim), "refill", None))
                seed, origin, parent = queue.popleft()
                cycle = Cycle(len(cycles), origin, parent, seed=run.to_user(seed))
                cycles.append(cycle)

                # Phase 1: descent from the seed to the landing point
                run.begin(_ORIGIN_STAGE[origin], cycle.steps)
                landing, f_landing = descend(run, seed, self.descent, self.gradient, p.T_g)
                run.end()
                cycle.landing, cycle.f_landing = run.to_user(landing), run.user_value(f_landing)
                if run.remaining <= 0:
                    break

                # Phase 2: rescue group in the region of the echo, and its classification
                cycle.echo = Echo(seed, landing, width, p.sigma_ref, p.sigma_min, p.beta_r)
                group = Group(run, cycle.echo, landing, f_landing, p, rng, cycle.steps)
                search = self.search()
                ready = search.explore(group)
                run.end()
                cycle.rho = cycle.echo.index(group.x)
                cycle.case = 1 if ready is not False and cycle.rho < p.alpha_in else 2
                if cycle.case == 1:
                    group._exploit()
                    search.exploit(group)
                    run.end()
                    if group.f < f_landing and run.remaining > 0:
                        run.begin("refinement", cycle.steps, group.f)
                        descend(run, group.x, self.descent, self.gradient, p.T_g)
                        run.end()
                elif pushed < p.N_spawn:
                    queue.append((group.x.copy(), "case 2", cycle.index))
                    pushed += 1

                cycle.group_x, cycle.group_f = run.to_user(group.x), run.user_value(group.f)
                cycle.evals, cycle.f = run.evals, run.user_value(run.best_f)
                if self.verbose:
                    print(f"cycle {cycle.index + 1:4d}  {origin:<7}  case {cycle.case}  rho = {cycle.rho:9.3g}  "
                          f"evaluations = {run.evals:9,d}  best = {cycle.f:.8g}", flush=True)
                if self.callback is not None and self.callback(cycle) is True:
                    reason = "callback"
                    break
        except Stop as stop:
            reason = stop.args[0]
            run.end()

        if cycles[-1].f is None:                         # the run ended inside the last cycle
            cycles[-1].evals, cycles[-1].f = run.evals, run.user_value(run.best_f)
        if maximize:
            for cycle in cycles:
                cycle.steps[:] = [s._replace(f_in=run.user_value(s.f_in), f_out=run.user_value(s.f_out))
                                  for s in cycle.steps]
        used = {name: getattr(p, name) for name in self._base}
        return Result(x=run.to_user(run.best_x), f=run.user_value(run.best_f), evals=run.evals,
                      gradient_evals=run.gradient_evals, stop=reason, method=self.name,
                      parameters=dict(used, alpha_in=p.alpha_in), cycles=cycles,
                      improvements=[i._replace(f=run.user_value(i.f)) for i in run.improvements],
                      time_s=time.time() - start_time)


def minimize(f, bounds, method="EGRO-CMA", *, dim=None, x0=None, **options):
    """Minimize a function of bounded variables with EGRO.

    Parameters
    ----------
    f : callable
        Objective ``f(x)``, in which ``x`` is an array with one value per variable.
    bounds : sequence of pairs
        One pair ``(lower, upper)`` per variable, or a single pair with ``dim``.
    method : {"EGRO-CMA", "EGRO-PSO"} or class, default "EGRO-CMA"
        Instantiation of the method.
    dim : int or None, default None
        Number of variables, required when ``bounds`` is a single pair.
    x0 : array or None, default None
        Known starting point, or one per row.
    **options
        Options and parameters of :class:`EGRO`, such as ``max_evals``, ``seed``, ``gradient``,
        ``target``, or ``n_p``.

    Returns
    -------
    egro.results.Result
        The best point is ``result.x`` and its value ``result.f``.

    Examples
    --------
    >>> import egro
    >>> result = egro.minimize(lambda x: ((x - 1) ** 2).sum(), bounds=[(-5, 5)] * 4, max_evals=20_000, seed=0)
    >>> round(result.f, 6)
    0.0
    """
    return EGRO(method, **options).minimize(f, bounds, dim=dim, x0=x0)


def maximize(f, bounds, method="EGRO-CMA", *, dim=None, x0=None, **options):
    """Maximize a function of bounded variables with EGRO. The arguments are those of :func:`minimize`."""
    return EGRO(method, **options).maximize(f, bounds, dim=dim, x0=x0)


def egro_cma(f, bounds, **options):
    """EGRO-CMA: rescue groups searched with CMA-ES. Same as ``minimize(f, bounds, "EGRO-CMA", ...)``."""
    return minimize(f, bounds, "EGRO-CMA", **options)


def egro_pso(f, bounds, **options):
    """EGRO-PSO: rescue groups searched with a particle swarm. Same as ``minimize(f, bounds, "EGRO-PSO", ...)``."""
    return minimize(f, bounds, "EGRO-PSO", **options)


def penalize(cost, constraints, weight=1e6):
    """Turn inequality constraints into a penalty on the cost.

    Parameters
    ----------
    cost : callable
        Objective without the constraints.
    constraints : callable
        Function ``g(x)`` that returns the constraints as one number or a sequence. Each one is
        satisfied when it is negative or zero. Constraints written in relative form, such as
        ``stress / limit - 1``, keep the terms of the penalty comparable.
    weight : float, default 1e6
        Penalty per unit of violation. It should exceed the range of the cost by a wide margin.

    Returns
    -------
    callable
        ``cost(x) + weight * sum(max(0, g_i(x)))``, the static penalty used in the paper.
    """
    def penalized(x):
        violation = 0.0
        for g in np.atleast_1d(constraints(x)):
            if g != g:                                   # a constraint that is not a number counts as violated
                return np.inf
            if g > 0.0:
                violation += float(g)
        return float(cost(x)) + weight * violation

    return penalized
