"""The population search of EGRO alone, restarted at random until the budget is spent.

A single run of CMA-ES stops before the end of the budget, and a swarm can converge before it. The versions of
this file start another run from uniform random points when one ends, and keep nothing but the best point found.
A comparison of EGRO with them shows what the descents add to restarts without information.

``IPOP-CMA-ES`` is also in ``egro.baselines``, with one difference. In the paper, the ``cma`` package received the
population size in every run. In the library, the first run leaves it to the package, as the single run does. This changes
the stagnation criterion of the first run: with 10 variables, it waits 416 generations here and 389 in the library.
"""
import time

import numpy as np

from egro._evaluator import Evaluator, Stop
from egro.groups import load_cma, mean_pairwise_distance
from egro.results import Result


def minimize(f, bounds, method, *, dim=None, max_evals=None, seed=None, normalize=None):
    """Same call and same result as ``egro.baselines.minimize``, for the methods listed in ``METHODS``."""
    start_time = time.time()
    run = Evaluator(f, bounds, dim, max_evals, False, None, normalize)
    run.stage = method
    reason = "budget"
    try:
        METHODS[method](run, np.random.default_rng(seed))
    except Stop as stop:
        reason = stop.args[0]
    return Result(x=run.to_user(run.best_x), f=run.best_f, evals=run.evals, stop=reason, method=method,
                  improvements=run.improvements, time_s=time.time() - start_time)


def _cma_es(run, rng, population=None, growth=1):
    """CMA-ES with the default population of the ``cma`` package, or the given one, multiplied by ``growth`` at each restart."""
    cma = load_cma()
    population = population or 4 + int(3 * np.log(run.dim))
    while run.remaining >= population:
        start = rng.uniform(run.lower, run.upper, run.dim)
        options = cma.CMAOptions()
        options["bounds"] = [[run.lower] * run.dim, [run.upper] * run.dim]
        options["maxfevals"] = run.remaining
        options["popsize"] = population
        options["verbose"] = -9
        options["seed"] = np.nan
        options["randn"] = np.random.RandomState(int(rng.integers(1, 100000))).randn
        strategy = cma.CMAEvolutionStrategy(start.tolist(), 0.3 * (run.upper - run.lower), options)
        while not strategy.stop() and run.remaining >= population:
            points = strategy.ask()
            strategy.tell(points, [run.evaluate(x) for x in points])
        population *= growth


def _particle_swarm(run, rng, fraction, n=40, w=0.729, c=1.494):
    """The swarm of ``egro.baselines``. It ends when its mean pairwise distance falls below a fraction of the initial one."""
    shape, limit = (n, run.dim), 0.1 * (run.upper - run.lower)
    while run.remaining >= n:
        x = rng.uniform(run.lower, run.upper, shape)
        v = rng.uniform(-limit, limit, shape)
        own_x, own_f = x.copy(), np.array([run.evaluate(p) for p in x])
        first = int(np.argmin(own_f))
        best_x, best_f = own_x[first].copy(), own_f[first]
        smallest, spread = fraction * mean_pairwise_distance(x), np.inf
        while run.remaining > 0 and spread >= smallest:
            r1, r2 = rng.random(shape), rng.random(shape)
            v = w * v + c * r1 * (own_x - x) + c * r2 * (best_x - x)
            x = np.clip(x + v, run.lower, run.upper)
            fx = np.array([run.evaluate(p) for p in x])
            better = fx < own_f
            own_x[better], own_f[better] = x[better], fx[better]
            first = int(np.argmin(own_f))
            if own_f[first] < best_f:
                best_x, best_f = own_x[first].copy(), own_f[first]
            spread = mean_pairwise_distance(x)


METHODS = {
    "IPOP-CMA-ES": lambda run, rng: _cma_es(run, rng, growth=2),
    "CMA-ES multistart": _cma_es,
    "CMA-ES multistart (30 agents)": lambda run, rng: _cma_es(run, rng, population=30),            # groups of EGRO-CMA
    "PSO multistart": lambda run, rng: _particle_swarm(run, rng, fraction=0.01),                   # rule of the groups of EGRO-PSO
    "PSO multistart (1e-6)": lambda run, rng: _particle_swarm(run, rng, fraction=1e-6),
}
SINGLE_RUN = {name: "PSO" if "PSO" in name else "CMA-ES" for name in METHODS}          # the same search without restarts
