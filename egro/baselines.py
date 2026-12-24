"""The algorithms compared with EGRO in the paper, with the same call.

They allow the comparison to be repeated on the problem of the user::

    from egro import baselines

    result = baselines.minimize(cost, bounds, method="L-SHADE", seed=0)

``baselines.METHODS`` lists the names. CMA-ES comes from the ``cma`` package. The other algorithms
were written for the paper from the original publications, and their parameters are the ones used
there.
"""
import time
from math import gamma, pi, sin, sqrt

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from ._evaluator import Evaluator, Stop
from .groups import load_cma
from .parameters import DEFAULTS, resolve
from .results import Result


def minimize(f, bounds, method="CMA-ES", *, dim=None, max_evals=None, seed=None, target=None, normalize=None):
    """Minimize a function of bounded variables with one of the algorithms of the comparison.

    The arguments and the result are those of :func:`egro.minimize`. The algorithms have no
    parameters to choose: each one uses the values of the paper.
    """
    if method not in _ALGORITHMS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}.")
    start_time = time.time()
    run = Evaluator(f, bounds, dim, max_evals, False, target, normalize)
    run.stage = method
    reason = "convergence"
    try:
        _ALGORITHMS[method](run, np.random.default_rng(seed))
        if run.remaining <= 0:
            reason = "budget"
    except Stop as stop:
        reason = stop.args[0]
    return Result(x=run.to_user(run.best_x), f=run.best_f, evals=run.evals, stop=reason, method=method,
                  improvements=run.improvements, time_s=time.time() - start_time)


# ----------------------------------------------------------------------------------------------- CMA-ES --
def _cma_es(run, rng, restarts=False):
    """CMA-ES with the default settings of the ``cma`` package.

    A single run stops at the termination criteria of the package. With ``restarts`` (IPOP), a new
    run with twice the population starts from another random point until the budget is spent.
    """
    cma = load_cma()
    population = 4 + int(3 * np.log(run.dim))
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
        if not restarts:
            break
        population *= 2


# ----------------------------------------------------------------------------------- differential evolution --
def _l_shade(run, rng, memory=6, n_min=4):
    """L-SHADE of Tanabe and Fukunaga (2014)."""
    d, lower, upper = run.dim, run.lower, run.upper
    n_initial = n = min(18 * d, 360)
    memory_f, memory_cr, k = np.full(memory, 0.5), np.full(memory, 0.5), 0
    x = rng.uniform(lower, upper, (n, d))
    fx = np.array([run.evaluate(v) for v in x])
    archive = []
    while run.remaining > 0:
        n_next = max(n_min, round((n_min - n_initial) / run.max_evals * run.evals + n_initial))
        if n_next < n:
            keep = np.argsort(fx)[:n_next]
            x, fx, n = x[keep], fx[keep], n_next
        used_f, used_cr, gains = [], [], []
        new_x, new_fx = x.copy(), fx.copy()
        for i in range(n):
            r = rng.integers(0, memory)
            scale = -1
            while scale <= 0 or scale > 1:
                scale = min(float(rng.standard_cauchy() * 0.1 + memory_f[r]), 1.0)
            rate = float(np.clip(rng.normal(memory_cr[r], 0.1), 0, 1))
            best = np.argsort(fx)[:max(2, int(0.11 * n))]
            p_best = x[rng.choice(best)].copy()
            r1 = rng.choice([j for j in range(n) if j != i])
            union = np.vstack([x, archive]) if archive else x
            r2 = rng.integers(0, len(union))
            mutant = np.clip(x[i] + scale * (p_best - x[i]) + scale * (x[r1] - union[r2]), lower, upper)
            forced = rng.integers(0, d)
            mask = rng.random(d) < rate
            mask[forced] = True
            trial = np.where(mask, mutant, x[i])
            f_trial = run.evaluate(trial)
            if f_trial <= fx[i]:
                new_x[i], new_fx[i] = trial, f_trial
                archive.append(x[i].copy())
                used_f.append(scale)
                used_cr.append(rate)
                gains.append(max(fx[i] - f_trial, 0.0))
        x, fx = new_x, new_fx
        if len(archive) > n:
            rng.shuffle(archive)
            archive = archive[:n]
        if used_f:
            gains = np.array(gains)
            weights = gains / gains.sum() if gains.sum() > 0 else np.ones(len(gains)) / len(gains)
            scales, rates = np.array(used_f), np.array(used_cr)
            memory_f[k] = float((weights * scales ** 2).sum() / max((weights * scales).sum(), 1e-30))
            memory_cr[k] = float((weights * rates).sum())
            k = (k + 1) % memory


def _differential_evolution(run, rng, scale=0.8, rate=0.9):
    """DE/rand/1/bin of Storn and Price (1997)."""
    d, n = run.dim, min(10 * run.dim, 200)
    x = rng.uniform(run.lower, run.upper, (n, d))
    fx = np.array([run.evaluate(v) for v in x])
    while True:
        for i in range(n):
            a, b, c = x[rng.choice([j for j in range(n) if j != i], 3, replace=False)]
            mutant = np.clip(a + scale * (b - c), run.lower, run.upper)
            forced = rng.integers(0, d)
            mask = rng.random(d) < rate
            mask[forced] = True
            trial = np.where(mask, mutant, x[i])
            f_trial = run.evaluate(trial)
            if f_trial <= fx[i]:
                x[i], fx[i] = trial, f_trial


# -------------------------------------------------------------------------------------- swarm algorithms --
def _particle_swarm(run, rng, n=40, w=0.729, c=1.494):
    """Particle swarm with the constriction coefficients of Clerc and Kennedy (2002)."""
    shape = (n, run.dim)
    x = rng.uniform(run.lower, run.upper, shape)
    limit = 0.1 * (run.upper - run.lower)
    v = rng.uniform(-limit, limit, shape)
    own_f = np.array([run.evaluate(p) for p in x])
    own_x = x.copy()
    while True:
        r1, r2 = rng.random(shape), rng.random(shape)
        v = w * v + c * r1 * (own_x - x) + c * r2 * (run.best_x - x)
        x = np.clip(x + v, run.lower, run.upper)
        fx = np.array([run.evaluate(p) for p in x])
        better = fx < own_f
        own_x[better], own_f[better] = x[better], fx[better]


def _grey_wolf(run, rng, n=30):
    """Grey wolf optimizer of Mirjalili, Mirjalili, and Lewis (2014)."""
    d = run.dim
    x = rng.uniform(run.lower, run.upper, (n, d))
    fx = np.array([run.evaluate(v) for v in x])
    leaders = [(fx[i], x[i].copy()) for i in np.argsort(fx)[:3]]
    iterations = int((run.max_evals - n) / n) + 1
    t = 0
    while run.remaining > 0:
        a = 2.0 - 2.0 * t / iterations
        for i in range(n):
            total = 0.0
            for _, leader in leaders:
                r1, r2 = rng.random(d), rng.random(d)
                total = total + (leader - (2 * a * r1 - a) * np.abs(2 * r2 * leader - x[i]))
            x[i] = np.clip(total / 3, run.lower, run.upper)
            f = run.evaluate(x[i])
            for k in range(3):
                if f < leaders[k][0]:
                    leaders = leaders[:k] + [(f, x[i].copy())] + leaders[k:2]
                    break
        t += 1


def _whale(run, rng, n=30):
    """Whale optimization algorithm of Mirjalili and Lewis (2016)."""
    d = run.dim
    x = rng.uniform(run.lower, run.upper, (n, d))
    for v in x:
        run.evaluate(v)
    iterations = int((run.max_evals - n) / n) + 1
    t = 0
    while run.remaining > 0:
        a, a2 = 2.0 - 2.0 * t / iterations, -1.0 - t / iterations
        for i in range(n):
            rng.random()
            big_a, big_c = 2 * a * rng.random(d) - a, 2 * rng.random(d)
            l = (a2 - 1) * rng.random() + 1
            if rng.random() < 0.5:
                guide = run.best_x if abs(big_a).mean() < 1 else x[rng.integers(0, n)]
                x[i] = np.clip(guide - big_a * np.abs(big_c * guide - x[i]), run.lower, run.upper)
            else:
                spiral = np.abs(run.best_x - x[i]) * np.exp(l) * np.cos(2 * np.pi * l)
                x[i] = np.clip(spiral + run.best_x, run.lower, run.upper)
            run.evaluate(x[i])
        t += 1


# --------------------------------------------------------------------------------------- cuckoo searches --
def _round_half_up(value):
    return int(np.floor(value + 0.5))


def _index(rng, n):
    return min(int(rng.random() * n), n - 1)


def _distinct(rng, n, m):
    return np.argsort(rng.random(n), kind="stable")[:m]


def _polynomial_mutation(x, lower, upper, rng, probability=0.05, eta=1.0):
    """Highly disruptive polynomial mutation. Returns the mutant and whether any variable changed."""
    mask = rng.random(x.size) <= probability
    if not mask.any():
        return x.copy(), False
    old, width, e = x[mask], upper - lower, eta + 1.0
    below, above = (old - lower) / width, (upper - old) / width
    r = rng.random(old.size)
    low = r <= 0.5
    step = np.empty_like(old)
    step[low] = (2.0 * r[low] + (1.0 - 2.0 * r[low]) * (1.0 - below[low]) ** e) ** (1.0 / e) - 1.0
    high = ~low
    step[high] = 1.0 - (2.0 * (1.0 - r[high]) + 2.0 * (r[high] - 0.5) * (1.0 - above[high]) ** e) ** (1.0 / e)
    y = x.copy()
    y[mask] = np.clip(old + step * width, lower, upper)
    return y, True


def _exploratory_cuckoo(run, rng, n=10, discarded=0.25, printed=True):
    """Exploratory cuckoo search (ECS) of Abed-alguni et al. (2021).

    With ``printed`` true, the Levy flight, the Jaya mutation, and the Gaussian perturbation follow
    the equations printed in the article. With ``printed`` false, they follow the works that the
    article cites for them.
    """
    d, lower, upper = run.dim, run.lower, run.upper
    beta = 1.5
    mantegna = (gamma(1.0 + beta) * sin(pi * beta / 2.0)
                / (gamma((1.0 + beta) / 2.0) * beta * 2.0 ** ((beta - 1.0) / 2.0))) ** (1.0 / beta)

    def opposite(x):
        center = 0.5 * (lower + upper)
        return np.clip(center + center - x, lower, upper)

    def levy(x, best):
        if printed:
            alpha = 3.0 - 2.0 * rng.random()
            step = (1.0 - rng.random(d)) ** (-1.0 / alpha)
            sign = np.where(rng.random(d) < 0.5, -1.0, 1.0)
            return np.clip(x + sign * step, lower, upper)
        u, v = rng.standard_normal(d) * mantegna, rng.standard_normal(d)
        step = u / np.abs(v) ** (1.0 / beta)
        return np.clip(x + 0.01 * step * (x - best) * rng.standard_normal(d), lower, upper)

    def jaya(x, best, worst):
        r1, r2 = rng.random(d), rng.random(d)
        if printed:
            return np.clip(x + r1 * best + r2 * worst, lower, upper)
        return np.clip(x + r1 * (best - np.abs(x)) - r2 * (worst - np.abs(x)), lower, upper)

    def gaussian(x):
        if printed:
            density = np.exp(-2.0 * (x - 1.0) ** 2) / (0.5 * sqrt(2.0 * pi))
            return np.clip(rng.random(d) * density, lower, upper)
        return np.clip(x * (1.0 + rng.standard_normal(d)), lower, upper)

    def value(trial, parent, f_parent):                  # an unchanged copy keeps the value of its parent
        return f_parent if np.array_equal(trial, parent) else run.evaluate(trial)

    half = n // 2
    x = np.empty((n, d))
    x[:half] = lower + (upper - lower) * rng.random((half, d))
    x[half:] = opposite(x[:half])
    fx = np.array([run.evaluate(v) for v in x])
    n_discarded = min(_round_half_up(discarded * n), n - 1)
    while True:
        best, worst = x[int(np.argmin(fx))].copy(), x[int(np.argmax(fx))].copy()
        i, j, k = (int(v) for v in _distinct(rng, n, 3))
        trials = [levy(x[i], best), jaya(x[j], best, worst), _polynomial_mutation(x[k], lower, upper, rng)[0]]
        values = [value(t, x[q], fx[q]) for t, q in zip(trials, (i, j, k))]
        rivals = [int(v) for v in _distinct(rng, n, 3)]
        for trial, f_trial, q in zip(trials, values, rivals):
            if f_trial < fx[q]:
                x[q], fx[q] = trial, f_trial
        for q in np.argsort(fx, kind="stable")[n - n_discarded:]:
            x[q] = gaussian(x[q])
            fx[q] = run.evaluate(x[q])
        for q in np.argsort(fx, kind="stable")[n - n_discarded:]:
            x[q] = lower + (upper - lower) * rng.random(d)
            fx[q] = run.evaluate(x[q])
        q = int(np.argmin(fx))
        mirrored = opposite(x[q])
        f_mirrored = run.evaluate(mirrored)
        if f_mirrored < fx[q]:
            x[q], fx[q] = mirrored, f_mirrored


def _island_cuckoo(run, rng, islands=12, n=10, discarded=0.25, period=100, migrants=0.2):
    """Island-based cuckoo search with polynomial mutation (iCSPM) of Abed-alguni (2019)."""
    d, lower, upper = run.dim, run.lower, run.upper
    x = lower + (upper - lower) * rng.random((islands, n, d))
    fx = np.array([[run.evaluate(v) for v in island] for island in x])
    n_discarded, n_migrants = min(_round_half_up(discarded * n), n - 1), int(n * migrants + 1e-9)
    while True:
        for q in range(islands):
            for _ in range(period):
                a = _index(rng, n)
                trial, changed = _polynomial_mutation(x[q, a], lower, upper, rng)
                f_trial = run.evaluate(trial) if changed else fx[q, a]
                b = _index(rng, n)
                if f_trial < fx[q, b]:
                    x[q, b], fx[q, b] = trial, f_trial
                for w in np.argsort(fx[q], kind="stable")[n - n_discarded:]:
                    x[q, w] = lower + (upper - lower) * rng.random(d)
                    fx[q, w] = run.evaluate(x[q, w])
        ring = np.argsort(rng.random(islands), kind="stable")
        order = [np.argsort(fx[q], kind="stable") for q in range(islands)]
        moving = [(x[q, order[q][:n_migrants]].copy(), fx[q, order[q][:n_migrants]].copy()) for q in range(islands)]
        for q in range(islands):
            source, target = int(ring[q]), int(ring[(q + 1) % islands])
            replaced = order[target][n - n_migrants:]
            x[target, replaced], fx[target, replaced] = moving[source]


# ---------------------------------------------------------------------------------------- local search alone --
def _descents(run, rng, restarts=True):
    """L-BFGS-B from random points, each descent with the evaluation limit of a descent of EGRO.

    Without ``restarts``, the run ends after the first descent.
    """
    limit = resolve(DEFAULTS["EGRO-CMA"], {}, run.dim).T_g
    bounds = [(run.lower, run.upper)] * run.dim
    while run.remaining > 0:
        start = rng.uniform(run.lower, run.upper, run.dim)
        cap = min(limit, run.remaining)
        scipy_minimize(run.evaluate, start, method="L-BFGS-B", bounds=bounds, options={"maxfun": cap, "maxiter": cap})
        if not restarts:
            break


_ALGORITHMS = {
    "CMA-ES": _cma_es,
    "IPOP-CMA-ES": lambda run, rng: _cma_es(run, rng, restarts=True),
    "L-SHADE": _l_shade,
    "DE": _differential_evolution,
    "PSO": _particle_swarm,
    "GWO": _grey_wolf,
    "WOA": _whale,
    "ECS": _exploratory_cuckoo,
    "ECS (cited operators)": lambda run, rng: _exploratory_cuckoo(run, rng, printed=False),
    "iCSPM": _island_cuckoo,
    "L-BFGS-B": lambda run, rng: _descents(run, rng, restarts=False),
    "L-BFGS-B multistart": _descents,
}
METHODS = tuple(_ALGORITHMS)
