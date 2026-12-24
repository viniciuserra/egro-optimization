"""Rescue groups: the population searches that follow each descent.

An inner search is a class with two methods, and one object of the class is created for each group:

``explore(group)``
    Searches the region of the echo for ``group.T_diag`` iterations of ``group.n_p`` agents. The
    framework then computes the isolation index of the best position and classifies the group. A
    search that returns ``False`` skips the classification, and the group follows Case 2.
``exploit(group)``
    Called only in Case 1. Continues around the best position until iteration ``group.T_inner``.

The two instantiations of the paper are :class:`CMASearch` (EGRO-CMA) and :class:`SwarmSearch`
(EGRO-PSO). Any other class with these methods can be given to ``egro.minimize`` as ``method``.
"""
import sys
import warnings

import numpy as np


class Group:
    """What an inner search can use: the region, the counted objective, and the best position.

    Attributes
    ----------
    x, f : array and float
        Best position evaluated by the group and its value. They start at the landing point.
    echo : egro.echo.Echo
        Ellipsoid left by the descent.
    sigma_0 : float
        Initial scale of the group, ``sigma_dist * sigma_long / sqrt(d)``.
    rng : numpy.random.Generator
        Source of random numbers of the run.
    lower, upper : float
        Bounds of the search coordinates.
    dim, n_p, T_diag, T_inner : int
        Number of variables, agents of the group, iterations before the classification, and
        maximum number of iterations.
    parameters : namespace
        All parameters of the method.
    """

    def __init__(self, evaluator, echo, landing, f_landing, parameters, rng, steps):
        self._evaluator, self._steps, self._sampled = evaluator, steps, 0
        self.echo, self.parameters, self.rng = echo, parameters, rng
        self.x, self.f = landing.copy(), f_landing
        self.dim, self.lower, self.upper = evaluator.dim, evaluator.lower, evaluator.upper
        self.n_p, self.T_diag, self.T_inner = parameters.n_p, parameters.T_diag, parameters.T_inner
        self.sigma_0 = parameters.sigma_dist * echo.sigma_long / np.sqrt(self.dim)
        self.shape = echo.shape(self.sigma_0)
        evaluator.begin("echo sample", steps, f_landing)

    @property
    def remaining(self):
        """Evaluations left in the budget of the run."""
        return self._evaluator.remaining

    def sample(self, n):
        """Draw ``n`` positions from the Gaussian shaped by the echo, clipped to the bounds."""
        z = self.rng.standard_normal((n, self.dim))
        return np.clip(self.echo.center + z @ self.shape, self.lower, self.upper)

    def evaluate(self, x):
        """Evaluate one position, count it in the budget, and update the best of the group."""
        if self._sampled is not None:
            if self._sampled == self.n_p:                 # the first n_p agents are the sample of the echo
                self._sampled = None
                self._evaluator.begin("exploration", self._steps, self._evaluator.end())
            else:
                self._sampled += 1
        x = np.clip(np.asarray(x, dtype=float), self.lower, self.upper)
        value = self._evaluator.evaluate(x)
        if value < self.f:
            self.x, self.f = x.copy(), value
        return value

    def _exploit(self):
        """Start the exploitation step of Case 1."""
        self._sampled = None
        self._evaluator.begin("exploitation", self._steps, self.f)


def load_cma():
    """Import the package ``cma``, without its warning about matplotlib, which only its own plots need."""
    if "cma" not in sys.modules:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Could not import matplotlib")
            import cma
    return sys.modules["cma"]


class CMASearch:
    """CMA-ES as the inner search (EGRO-CMA).

    The first generation is drawn from the Gaussian shaped by the echo, and CMA-ES adapts the
    distribution from there. In Case 1, a new CMA-ES starts at the best position with an isotropic
    distribution and half of the initial scale. Each phase also ends when a termination criterion
    of the ``cma`` package is met.
    """

    minimum_dim = 2

    def explore(self, group):
        self._run(group, [0.0] * group.dim, 1.0, group.T_diag * group.n_p,
                  lambda y: group.echo.center + group.shape @ y)

    def exploit(self, group):
        start = np.clip(group.x, group.lower, group.upper).tolist()
        self._run(group, start, group.sigma_0 / 2, (group.T_inner - group.T_diag) * group.n_p, lambda y: y)

    @staticmethod
    def _run(group, start, step, max_evals, position):
        cma = load_cma()
        options = cma.CMAOptions()
        options["maxfevals"] = max_evals
        options["popsize"] = group.n_p
        options["verbose"] = -9
        # the generator is given to the package, which then leaves the global state of NumPy untouched
        options["seed"] = np.nan
        options["randn"] = np.random.RandomState(int(group.rng.integers(1, 100000))).randn
        strategy = cma.CMAEvolutionStrategy(start, step, options)
        while not strategy.stop() and group.remaining >= group.n_p:
            population = strategy.ask()
            strategy.tell(population, [group.evaluate(position(np.asarray(y))) for y in population])


class SwarmSearch:
    """Particle swarm with the coefficients of Clerc and Kennedy as the inner search (EGRO-PSO).

    The swarm starts from the Gaussian shaped by the echo and is attracted by the best position
    of the group, which can be the landing point itself. In Case 1, the same swarm continues with
    the exploitation coefficients. The swarm stops when its mean pairwise distance collapses.
    """

    minimum_dim = 1

    def explore(self, group):
        p = group.parameters
        self.positions = group.sample(group.n_p)
        limit = 2.0 * group.echo.sigma_long / np.sqrt(group.dim)
        self.velocities = group.rng.uniform(-limit, limit, self.positions.shape)
        self.best_values = np.array([group.evaluate(x) for x in self.positions])
        self.best_positions = self.positions.copy()
        self.initial_spread = mean_pairwise_distance(self.positions)
        return self._iterate(group, group.T_diag, p.w, p.c1, p.c2)

    def exploit(self, group):
        p = group.parameters
        self._iterate(group, group.T_inner - group.T_diag, p.w_e, p.c1_e, p.c2_e)

    def _iterate(self, group, iterations, w, c1, c2):
        """Move the swarm. Returns ``False`` when it collapses before the last iteration ends."""
        rng, shape = group.rng, self.positions.shape
        for _ in range(iterations):
            r1, r2 = rng.random(shape), rng.random(shape)
            self.velocities = (w * self.velocities + c1 * r1 * (self.best_positions - self.positions)
                               + c2 * r2 * (group.x - self.positions))
            self.positions = np.clip(self.positions + self.velocities, group.lower, group.upper)
            values = np.array([group.evaluate(x) for x in self.positions])
            better = values < self.best_values
            self.best_positions[better], self.best_values[better] = self.positions[better], values[better]
            spread = mean_pairwise_distance(self.positions)
            if self.initial_spread > 0 and spread < group.parameters.beta_mpd * self.initial_spread:
                return False
        return True


def mean_pairwise_distance(positions):
    """Mean distance between the pairs of agents of a swarm."""
    n = len(positions)
    if n < 2:
        return 0.0
    distances = np.linalg.norm(positions[:, None] - positions[None], axis=2)
    return float(distances[np.triu_indices(n, k=1)].mean())


SEARCHES = {"EGRO-CMA": CMASearch, "EGRO-PSO": SwarmSearch}
