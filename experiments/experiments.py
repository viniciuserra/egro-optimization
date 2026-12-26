"""One run of each experiment of the paper, written with the public functions of the library.

Every function receives the algorithm, the problem, and the number of the run, and returns a dictionary
with the numbers that ``run.py`` stores.
"""
import os
import re

import numpy as np

import egro
import restarts
from egro import baselines, benchmarks
from egro.results import STAGES

ORIGINS = ("initial", "case 2", "refill")                           # where the seed of a cycle comes from
TUNING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuning")

EGRO = ("EGRO-CMA", "EGRO-PSO")
MAIN = EGRO + ("CMA-ES", "L-SHADE", "DE", "PSO", "GWO", "WOA")      # algorithms of the main comparison
CUCKOO = ("ECS", "ECS (cited operators)", "iCSPM")                  # cuckoo-search variants
LOCAL = ("L-BFGS-B", "L-BFGS-B multistart")                         # the local method without the groups
RESTARTS = tuple(restarts.METHODS)                                  # the population searches without the descents
REAL_RESTARTS = ("IPOP-CMA-ES", "PSO multistart", "PSO multistart (1e-6)")   # those of the real-world problems
FUNCTIONS = (1, *range(3, 31))                                      # CEC 2017: F2 was withdrawn
DIMS = (10, 30, 50)
EVALS_PER_DIM = 10_000
CHECKPOINTS = (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)     # fractions of the budget

PROBLEMS = {"FM": benchmarks.fm_sound_wave, "radar": benchmarks.radar_polyphase_code,
            "LJ10": lambda: benchmarks.lennard_jones(10), "LJ15": lambda: benchmarks.lennard_jones(15),
            "truss": benchmarks.truss_10bar}
TRUSS_CHECKPOINTS = (200, 500, 1000, 2000, 5000, 10_000)
FEASIBILITY = 1e-4                                                  # largest normalized constraint of a feasible truss

EXPLOITATION = {"low": (0.4, 2.0, 1.0), "low2": (0.4, 1.0, 0.5), "trelea": (0.6, 1.7, 1.7), "ck": (0.729, 1.494, 1.494)}
WIDE = ("sigma_dist", "margin", "T_g", "beta_r", "n_p", "N_spawn")  # two values on each side in the sensitivity analysis


def solve(f, bounds, algorithm, max_evals, seed, **options):
    """Run one algorithm of the paper. The parameters of EGRO go in ``options``."""
    if algorithm in EGRO:
        return egro.minimize(f, bounds, algorithm, max_evals=max_evals, seed=seed, **options)
    if algorithm in restarts.METHODS:
        return restarts.minimize(f, bounds, algorithm, max_evals=max_evals, seed=seed, **options)
    return baselines.minimize(f, bounds, algorithm, max_evals=max_evals, seed=seed, **options)


def _errors(result, optimum, max_evals):
    """Final error and errors at the checkpoints. The value of a run is the best point evaluated."""
    points = [int(round(fraction * max_evals)) for fraction in CHECKPOINTS]
    record = {"error": result.f - optimum, "evals": result.evals,
              "checkpoints": [float(v) - optimum for v in result.best_at(points)]}
    if result.cycles:
        record.update(descents=result.n_descents, case1=result.n_case1, case2=result.n_case2)
    return record


# --------------------------------------------------------------------------------------- CEC 2017 functions --
def cec2017(algorithm, function, dim, run, **parameters):
    """Main comparison, with the C code of the organizers. The seed is the number of the run."""
    from cec2017 import BOUNDS, Function
    f = Function(function, dim)
    max_evals = EVALS_PER_DIM * dim
    result = solve(f, BOUNDS, algorithm, max_evals, run, dim=dim, **parameters)
    record = _errors(result, f.optimum, max_evals)
    if algorithm in EGRO:
        record["stages"] = attribution(result, f.optimum, max_evals)
    return record


def exact_gradient(algorithm, function, dim, run):
    """EGRO with the exact gradient of F1 and F3. Each gradient is charged as one evaluation."""
    from cec2017 import BOUNDS, Function
    f = Function(function, dim)
    max_evals = EVALS_PER_DIM * dim
    result = solve(f, BOUNDS, algorithm, max_evals, run, dim=dim, gradient=f.gradient(), gradient_cost=1)
    return _errors(result, f.optimum, max_evals)


def descents(algorithm, function, dim, run):
    """L-BFGS-B alone: one descent with the limit of EGRO, or restarts until the budget is spent."""
    from cec2017 import BOUNDS, Function
    f = Function(function, dim)
    max_evals = EVALS_PER_DIM * dim
    return _errors(solve(f, BOUNDS, algorithm, max_evals, run, dim=dim), f.optimum, max_evals)


# ------------------------------------------------------------------------------------ parameter sensitivity --
def bbob(algorithm, function, dim, run, **parameters):
    """One run on a BBOB function. The number of the run is the instance of the function and the seed."""
    import ioh
    f = ioh.get_problem(function, run, dim, ioh.ProblemClass.BBOB)
    max_evals = EVALS_PER_DIM * dim
    result = solve(lambda x: f(x), (-5.0, 5.0), algorithm, max_evals, run, dim=dim, **parameters)
    return _errors(result, float(f.optimum.y), max_evals)


def search_space(method):
    """Values of each parameter in the selection by irace, as text, read from ``tuning/``."""
    space = {}
    with open(os.path.join(TUNING, f"parameters_{method[-3:].lower()}.txt"), encoding="utf-8") as handle:
        for line in handle:
            match = re.match(r'(\w+)\s+""\s+([oc])\s+\((.*)\)', line)
            if match:
                space[match.group(1)] = [v.strip() for v in match.group(3).split(",")]
    return space


def configuration(method, file):
    """Configuration stored in ``tuning/``: ``start`` (before the selection) or ``selected`` (default values)."""
    with open(os.path.join(TUNING, f"{file}_{method[-3:].lower()}.txt"), encoding="utf-8") as handle:
        names, values = handle.read().split("\n")[:2]
    return dict(zip(names.split(), values.split()))


def to_library(configuration):
    """Convert a configuration of the selection, or a part of it, into arguments of the library."""
    given = dict(configuration)
    parameters = {name: float(value) for name, value in given.items() if name not in ("T_g", "T_g_unit", "exploit")}
    if "T_g" in given:
        evals = float(given["T_g"])
        parameters["T_g"] = (lambda dim: round(evals * dim / 10)) if given["T_g_unit"] == "dim" else int(evals)
    if "exploit" in given:
        parameters.update(zip(("w_e", "c1_e", "c2_e"), EXPLOITATION[given["exploit"]]))
    return parameters


def neighbors(method):
    """Changes of one parameter at a time around the default values, for the sensitivity analysis.

    The parameters in ``WIDE`` take up to two values on each side of the default, and the others one. The
    value used before the selection is always among them.
    """
    selected, start, changes = configuration(method, "selected"), configuration(method, "start"), []
    for name, values in search_space(method).items():
        if name in ("T_g_unit", "exploit"):
            chosen = [v for v in values if v != selected[name]]
        else:
            position, reach = [float(v) for v in values].index(float(selected[name])), 2 if name in WIDE else 1
            chosen = [v for i, v in enumerate(values)
                      if i != position and (abs(i - position) <= reach or float(v) == float(start[name]))]
        for value in chosen:
            change = {name: value}
            if name in ("T_g", "T_g_unit"):
                change = {"T_g": selected["T_g"], "T_g_unit": selected["T_g_unit"], **change}
            changes.append(change)
    return changes


# --------------------------------------------------------------------------------------- real-world problems --
class _FeasibleBest:
    """Objective that also keeps the best feasible cost at each checkpoint of the truss problem."""

    def __init__(self, problem, checkpoints):
        self.problem, self.checkpoints = problem, checkpoints
        self.evals, self.best, self.x, self.values = 0, np.inf, None, []

    def __call__(self, x):
        cost, constraints = self.problem.cost(x), self.problem.constraints(x)
        self.evals += 1
        if max(constraints) <= FEASIBILITY and cost < self.best:
            self.best, self.x = cost, np.array(x)
        if self.evals in self.checkpoints:
            self.values.append(self.best)
        excess = 0.0
        for g in constraints:
            excess += max(0.0, g)
        return cost + self.problem.weight * excess


def real_world(algorithm, problem, run, **parameters):
    """Four problems without constraints and the ten-bar truss, searched in the unit cube."""
    p = PROBLEMS[problem]()
    if problem == "truss":
        f = _FeasibleBest(p, TRUSS_CHECKPOINTS)
        result = solve(f, p.bounds, algorithm, TRUSS_CHECKPOINTS[-1], run, normalize=True, **parameters)
        f.values += [f.best] * (len(TRUSS_CHECKPOINTS) - len(f.values))
        return {"value": f.best, "evals": result.evals, "checkpoints": f.values, "x": f.x.tolist(),
                "violation": p.violation(f.x)}
    order = ("EGRO-CMA", "CMA-ES", "L-SHADE", "DE", "PSO", "GWO", "WOA")
    seed = 200_000 + 10_000 * list(PROBLEMS).index(problem) + run
    single = restarts.SINGLE_RUN.get(algorithm, algorithm)          # with restarts, a run starts as the single run
    seed += 1000 * order.index(single) if single in order else 0
    result = solve(p, p.bounds, algorithm, EVALS_PER_DIM * p.dim, seed, normalize=True, **parameters)
    return {"value": result.f, "evals": result.evals}


# ------------------------------------------------------------------------------------ attribution to stages --
def attribution(result, optimum, max_evals, periods=10):
    """Evaluations and improvement of each stage of EGRO in a run, after the EvoMapX framework.

    The improvement is measured as the decrease of ``log10(error + 1e-8)``. For each stage the function returns

    - ``evals``: fraction of the evaluations of the run;
    - ``gain``: fraction of the improvement of the best value of the run;
    - ``score``: convergence driver score (CDS). The budget is divided into ``periods`` parts. In each part, the
      improvements of the applications of a stage, measured from the value it receives to the value it returns,
      are averaged. The averages are added over the parts and divided by the sum over the stages.

    It also returns three records of the cycles, by the origin of their seed (``ORIGINS``):

    - ``cycles``: number of cycles;
    - ``improving``: number of cycles whose descent improves the best value of the run;
    - ``best_cycle``: origin of the cycle that found the best point of the run.
    """
    def level(value):
        return np.log10(np.maximum(value - optimum, 0.0) + 1e-8)

    n = len(STAGES)
    evals, gain, local, count = np.zeros(n), np.zeros(n), np.zeros((n, periods)), np.zeros((n, periods))
    for before, after in zip(result.improvements, result.improvements[1:]):
        if np.isfinite(before.f):
            gain[STAGES.index(after.stage)] += level(before.f) - level(after.f)
    for step in (step for cycle in result.cycles for step in cycle.steps):
        k, period = STAGES.index(step.stage), (step.evals - 1) * periods // max_evals
        evals[k] += step.n_evals
        count[k, period] += 1
        if np.isfinite(step.f_in) and np.isfinite(step.f_out):
            local[k, period] += level(step.f_in) - level(step.f_out)
    score = np.sum(np.divide(local, count, out=np.zeros_like(local), where=count > 0), axis=1)

    def share(values):
        return (values / values.sum()).tolist() if values.sum() > 0 else [0.0] * n

    cycles, improving = dict.fromkeys(ORIGINS, 0), dict.fromkeys(ORIGINS, 0)
    moments = np.array([improvement.evals for improvement in result.improvements])
    for cycle in result.cycles:
        descent = cycle.steps[0]
        cycles[cycle.origin] += 1
        improving[cycle.origin] += bool(np.any((moments > descent.evals - descent.n_evals) & (moments <= descent.evals)))
    best_cycle = next(cycle.origin for cycle in result.cycles if moments[-1] <= cycle.evals)
    return {"evals": share(evals), "gain": share(gain), "score": share(score), "cycles": list(cycles.values()),
            "improving": list(improving.values()), "best_cycle": best_cycle}
