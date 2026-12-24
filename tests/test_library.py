"""Tests of the library. Run with ``pytest`` from the root of the repository.

The tests cover the geometry of the echo, the classification, the evaluation budget, the options
of the method, the custom inner searches, the test problems, and the comparison algorithms. The
ones marked ``slow`` take a few seconds each; skip them with ``pytest -m "not slow"``.
"""
import json
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pytest

import egro
from egro import baselines, benchmarks
from egro._evaluator import Evaluator, parse_bounds
from egro.echo import Echo
from egro.groups import load_cma, mean_pairwise_distance

METHODS = ["EGRO-CMA", "EGRO-PSO"]
SMALL_GROUPS = dict(n_s=5, n_p=15, T_g=500, T_diag=60, T_inner=300)     # many cycles in a short run


class Recorder:
    """Objective that stores every point it receives."""

    def __init__(self, f):
        self.f, self.points = f, []

    def __call__(self, x):
        self.points.append(np.array(x))
        return self.f(x)


def quadratic(x):
    return float(np.sum((x - 1.0) ** 2))


# --------------------------------------------------------------------- geometry --
def test_echo_follows_the_equations_of_the_paper():
    start, landing = np.array([0.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0])
    echo = Echo(start, landing, width=10.0, sigma_ref=0.3, sigma_min=0.02, beta_r=0.5)
    assert np.allclose(echo.direction, [0.6, 0.8, 0.0])
    assert echo.sigma_long == pytest.approx(3.0 / (1.0 + 5.0 / 3.0))
    assert echo.sigma_short == pytest.approx(echo.sigma_long / 2)
    focus = np.sqrt(echo.sigma_long ** 2 - echo.sigma_short ** 2)
    assert np.allclose(echo.center, landing + focus * echo.direction)


@pytest.mark.parametrize("beta_r", [0.25, 0.5, 0.9])
@pytest.mark.parametrize("dim", [2, 10, 50])
def test_index_at_the_landing_point_does_not_depend_on_the_dimension(beta_r, dim):
    rng = np.random.default_rng(dim)
    echo = Echo(rng.uniform(-5, 5, dim), rng.uniform(-5, 5, dim), 10.0, 0.3, 0.02, beta_r)
    assert echo.index(echo.landing) == pytest.approx(1 - beta_r ** 2)
    assert echo.index(echo.center) == 0.0
    assert echo.index(echo.center + echo.sigma_long * echo.direction) == pytest.approx(1.0)


def test_long_descents_give_small_regions_with_a_floor():
    start = np.zeros(4)
    sizes = [Echo(start, np.full(4, step), 100.0, 0.3, 0.02, 0.5).sigma_long for step in (0.0, 5.0, 20.0, 5000.0)]
    assert sizes[0] == pytest.approx(30.0) and sizes == sorted(sizes, reverse=True)
    assert sizes[-1] == pytest.approx(2.0)
    assert np.array_equal(Echo(start, start, 100.0, 0.3, 0.02, 0.5).direction, [1.0, 0.0, 0.0, 0.0])


def test_group_covariance_has_the_axes_of_the_echo():
    d, sigma_0 = 6, 0.7
    echo = Echo(np.zeros(d), np.arange(1.0, d + 1), 10.0, 0.3, 0.02, 0.5)
    m = echo.shape(sigma_0)
    values, vectors = np.linalg.eigh(m @ m.T / sigma_0 ** 2)
    assert np.sum(values) / d == pytest.approx(1.0)                              # unit mean eigenvalue
    assert values[-1] / values[0] == pytest.approx(4.0)                          # (1 / beta_r)**2
    assert abs(vectors[:, -1] @ echo.direction) == pytest.approx(1.0)


def test_mean_pairwise_distance():
    assert mean_pairwise_distance(np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]])) == pytest.approx(10 / 3)
    assert mean_pairwise_distance(np.zeros((1, 2))) == 0.0


# ----------------------------------------------------------------------- bounds --
def test_forms_of_the_bounds():
    from scipy.optimize import Bounds

    for bounds, dim in [([(0, 1), (0, 1), (0, 1)], None), ((0, 1), 3), ([(0, 1)], 3), (Bounds([0, 0, 0], [1, 1, 1]), None)]:
        lower, upper = parse_bounds(bounds, dim)
        assert lower.tolist() == [0, 0, 0] and upper.tolist() == [1, 1, 1]
    assert parse_bounds([(0, 1), (2, 5)])[1].tolist() == [1, 5]                  # two variables: pairs, not vectors


@pytest.mark.parametrize("bounds, dim", [((0, 1), None), ([(0, 1), (1, 1)], None), ([(0, np.inf)], None),
                                         ([(0, 1), (0, 1)], 3), ([0, 1, 2], None)])
def test_invalid_bounds(bounds, dim):
    with pytest.raises(ValueError):
        parse_bounds(bounds, dim)


@pytest.mark.parametrize("method", METHODS)
def test_no_evaluation_outside_the_bounds(method):
    f = Recorder(lambda x: float(np.sum(x)))                                     # the minimum is at a corner
    bounds = [(-1.0, 2.0), (10.0, 1000.0), (0.0, 1e-3)]
    result = egro.minimize(f, bounds, method, max_evals=3000, seed=0)
    points = np.array(f.points)
    lower, upper = np.array(bounds).T
    assert np.all(points >= lower) and np.all(points <= upper)
    assert np.allclose(result.x, lower) and result.f == pytest.approx(9.0)


# ----------------------------------------------------------------------- budget --
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("budget", [1, 7, 40, 333, 2500])
def test_the_budget_is_exact_and_the_best_point_is_returned(method, budget):
    problem = benchmarks.rastrigin(5)
    f = Recorder(problem)
    result = egro.minimize(f, problem.bounds, method, max_evals=budget, seed=3)
    values = [problem(x) for x in f.points]
    assert result.evals == len(f.points) == budget and result.stop == "budget"
    assert result.f == min(values) and problem(result.x) == result.f
    assert result.history[1][-1] == result.f and result.history[0][-1] == budget
    assert sum(row["evals"] for row in result.stages()) == budget


def test_default_budget_is_the_one_of_the_paper():
    assert Evaluator(quadratic, (0, 1), dim=7).max_evals == 70_000


@pytest.mark.parametrize("method", METHODS)
def test_target_and_callback_end_the_run(method):
    result = egro.minimize(quadratic, [(-5, 5)] * 6, method, max_evals=50_000, seed=0, target=1e-6)
    assert result.stop == "target" and result.f <= 1e-6 and result.evals < 50_000
    seen = []
    result = egro.minimize(benchmarks.rastrigin(6), [(-5, 5)] * 6, method, max_evals=50_000, seed=0,
                           callback=lambda cycle: seen.append(cycle.evals) or len(seen) == 3)
    assert result.stop == "callback" and len(seen) == 3 and result.evals == seen[-1]


# --------------------------------------------------------------------- results --
@pytest.mark.parametrize("method", METHODS)
def test_same_seed_same_run(method):
    problem = benchmarks.ackley(4)
    a, b, c = (egro.minimize(problem, problem.bounds, method, max_evals=4000, seed=s) for s in (5, 5, 6))
    assert np.array_equal(a.x, b.x) and a.f == b.f and a.improvements == b.improvements
    assert not np.array_equal(a.x, c.x)


def test_the_global_random_state_is_left_untouched():
    np.random.seed(11)
    before = np.random.get_state()[1].copy()
    egro.minimize(quadratic, [(-5, 5)] * 3, "EGRO-CMA", max_evals=3000, seed=0)
    baselines.minimize(quadratic, [(-5, 5)] * 3, "CMA-ES", max_evals=1000, seed=0)
    assert np.array_equal(before, np.random.get_state()[1])


@pytest.mark.parametrize("method", METHODS)
def test_classification_and_cycles(method):
    problem = benchmarks.rastrigin(4)
    result = egro.minimize(problem, problem.bounds, method, max_evals=30_000, seed=1, **SMALL_GROUPS)
    alpha_in = result.parameters["alpha_in"]
    assert alpha_in == pytest.approx(1 - result.parameters["beta_r"] ** 2 + result.parameters["margin"])
    assert result.n_descents == len(result.cycles) and result.n_case1 + result.n_case2 <= result.n_descents
    assert result.n_case1 > 0 and result.n_case2 > 0
    for cycle in result.cycles:
        if cycle.case == 1:
            assert cycle.rho < alpha_in
        elif cycle.case == 2 and method == "EGRO-CMA":                           # a swarm can also collapse early
            assert cycle.rho >= alpha_in
        if cycle.origin == "case 2":                                             # the seed is the best of its parent
            parent = result.cycles[cycle.parent]
            assert parent.case == 2 and np.array_equal(cycle.seed, parent.group_x)
        for step in cycle.steps:
            assert step.f_out <= step.f_in
    assert sum(c.origin == "initial" for c in result.cycles) <= result.parameters["n_s"]


def test_queue_respects_the_limit_of_case_2_seeds():
    problem = benchmarks.rastrigin(4)
    for limit in (0, 2):
        result = egro.minimize(problem, problem.bounds, "EGRO-PSO", max_evals=20_000, seed=1, N_spawn=limit, **SMALL_GROUPS)
        assert sum(c.origin == "case 2" for c in result.cycles) <= limit < result.n_case2
        assert sum(c.origin == "refill" for c in result.cycles) > 0


def test_starting_points_come_first():
    f = Recorder(quadratic)
    result = egro.minimize(f, [(-5, 5), (0, 10)], max_evals=2000, seed=0, x0=[[2.0, 3.0], [-4.0, 9.0]])
    assert np.allclose(f.points[0], [2.0, 3.0])
    assert np.allclose(result.cycles[1].seed, [-4.0, 9.0])
    assert result.cycles[0].origin == "initial"
    with pytest.raises(ValueError):
        egro.minimize(quadratic, [(-5, 5), (0, 10)], x0=[1.0, 2.0, 3.0])


def test_maximize_mirrors_minimize():
    problem = benchmarks.rastrigin(3)
    low = egro.minimize(problem, problem.bounds, max_evals=3000, seed=2)
    high = egro.maximize(lambda x: -problem(x), problem.bounds, max_evals=3000, seed=2)
    assert np.array_equal(low.x, high.x) and high.f == -low.f
    assert high.history[1][-1] >= high.history[1][0]


def test_summary_and_pickle():
    result = egro.minimize(quadratic, [(-5, 5)] * 3, max_evals=2000, seed=0)
    text = str(result)
    assert "EGRO-CMA" in text and "initial descent" in text and "refinement" in text
    again = pickle.loads(pickle.dumps(result))
    assert np.array_equal(again.x, result.x) and again.n_case1 == result.n_case1
    assert result.best_at(result.evals) == result.f and np.isnan(result.best_at(0))


# --------------------------------------------------------------------- variants --
@pytest.mark.parametrize("method", METHODS)
def test_exact_gradient_costs_no_evaluations_unless_charged(method):
    problem = benchmarks.rosenbrock(12)
    options = dict(max_evals=6000, seed=0, gradient=benchmarks.rosenbrock_gradient)
    free = egro.minimize(problem, problem.bounds, method, **options)
    charged = egro.minimize(problem, problem.bounds, method, gradient_cost=1, **options)
    assert free.gradient_evals > 0 and free.evals == 6000 == charged.evals
    calls = Recorder(problem)
    charged = egro.minimize(calls, problem.bounds, method, gradient_cost=1, **options)
    assert len(calls.points) + charged.gradient_evals == 6000


def test_gradient_is_scaled_to_the_unit_cube():
    bounds = [(-5.0, 10.0), (0.0, 400.0), (-1.0, 1.0)]
    scale = np.array([1.0, 0.01, 10.0])

    def f(x):
        return float(np.sum((scale * x - 0.5) ** 2))

    result = egro.minimize(f, bounds, max_evals=2000, seed=0, gradient=lambda x: 2 * scale * (scale * x - 0.5))
    assert result.f < 1e-12 and np.allclose(scale * result.x, 0.5, atol=1e-5)
    with pytest.raises(ValueError):
        egro.minimize(f, bounds, max_evals=2000, seed=0, gradient=lambda x: x[:2])


@pytest.mark.parametrize("descent", ["L-BFGS-B", "TNC", "SLSQP", "Powell", "Nelder-Mead"])
def test_local_solvers(descent):
    f = Recorder(quadratic)
    result = egro.minimize(f, [(-5, 5)] * 4, descent=descent, max_evals=8000, seed=0, T_g=300)
    assert result.f < 1e-6 and len(f.points) == 8000
    descents = [s.n_evals for c in result.cycles for s in c.steps if s.stage.endswith("descent")]
    assert max(descents) <= 300 + 2 * 5                                          # SciPy ends its last gradient


def test_central_differences_and_custom_descent():
    central = egro.minimize(quadratic, [(-5, 5)] * 4, gradient="central", max_evals=3000, seed=0)
    assert central.f < 1e-10

    def coordinate_search(f, x0, bounds, gradient):
        x, fx, step = x0.copy(), f(x0), 1.0
        while True:                                                              # the library ends it at T_g
            for i in range(len(x)):
                for sign in (1, -1):
                    y = x.copy()
                    y[i] += sign * step
                    fy = f(y)
                    if fy < fx:
                        x, fx = y, fy
            step /= 2

    result = egro.minimize(quadratic, [(-5, 5)] * 3, descent=coordinate_search, max_evals=5000, seed=0, T_g=200)
    assert result.f < 1e-8 and result.cycles[0].steps[0].n_evals == 200


class RandomWalk:
    """Smallest possible inner search: Gaussian steps around the best position of the group."""

    parameters = {"step": 0.5}

    def explore(self, group):
        for x in group.sample(group.n_p):
            group.evaluate(x)
        self.walk(group, group.T_diag * group.n_p - group.n_p)

    def exploit(self, group):
        self.walk(group, (group.T_inner - group.T_diag) * group.n_p)

    def walk(self, group, n):
        for _ in range(n):
            step = group.parameters.step * group.sigma_0 * group.rng.standard_normal(group.dim)
            group.evaluate(group.x + step)


def test_custom_inner_search():
    result = egro.minimize(quadratic, [(-5, 5)] * 4, RandomWalk, max_evals=20_000, seed=0, step=0.2)
    assert result.method == "EGRO with RandomWalk" and result.f < 1e-6
    assert result.parameters["step"] == 0.2 and result.evals == 20_000
    with pytest.raises(TypeError):
        egro.minimize(quadratic, [(-5, 5)] * 4, method=RandomWalk())             # a class is expected, not an object


def test_parameters_are_checked():
    with pytest.raises(TypeError, match="Did you mean 'max_evals'"):
        egro.EGRO(max_eval=100)
    with pytest.raises(TypeError, match="beta_mpd"):
        egro.EGRO("EGRO-CMA", beta_mpd=0.1)                                      # belongs to EGRO-PSO
    for wrong in (dict(n_p=2.5), dict(T_diag=300, T_inner=300), dict(beta_r=0.0), dict(margin=0.0), dict(sigma_min=0.5),
                  dict(method="CMA"), dict(gradient="exact"), dict(descent="BFGS"), dict(gradient_cost=-1)):
        with pytest.raises(ValueError):
            egro.EGRO(**wrong)
    with pytest.raises(ValueError):
        egro.minimize(quadratic, [(0, 1)], "EGRO-CMA")                           # CMA-ES needs two variables
    assert egro.minimize(quadratic, [(-3, 3)], "EGRO-PSO", max_evals=500, seed=0).f < 1e-10
    assert egro.defaults("EGRO-PSO")["w"] == 0.729 and "w" not in egro.defaults("EGRO-CMA")


def test_descent_limit_can_depend_on_the_dimension():
    result = egro.minimize(benchmarks.rosenbrock(20), (-5, 10), dim=20, max_evals=3000, seed=0, T_g=lambda d: 50 * d)
    assert result.parameters["T_g"] == 1000
    with pytest.warns(UserWarning, match="does not cover two"):
        egro.minimize(quadratic, (-1, 1), dim=300, max_evals=400, seed=0, T_g=500)


@pytest.mark.parametrize("method", METHODS)
def test_failed_evaluations_count_as_the_worst_value(method):
    def fragile(x):
        return np.nan if x[0] < 0 else quadratic(x)

    result = egro.minimize(fragile, [(-5, 5)] * 4, method, max_evals=8000, seed=0)
    assert np.isfinite(result.f) and result.f < 1e-6
    with pytest.raises(ValueError, match="one number"):
        egro.minimize(lambda x: x, [(-5, 5)] * 4, method)


def test_named_calls():
    options = dict(max_evals=1500, seed=4)
    assert egro.egro_cma(quadratic, [(-5, 5)] * 3, **options).x.tolist() == \
        egro.minimize(quadratic, [(-5, 5)] * 3, "EGRO-CMA", **options).x.tolist()
    assert egro.egro_pso(quadratic, (-5, 5), dim=3, **options).method == "EGRO-PSO"


# -------------------------------------------------------------------- problems --
@pytest.mark.parametrize("build", [benchmarks.sphere, benchmarks.rosenbrock, benchmarks.rastrigin, benchmarks.ackley,
                                   benchmarks.griewank, benchmarks.fm_sound_wave, benchmarks.tension_spring,
                                   benchmarks.pressure_vessel, benchmarks.welded_beam, benchmarks.speed_reducer,
                                   benchmarks.truss_10bar])
def test_best_known_values(build):
    problem = build()
    assert problem.cost(problem.x_best) == pytest.approx(problem.best_known, rel=1e-3, abs=1e-12)
    assert problem.violation(problem.x_best) < 1e-3                              # the published optima are rounded


def test_rosenbrock_gradient():
    problem, x = benchmarks.rosenbrock(6), np.linspace(-1.5, 2.0, 6)
    steps = 1e-6 * np.eye(6)
    numeric = np.array([(problem(x + s) - problem(x - s)) / 2e-6 for s in steps])
    assert np.allclose(benchmarks.rosenbrock_gradient(x), numeric, rtol=1e-6, atol=1e-4)


def test_lennard_jones_pair_and_radar_symmetry():
    pair = benchmarks.lennard_jones(2)
    assert pair(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])) == pytest.approx(-1.0)
    assert len(benchmarks.lennard_jones(15).bounds) == 45
    assert np.isfinite(benchmarks.radar_polyphase_code()(np.zeros(20)))


def test_truss_equilibrium():
    truss = benchmarks._Truss()
    u, stress = truss.solve(np.full(10, 10.0))
    assert u[3] < 0 and u[7] < 0                                                 # the loaded nodes move down
    assert np.max(np.abs(stress)) < 25.0


def test_penalty():
    f = egro.penalize(lambda x: x[0], lambda x: [1.0 - x[0], -5.0], weight=100.0)
    assert f(np.array([0.5])) == pytest.approx(50.5) and f(np.array([1.0])) == 1.0
    scalar = egro.penalize(lambda x: x[0], lambda x: 1.0 - x[0], weight=10.0)
    assert scalar(np.array([0.0])) == 10.0
    assert egro.penalize(lambda x: 1.0, lambda x: [np.nan, -1.0])(np.zeros(1)) == np.inf


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_constrained_design(method):
    problem = benchmarks.welded_beam()
    results = [egro.minimize(problem, problem.bounds, method, max_evals=20_000, seed=s) for s in range(3)]
    best = min(results, key=lambda r: r.f)
    assert problem.violation(best.x) <= 1e-8
    assert problem.cost(best.x) == pytest.approx(problem.best_known, rel=0.02)


# ------------------------------------------------------------------- baselines --
@pytest.mark.parametrize("method", baselines.METHODS)
def test_comparison_algorithms(method):
    f = Recorder(quadratic)
    result = baselines.minimize(f, [(-5, 5)] * 5, method, max_evals=3000, seed=0)
    start = quadratic(f.points[0])
    assert result.evals == len(f.points) <= 3000
    assert result.f == min(quadratic(x) for x in f.points) < start
    if result.stop == "budget":
        assert result.evals == 3000
    again = baselines.minimize(quadratic, [(-5, 5)] * 5, method, max_evals=3000, seed=0)
    assert again.f == result.f
    with pytest.raises(ValueError):
        baselines.minimize(quadratic, [(-5, 5)] * 5, "simulated annealing")


def test_cma_es_keeps_the_default_stopping_criteria_of_the_package():
    """The period of the stagnation criterion changes if the population is given, even with its default value."""
    cma = load_cma()

    def rippled(x):                                          # the ripple prevents convergence, and the run stagnates
        return float(np.sum(x ** 2) + 1e-3 * np.sin(1e6 * np.sum(x)))

    rng, dim = np.random.default_rng(0), 10
    start = rng.uniform(-5, 5, dim)
    options = cma.CMAOptions()
    options["bounds"], options["maxfevals"], options["verbose"] = [[-5] * dim, [5] * dim], 50_000, -9
    options["seed"], options["randn"] = np.nan, np.random.RandomState(int(rng.integers(1, 100000))).randn
    strategy, evals = cma.CMAEvolutionStrategy(start.tolist(), 3.0, options), 0
    while not strategy.stop():
        points = strategy.ask()
        strategy.tell(points, [rippled(np.clip(x, -5, 5)) for x in points])
        evals += len(points)
    assert "tolstagnation" in strategy.stop()
    assert baselines.minimize(rippled, [(-5, 5)] * dim, "CMA-ES", max_evals=50_000, seed=0).evals == evals


# --------------------------------------------------------- code of the experiments --
def test_first_cycles_of_the_code_of_the_experiments_are_repeated():
    """The stored values come from the code of the experiments, not from this library.

    For EGRO-CMA, only the first generation of the first group is compared. The next ones depend on the
    signs of the eigenvectors, which change between versions of the linear algebra library.
    """
    stored = json.loads((pathlib.Path(__file__).parent / "reference_runs.json").read_text(encoding="utf-8"))
    for run in stored["runs"]:
        problem = getattr(benchmarks, stored["problem"])(stored["dim"])
        f = Recorder(problem)
        result = egro.minimize(f, problem.bounds, run["method"], max_evals=stored["max_evals"], seed=stored["seed"],
                               **run["parameters"])
        assert result.cycles[0].f_landing == pytest.approx(run["f_landing"], rel=1e-4)
        first = result.cycles[0].steps[0].n_evals
        generation = np.array(f.points[first:first + len(run["first_generation"])])
        assert generation == pytest.approx(np.array(run["first_generation"]), abs=1e-3)
        for cycle, expected in zip(result.cycles, run.get("cycles", [])):
            assert cycle.case == expected["case"]
            assert cycle.f_landing == pytest.approx(expected["f_landing"], rel=1e-4)
            assert cycle.group_f == pytest.approx(expected["f_group"], rel=1e-4)
            if expected["rho"] is not None:                                      # None: the swarm collapsed early
                assert cycle.rho == pytest.approx(expected["rho"], rel=1e-3)


def test_no_warning_when_matplotlib_is_absent():
    code = ("import sys; sys.modules['matplotlib'] = None; import egro; "
            "egro.minimize(lambda x: (x ** 2).sum(), (-1, 1), dim=2, max_evals=2000, seed=0)")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=pathlib.Path(__file__).parents[1])
    assert run.returncode == 0 and "matplotlib" not in run.stderr, run.stderr


# ---------------------------------------------------------------- command line --
def test_command_line(tmp_path, capsys):
    from egro.__main__ import main

    source, target = tmp_path / "beam.py", tmp_path / "result.json"
    source.write_text("bounds = [(0.0, 4.0), (0.0, 4.0)]\n\n\ndef cost(x):\n    return x[0] + 2 * x[1]\n\n\n"
                      "def constraints(x):\n    return [1 - x[0] * x[1]]\n", encoding="utf-8")
    assert main([str(source), "--method", "EGRO-PSO", "--max-evals", "6000", "--seed", "0", "--set", "n_p=20",
                 "--output", str(target)]) == 0
    record = json.loads(target.read_text(encoding="utf-8"))
    assert record["f"] == pytest.approx(2 * np.sqrt(2), rel=1e-3) and record["parameters"]["n_p"] == 20
    assert "largest constraint" in capsys.readouterr().out
    empty = tmp_path / "empty.py"
    empty.write_text("bounds = [(0, 1)]\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main([str(empty)])
