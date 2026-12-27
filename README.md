# Echo-Guided Rescue Optimization (EGRO)

EGRO is a method for the minimization of functions of bounded variables, such as the cost of an engineering design
evaluated by a simulation. This repository contains its Python library. The user provides the function and the bounds
of the variables; the library returns the best point found within a given number of evaluations. No gradient and no
starting point are required.

Two instantiations are ready to use: EGRO-CMA, whose population search is CMA-ES, and EGRO-PSO, whose population search
is a particle swarm. The gradient, the local method, the parameters, and the population search itself can be exchanged,
so that a variant can be chosen for each problem.

The method is described in the paper:

> V. S. Vianna and T. H. Machado. *Echo-Guided Rescue Optimization: a gradient-guided hybrid metaheuristic for
> engineering optimization problems*. Manuscript under review.

The link to the paper will be added here after its publication.

![Two cycles of EGRO-CMA on a function of two variables](examples/figures/echo_two_variables.png)

*Two cycles of EGRO-CMA on a function with four minima (dark regions). Left: the descent stops in a local minimum, and
the rescue group finds a better basin far from the echo of the descent (Case 2). Right: a new descent starts from the
best position of that group and reaches the global minimum, and its rescue group finds nothing better (Case 1).*

## How the method works

The method keeps a queue of seeds and repeats a cycle until the budget of evaluations is spent. Each cycle has four
elements:

- **Descent:** a gradient method (L-BFGS-B) takes the seed to a landing point. The path between the two points is the
  echo of the descent. It gives a direction $e$ and a distance $\Delta$.
- **Region:** the echo defines an ellipsoid whose major axis follows $e$. The landing point is one of its foci, and its
  center $\mu$ lies ahead of that point, in the territory that the descent did not reach. A long descent gives a small
  ellipsoid, and a short descent gives a large one.
- **Rescue group:** a population search starts from a Gaussian with the shape of the ellipsoid. It knows the value of
  the landing point, which is the first best position of the group.
- **Classification:** after some iterations, the isolation index $\rho$ tells whether the best position of the group is
  still inside the region.

The semi-axis of the ellipsoid along the descent decreases with the distance, down to a minimum value:

$$\sigma_{\mathrm{long}} := \max \left( \frac{\sigma_{\mathrm{ref}}}{1 + \Delta / \sigma_{\mathrm{ref}}},~ \sigma_{\min} \right)~,$$

and the other semi-axes are $\sigma_{\mathrm{short}} := \beta_r \sigma_{\mathrm{long}}$. The isolation index of a
position $x$ is its squared distance from the center, with each axis measured in units of its semi-axis:

$$\rho(x) := \frac{\left( (x - \mu) \cdot e \right)^2}{\sigma_{\mathrm{long}}^2} + \frac{\left\| (x - \mu) - \left( (x - \mu) \cdot e \right) e \right\|^2}{\sigma_{\mathrm{short}}^2}~.$$

The index of the landing point is always $1 - \beta_r^2$, because this point is a focus of the ellipsoid. The threshold
$\alpha_{\mathrm{in}}$ is this value plus a margin, and it separates two cases:

- **Case 1:** the index is below the threshold. The group continues to search around its best position, and a last
  descent refines the result.
- **Case 2:** the index is equal to or above the threshold. The group was drawn out of the region, so it ends, and its
  best position becomes the seed of a new descent.

When the queue is empty, a new seed is drawn at random. Every evaluation of the function counts in the budget,
including those of the finite differences.

## Installation

The library requires Python 3.9 or newer.

```bash
pip install git+https://github.com/viniciuserra/egro-optimization.git
```

To run the examples, clone the repository:

```bash
git clone https://github.com/viniciuserra/egro-optimization.git
cd egro-optimization
pip install -e .
pip install -r requirements.txt
```

The library depends on NumPy, SciPy, and the package [`cma`](https://github.com/CMA-ES/pycma), which provides CMA-ES.

## Quick start

```python
import egro


def cost(x):                          # x is an array with one value per variable
    return (x[0] - 1.0) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2


bounds = [(-5.0, 5.0), (-5.0, 5.0)]   # one pair (lower, upper) per variable

result = egro.minimize(cost, bounds, method="EGRO-CMA", seed=0)
print(result.x, result.f)
```

`method="EGRO-PSO"` selects the other instantiation, and `egro.egro_cma(cost, bounds)` and
`egro.egro_pso(cost, bounds)` are shortcuts for the two calls. `egro.maximize` receives the same arguments. The bounds
can be given in three forms:

- a list with one pair `(lower, upper)` per variable;
- a single pair and the number of variables, as in `egro.minimize(cost, (-5.0, 5.0), dim=10)`;
- a `scipy.optimize.Bounds` object.

Variables with different bounds are scaled internally, so they do not need to have similar magnitudes. The budget is
10,000 evaluations per variable, as in the paper, and `max_evals` changes it.

Inequality constraints are written as values that are negative or zero when they are satisfied. `egro.penalize` adds
their violation to the cost:

```python
def constraints(x):
    return [x[0] + x[1] - 1.5, x[0] ** 2 - x[1]]


result = egro.minimize(egro.penalize(cost, constraints), bounds, seed=0)
```

A problem can also be solved from the command line. The Python file defines `cost`, `bounds`, and, when there are any,
`constraints`:

```bash
python -m egro examples/absorbers.py --method EGRO-CMA --max-evals 15000 --seed 0 --output result.json
```

After a run, `result.x` is the best point, `result.f` its value, and `result.evals` the number of evaluations.
`result.history` gives the convergence curve, `result.cycles` the record of every cycle, and `print(result)` a summary
with the work of each stage.

## Choosing the variant

Every part of the method has an argument. The defaults are the choices of the paper.

| Part | Argument | Options |
|---|---|---|
| Population search | `method` | `"EGRO-CMA"` (default), `"EGRO-PSO"`, or a class with the methods `explore` and `exploit` |
| Gradient | `gradient` | `"forward"` (default) and `"central"` finite differences, or a function that returns the gradient |
| Local method | `descent` | `"L-BFGS-B"` (default), `"SLSQP"`, `"TNC"`, `"Powell"`, `"Nelder-Mead"`, or a function |
| Starting points | `x0` | One or more known designs, which become the first seeds |
| Budget | `max_evals` | Number of evaluations |
| Stopping | `target`, `callback` | A value to reach, or a function called after each cycle that returns `True` to stop |
| Cost of the gradient | `gradient_cost` | Evaluations charged for each call of the gradient function (0 by default) |

For example, the call below uses the swarm, an exact gradient, and larger groups:

```python
result = egro.minimize(cost, bounds, method="EGRO-PSO", gradient=my_gradient, n_p=30)
```

EGRO-CMA is the main instantiation of the paper. EGRO-PSO spends less time per iteration, which matters when the
function is fast, and it also accepts problems with one variable. The notebook
[02_choosing_the_variant.ipynb](examples/02_choosing_the_variant.ipynb) compares the options and shows how to write
another population search.

## The parameters

The parameters are given by name in the same call. `egro.defaults("EGRO-CMA")` returns the default values.
The default values were selected with [irace](https://doi.org/10.1016/j.orp.2016.09.002) on the 24 functions of the BBOB
suite, which are not used in the comparison of the paper. The exceptions are the coefficients `w`, `c1`, and `c2` of
EGRO-PSO, taken from Clerc and Kennedy.

| Parameter | EGRO-CMA | EGRO-PSO | Meaning |
|---|---|---|---|
| `n_s` | 10 | 5 | Initial seeds, drawn at random inside the bounds. |
| `T_g` | 1000 | 5000 | Maximum number of evaluations of a descent, finite differences included. It can be a function of the number of variables, such as `lambda d: 100 * d`. |
| `sigma_ref` | 0.30 | 0.30 | Reference spread $\sigma_{\mathrm{ref}}$ of the ellipsoid, as a fraction of the width of the bounds. |
| `sigma_min` | 0.05 | 0.005 | Minimum spread $\sigma_{\min}$ of the ellipsoid, as a fraction of the width of the bounds. |
| `beta_r` | 0.5 | 0.5 | Ratio $\beta_r$ between the minor and the major axes of the ellipsoid. |
| `margin` | 0.25 | 0.10 | Distance between the threshold and the index of the landing point: $\alpha_{\mathrm{in}} = 1 - \beta_r^2$ + `margin`. |
| `sigma_dist` | 0.75 | 1.0 | Initial spread of the group, in units of the major semi-axis. |
| `n_p` | 30 | 20 | Agents per group. |
| `T_diag` | 120 | 180 | Iterations of the group before the classification. |
| `T_inner` | 2400 | 300 | Maximum number of iterations of a group in Case 1. |
| `N_spawn` | 40 | 20 | Maximum number of seeds that Case 2 adds to the queue. |

EGRO-PSO has seven more parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `w`, `c1`, `c2` | 0.729, 1.494, 1.494 | Inertia, cognitive, and social coefficients before the classification (Clerc and Kennedy). |
| `w_e`, `c1_e`, `c2_e` | 0.6, 1.7, 1.7 | The same coefficients in Case 1. |
| `beta_mpd` | 0.01 | The swarm stops when the mean distance between its agents falls to this fraction of the initial one. |

## Other tools

| Module or function | Content |
|---|---|
| `egro.baselines` | The algorithms compared with EGRO in the paper, with the same call: `baselines.minimize(cost, bounds, method="L-SHADE")`. `baselines.METHODS` lists them. |
| `egro.benchmarks` | Test functions and engineering problems, with their bounds and best known values. They include the real-world problems of the paper. |
| `egro.EGRO` | The optimizer as an object, for the same options in several problems. |
| `egro.echo.Echo` | The ellipsoid and the isolation index. |

## Examples

The notebooks in [`examples/`](examples) are stored with their outputs, so they can be read on GitHub without running
them.

| Notebook | Content |
|---|---|
| [01_quickstart.ipynb](examples/01_quickstart.ipynb) | Design of vibration absorbers: function and bounds, one run, several runs, constraints, and the command line. |
| [02_choosing_the_variant.ipynb](examples/02_choosing_the_variant.ipynb) | Population search, gradient, local method, parameters, stopping conditions, and a population search written by the user. |
| [03_inside_a_run.ipynb](examples/03_inside_a_run.ipynb) | The two cases drawn on a function of two variables, the isolation index, and the work of each stage. |
| [04_engineering_problems.ipynb](examples/04_engineering_problems.ipynb) | Four classical design problems, and the ten-bar truss of the paper compared with CMA-ES and L-SHADE. |

## Experiments

The folder [`experiments/`](experiments) has the code of the experiments of the paper, written with the functions of this
library, and the result of every run. EGRO-CMA and EGRO-PSO are compared with six algorithms on the 29 functions of the
CEC 2017 suite, with 10, 30, and 50 variables, and on five real-world problems. The search is random, so each case is
repeated: 51 times in the CEC 2017 suite, and 30 times in the real-world problems.

Any run can be repeated, and the statistics can be computed from the stored runs:

```bash
python experiments/run.py cec2017 --functions 5 21 --dims 10 --runs 0-4     # 80 runs, a few minutes
python experiments/run.py real-world --problems truss                       # the ten-bar truss
python experiments/summarize.py                                             # new runs next to the stored ones
python experiments/tables.py                                                # mean errors, ranks, and tests
```

The selection of the default parameters is in [`experiments/tuning/`](experiments/tuning).

## Scope and limitations

The experiments show where the method works and where it does not:

- With finite differences, EGRO-CMA loses part of its advantage over a single run of CMA-ES as the number of variables
  grows. In the CEC 2017 suite, it had the lower mean error on 26 of the 29 functions with 10 variables, on 23 with 30, and
  on 19 with 50. The difference is significant with 10 and 30 variables, and not with 50.
- A single run of CMA-ES stops before the end of the budget. When CMA-ES restarts from random points until the end,
  EGRO-CMA has no significant advantage in this suite. The version that doubles the population at each restart had the
  lower mean error on 18, 21, and 20 functions with 10, 30, and 50 variables. It is available as
  `baselines.minimize(..., method="IPOP-CMA-ES")`, and it is worth a test on the problem of interest.
- A descent must approach a minimum within `T_g` evaluations. In the two Lennard-Jones clusters it stops long before that,
  and EGRO-CMA was not better than CMA-ES. A larger `T_g` reduced the difference in the larger cluster.
- A penalty with a kink stops the descents at the constraints. CMA-ES and L-SHADE found lighter designs than EGRO-CMA in
  the ten-bar truss.
- A descent of L-BFGS-B can end in a failed line search. SciPy then reports the last accepted point together with the
  function value of the last trial point. The landing point takes this pair as returned, so its value can differ from
  that of its position. In a control with the value of the position, the conclusions of the experiments did not change
  (see [`experiments/README.md`](experiments/README.md)).
- The variables are continuous and need finite bounds, because the region of the echo is a fraction of their width. An
  integer variable can be rounded inside the function.
- Finite differences cost $d + 1$ evaluations per gradient in $d$ variables. In problems with many variables, a gradient
  given by the user saves most of the evaluations of the descents.
- The search is random. A result should be reported as a statistic of several runs with different seeds.
- The same seed repeats a run with the same versions of the packages and a similar processor. In other conditions, the
  last digits of a calculation can change, and the run then follows another path.

## Tests

```bash
pip install pytest
pytest                 # all tests, about one minute
pytest -m "not slow"   # skips the tests that take several seconds each
```

## Citation

The paper is under review, and its reference will be added here after the publication. Until then, please cite the
archived library:

> V. S. Vianna and T. H. Machado. *EGRO: Echo-Guided Rescue Optimization*. Zenodo, 2026.
> [https://doi.org/10.5281/zenodo.25612067](https://doi.org/10.5281/zenodo.25612067).

```bibtex
@misc{vianna2026egrocode,
  title        = {{EGRO}: Echo-Guided Rescue Optimization},
  author       = {Vianna, Vinicius S. and Machado, Tiago H.},
  year         = {2026},
  howpublished = {Zenodo},
  doi          = {10.5281/zenodo.25612067},
  url          = {https://doi.org/10.5281/zenodo.25612067}
}
```

This DOI refers to all versions and leads to the latest one. Each version also has its own DOI, listed on that page.

## License and funding

The code is released under the [MIT License](LICENSE). The authors are with the School of Mechanical Engineering,
University of Campinas (Unicamp), Brazil. This work was supported by the Coordenação de Aperfeiçoamento de Pessoal de
Nível Superior (CAPES), Brazil, Finance Code 001.
