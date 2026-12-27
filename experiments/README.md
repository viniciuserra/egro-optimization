# Experiments

This folder contains the code of the experiments of the paper, written with the functions of the library, the result of
every run, and example runs made with the library.

| File or folder | Content |
|---|---|
| `experiments.py` | One run of each experiment, written with the public functions of the library. It also has the attribution of the evaluations and of the improvement of a run to the stages of EGRO. |
| `restarts.py` | CMA-ES and PSO alone, restarted until the budget is spent. |
| `cec2017.py` | The functions of the CEC 2017 suite, computed by the C code of the organizers. The first use downloads the code and compiles it. |
| `run.py` | Command-line runner. It executes sets of runs in parallel and stores one line per run in `results/runs/`. |
| `reference/` | Runs of the paper, one row per run. |
| `results/` | Example runs made with this library. |
| `tables.py` | Computes the mean errors, the ranks, and the tests from the runs in `reference/`, and writes them to `TABLES.md`. |
| `summarize.py` | Gathers new runs into `results/*.csv` and compares them with those in `reference/`, in the file `RESULTS.md`. |
| `tuning/` | Selection of the default parameters, described in its own [README](tuning/README.md). |

The files `TABLES.md` and `RESULTS.md` are created by the two scripts and are not stored in the repository.

## The experiments

| Experiment | Problems | Algorithms | Variables | Runs |
|---|---|---|---|---|
| `cec2017` | 29 functions of the CEC 2017 suite | EGRO-CMA, EGRO-PSO, CMA-ES, L-SHADE, DE, PSO, GWO, and WOA | 10, 30, and 50 | 51 |
| `cuckoo` | The same 29 functions | Two versions of ECS, and iCSPM | 10, 30, and 50 | 51 |
| `descents` | The same 29 functions | L-BFGS-B alone, with one descent and with restarts | 10, 30, and 50 | 51 |
| `restarts` | The same 29 functions | CMA-ES and PSO alone, restarted until the budget is spent, in five versions | 10, 30, and 50 | 51 |
| `exact-gradient` | F1 and F3 | EGRO-CMA with the exact gradient | 10, 30, and 50 | 51 |
| `sensitivity` | 24 functions of the BBOB suite | EGRO-CMA and EGRO-PSO, with one parameter changed at a time | 10 and 30 | 15 |
| `sensitivity --suite cec2017` | The 29 functions of CEC 2017 | EGRO-CMA, with one parameter changed at a time | 10 and 30 | 30 and 10 |
| `real-world` | FM parameter estimation, radar polyphase design, two Lennard-Jones clusters, and a ten-bar truss | The eight algorithms of `cec2017`, and three versions of `restarts` | 6 to 45 | 30 |

A run has 10,000 evaluations per variable, and the truss has 10,000 evaluations in total. The evaluations of the finite
differences are included. The best point that a run evaluated is its result. The CEC 2017 suite has no F2, because the
organizers withdrew it.

The number of a run defines its seed. In the BBOB suite, it is also the number of the instance of the function.

The experiment `restarts` runs the population search of each method without the descents. A single run of CMA-ES stops
before the end of the budget, and a swarm can converge before it. When a run ends, each version starts another one from
random points:

| Algorithm | Restarts |
|---|---|
| `IPOP-CMA-ES` | The population doubles at each restart, as proposed by Auger and Hansen (2005). |
| `CMA-ES multistart` | The population keeps the default size of the `cma` package. |
| `CMA-ES multistart (30 agents)` | The population keeps the size of the groups of EGRO-CMA. |
| `PSO multistart` | A swarm ends when its mean pairwise distance falls below 0.01 of the initial one, as in the groups of EGRO-PSO. |
| `PSO multistart (1e-6)` | A swarm ends when this distance falls below 1e-6 of the initial one. |

The first and the last two are also in `real-world`. The library has `IPOP-CMA-ES` too, in `egro.baselines`, where the first
run stops exactly as the single run. The version of the paper waits a few more generations for an improvement before it
stops, as `restarts.py` explains. With 10 variables, the final errors of the two versions were equal in 144 of 145 runs.

## The runs of the paper

The files in `reference/` identify a run by the algorithm, the function or problem, the number of variables (`dim`), and
the number of the run (`run`). The other columns are:

| File | Columns |
|---|---|
| `cec2017_runs.csv`, `cuckoo_runs.csv`, `descents_runs.csv`, `restarts_runs.csv`, `exact_gradient_runs.csv` | `error`: final value minus the value of the optimum. `evals`: evaluations used. `solved_at`: part of the budget at which the error was already below 1e-8, among the 14 checkpoints of the CEC 2017 protocol. It is empty when the error stayed above this value. |
| `sensitivity_runs.csv` | `suite`: BBOB or CEC 2017. `parameter` and `value`: the parameter changed and its value. The parameter `default` marks the runs without a change, which for the CEC 2017 suite are in `cec2017_runs.csv`. `error`: as above. |
| `attribution_runs.csv` | For each stage of EGRO, the fraction of the evaluations (`evals_`), the fraction of the improvement (`gain_`), and the convergence driver score (`score_`). By the origin of the seed of a cycle, the number of cycles (`cycles_`) and of those whose descent improves the best value of the run (`improving_`). `best_cycle`: origin of the cycle that found the best point. |
| `real_world_runs.csv` | `value`: final value of the objective. |
| `truss_runs.csv` | `weight_200` to `weight_10000`: best feasible weight, in lb, after each number of evaluations. `violation`: largest normalized constraint of the final design. `area_1` to `area_10`: cross-section areas of this design, in square inches. |
| `published_errors.csv` | Mean errors printed in the articles of two other hybrid methods, and the number of digits printed. |

The files `sensitivity_runs.csv`, `attribution_runs.csv`, `real_world_runs.csv`, and `truss_runs.csv` do not have the number of
evaluations of a run. EGRO spends the whole budget in every run. For CMA-ES, DE, PSO, GWO, and WOA on the four problems of
the CEC 2011 suite, this number was not stored.

The paper also reports complementary runs, which `run.py` does not repeat:

| File | Content |
|---|---|
| `isolated_descents.csv` | Descents of L-BFGS-B alone from 120 uniform random points of each real-world problem, for each cap on the evaluations of a descent (`cap`). `start_value`: value at the starting point. `value`: value that SciPy returns. `value_at_position`: value of the returned position. `evals` and `iterations`: evaluations and iterations used. `status`: status code that SciPy returns. `end`: what ended the descent, by the message that SciPy returns: `converged` when it starts with CONVERGENCE, `cap` with STOP: TOTAL NO. OF F,G EVALUATIONS, and `line search` with ABNORMAL. In 29 descents the line search fails after the cap is passed: their status is 1, the same as for `cap`, and their message is ABNORMAL. |
| `lennard_jones_cap_runs.csv` | EGRO-CMA on the two Lennard-Jones clusters with `T_g` = 5,000 and the seeds of `real_world_runs.csv`. |
| `radar_matlab_runs.csv` | The radar problem on the function of the MATLAB code of the organizers, with the same seeds. `starts`: number of runs of the population search, in the versions with restarts. |
| `published_lshade.csv` | Mean error and standard deviation that Fu et al. (2025) print for L-SHADE. |
| `landing_value_runs.csv`, `landing_value_real_world.csv` | Control of the landing value: runs of EGRO-CMA and EGRO-PSO whose landing points carry the function value of their own positions, with the seeds of `cec2017_runs.csv` and of the real-world files. `descents`: number of descents of the run. `differing`: number of descents whose value from SciPy is more than 1e-9 away, in relative terms, from the value of the position. |

The radar objective of the library follows the equations of the report of the CEC 2011 suite. Its maximum runs over 2m
terms: the m autocorrelation sums and the same sums with the opposite sign. The MATLAB code of the organizers takes the
maximum over the m sums alone and never returns less than 0.5, so it is another function.

A descent of L-BFGS-B can end in a failed line search. SciPy then reports the last accepted point together with the
function value of the last trial point, which is another point. The runs of the paper and the library take this pair as
returned, so a landing point can enter its group with a value that is not that of its position. The control repeats the
runs with the value of the position, which the descent has already computed.

## Commands

Run from the root of the repository, after `pip install -e .` and `pip install -r requirements.txt`:

```bash
python experiments/run.py cec2017 --functions 5 21 --dims 10 --runs 0-4     # 80 runs, a few minutes
python experiments/run.py cec2017 --workers 24                              # the main comparison
python experiments/run.py cuckoo
python experiments/run.py descents
python experiments/run.py restarts
python experiments/run.py exact-gradient
python experiments/run.py sensitivity
python experiments/run.py sensitivity --suite cec2017
python experiments/run.py real-world
python experiments/summarize.py                                             # new runs and stored ones, in RESULTS.md
python experiments/tables.py                                                # statistics of the stored runs, in TABLES.md
```

The CEC 2017 functions need a C++ compiler, and the BBOB functions need the package `ioh` (`pip install ioh`). Each worker
is a separate process with one thread. Runs that are already stored are skipped, so an interrupted experiment continues
with the same command.

The compiler is the one in the environment variable `CXX`, or `g++`, or `clang++`. The runs of the paper used `g++` 13.2.0
of MinGW-w64 on Windows, in the 64-bit version with the UCRT runtime. If the link step fails on Windows, the `g++` found
first in the `PATH` is probably incomplete or mixed with another installation. In that case, set `CXX` to the full path of
the `g++` of a complete MinGW-w64 installation and run `python experiments/cec2017.py`. This command builds the code and
checks the value of every function at its optimum.

## The example runs

The example runs in `results/` cover a part of each experiment. The table has the options used and the time on a notebook
with six cores and 7 or 8 workers:

| Experiment | Options | Runs | Time |
|---|---|---:|---:|
| `cec2017` | `--dims 10 --runs 0-4` | 1,160 | 17 min |
| `cuckoo` | `--dims 10 --runs 0-4` | 435 | 6 min |
| `descents` | `--dims 10 --runs 0-4` | 290 | 3 min |
| `restarts` | `--dims 10 --runs 0-4` | 725 | 25 min |
| `exact-gradient` | `--runs 0-4` | 30 | 3 min |
| `sensitivity` | `--dims 10 --runs 1` | 1,776 | 30 min |
| `sensitivity` | `--suite cec2017 --functions 5 21 --dims 10 --runs 0,1` | 132 | 4 min |
| `real-world` | `--runs 0-4` | 275 | 19 min |

The time grows with the number of variables. A run of EGRO-CMA on a CEC 2017 function takes about 10 s with 10 variables,
48 s with 30, and 95 s with 50.

The runs of the paper come from another computer, with the same versions of the packages. The example runs repeat them
exactly, except for the single descents of L-BFGS-B. For these descents, the files of the paper have the value that SciPy
returns, except in 341 runs with 10 variables, which have a lower value recorded at a checkpoint of the protocol. The
library gives the error of the best point evaluated, which can be a point of the finite differences. In the example runs,
the two errors differ by less than 1e-4, and the error of the paper is never the lower one. The paper reports no number of
the single descents.

## What to expect from a new run

The runs of the paper used Python 3.13.2, NumPy 2.4.4, SciPy 1.17.1, and `cma` 4.4.4, on Windows. With the same versions
and a similar processor, the library repeats them exactly.

In other conditions, a run with the same seed can follow another path, because two operations amplify differences in the
last digit of a number. The finite differences divide the difference between two close values by a step near 1e-8. CMA-ES
uses eigenvectors, whose signs depend on the linear algebra library. The new run is then one more sample of the same
distribution. It is expected to fall inside the range of the runs of the paper, and not to repeat one of them.
