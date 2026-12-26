"""Run the experiments of the paper and store one line per run.

Examples (from the root of the repository)::

    python experiments/run.py cec2017 --functions 5 21 --dims 10 --runs 0-4 --workers 5     # a few minutes
    python experiments/run.py cec2017 --algorithms EGRO-CMA L-SHADE --dims 30
    python experiments/run.py cec2017 --workers 24                                          # the main comparison
    python experiments/run.py cuckoo
    python experiments/run.py exact-gradient
    python experiments/run.py descents
    python experiments/run.py restarts
    python experiments/run.py real-world --problems FM truss
    python experiments/run.py sensitivity --suite bbob --algorithms EGRO-CMA --dims 10

Without options, an experiment has the functions, dimensions, and number of runs of the paper. The lines go
to ``experiments/results/runs/<experiment>.jsonl``. Runs that are already in the file are skipped, so an
interrupted experiment continues with the same command. Afterwards, ``python experiments/summarize.py`` compares
the new runs with those of the paper.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")                         # one thread per run; the runs are parallel
import argparse
import json
import multiprocessing
import platform
import sys
import time
import warnings

import cma
import numpy
import scipy

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs")
for _path in (HERE, os.path.dirname(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import experiments                                            # noqa: E402  (after the environment variables)

SOFTWARE = f"Python {platform.python_version()}, " + ", ".join(
    f"{name} {module.__version__}" for name, module in (("NumPy", numpy), ("SciPy", scipy), ("cma", cma))) + f", {platform.system()}"
EXPERIMENTS = ("cec2017", "cuckoo", "exact-gradient", "descents", "restarts", "sensitivity", "real-world")


def parse_runs(text):
    """Convert "0-4,7" into [0, 1, 2, 3, 4, 7]."""
    numbers = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        numbers += range(int(first), int(last or first) + 1)
    return numbers


def build_jobs(args):
    """List of jobs. Each job is a dictionary that also identifies the run in the file of results."""
    name = args.experiment
    if name == "real-world":
        algorithms = args.algorithms or experiments.MAIN + experiments.REAL_RESTARTS
        runs = args.runs or range(30)
        return [dict(experiment=name, algorithm=a, problem=p, run=r)
                for p in args.problems or experiments.PROBLEMS for r in runs for a in algorithms]
    if name == "sensitivity":
        jobs = []
        for a in args.algorithms or (experiments.EGRO if args.suite == "bbob" else ("EGRO-CMA",)):
            for dim in args.dims or (10, 30):
                runs = args.runs or (range(1, 16) if args.suite == "bbob" else range(30 if dim == 10 else 10))
                functions = args.functions or (range(1, 25) if args.suite == "bbob" else experiments.FUNCTIONS)
                jobs += [dict(experiment=name, suite=args.suite, algorithm=a, parameters=p, function=f, dim=dim, run=r)
                         for r in runs for p in [{}] + experiments.neighbors(a) for f in functions]
        return jobs
    algorithms = args.algorithms or {"cec2017": experiments.MAIN, "cuckoo": experiments.CUCKOO,
                                     "exact-gradient": ("EGRO-CMA",), "descents": experiments.LOCAL,
                                     "restarts": experiments.RESTARTS}[name]
    functions = args.functions or ((1, 3) if name == "exact-gradient" else experiments.FUNCTIONS)
    return [dict(experiment=name, algorithm=a, function=f, dim=dim, run=r)
            for dim in args.dims or experiments.DIMS for r in args.runs or range(51) for f in functions for a in algorithms]


def run_job(job):
    """Execute one job and return it with the numbers of the run."""
    warnings.filterwarnings("ignore")
    start = time.time()
    name = job["experiment"]
    if name == "real-world":
        numbers = experiments.real_world(job["algorithm"], job["problem"], job["run"])
    elif name == "sensitivity":
        run = experiments.bbob if job["suite"] == "bbob" else experiments.cec2017
        parameters = experiments.to_library(job["parameters"])
        numbers = run(job["algorithm"], job["function"], job["dim"], job["run"], **parameters)
    else:
        run = {"exact-gradient": experiments.exact_gradient, "descents": experiments.descents}.get(name, experiments.cec2017)
        numbers = run(job["algorithm"], job["function"], job["dim"], job["run"])
    return dict(job, **numbers, time_s=round(time.time() - start, 2), software=SOFTWARE)


def key(job):
    return json.dumps({k: job.get(k) for k in ("suite", "algorithm", "parameters", "problem", "function", "dim", "run")},
                      sort_keys=True)


def read(path):
    """Runs stored in a file. A line cut by an interruption is ignored."""
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--algorithms", nargs="+", help="names of the algorithms (default: those of the experiment)")
    parser.add_argument("--functions", nargs="+", type=int, help="numbers of the functions")
    parser.add_argument("--dims", nargs="+", type=int, help="numbers of variables")
    parser.add_argument("--problems", nargs="+", choices=list(experiments.PROBLEMS), help="problems of real-world")
    parser.add_argument("--runs", type=parse_runs, help='numbers of the runs, for example "0-4" or "0,3,7"')
    parser.add_argument("--suite", choices=("bbob", "cec2017"), default="bbob", help="functions of sensitivity")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="parallel processes")
    args = parser.parse_args()

    if args.experiment != "real-world" and not (args.experiment == "sensitivity" and args.suite == "bbob"):
        import cec2017
        cec2017.build()                                       # before the parallel processes start
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, args.experiment + ".jsonl")
    done = {key(row) for row in read(path)}
    jobs = build_jobs(args)
    pending = [job for job in jobs if key(job) not in done]
    print(f"{len(jobs)} runs, {len(jobs) - len(pending)} already stored in {path}")
    start = last = time.time()
    with multiprocessing.Pool(min(args.workers, len(pending) or 1), maxtasksperchild=200) as pool, \
            open(path, "a", encoding="utf-8") as handle:
        for n, row in enumerate(pool.imap_unordered(run_job, pending), 1):
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if time.time() - last > 10 or n == len(pending):
                last = time.time()
                left = (last - start) / n * (len(pending) - n)
                print(f"{n} of {len(pending)} runs, about {left / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
