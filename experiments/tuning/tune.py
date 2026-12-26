"""Selection of the default parameters of EGRO with irace, on the BBOB functions.

None of these functions is in the comparison with other algorithms. The procedure has three steps, and
the decision rule was written before the results (see the README of this folder):

1. Races: two independent races of irace for each instantiation, from the starting values.
2. Selection: the elites of the races and the starting values run on instances that were not used before.
3. Confirmation: the chosen configuration and the starting values run on another set of instances.

    python experiments/tuning/tune.py --check                    # recompute the decision from the stored runs
    python experiments/tuning/tune.py --workers 24 --folder out  # repeat everything: about 30,000 runs

The second command needs R with the packages ``irace`` and ``jsonlite``, and the Python package ``ioh``.
It continues from the runs stored in the folder when it is repeated.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
import argparse
import csv
import json
import multiprocessing
import random
import subprocess
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import experiments                                         # noqa: E402  (after the environment variables)

GROUPS = [range(1, 6), range(6, 10), range(10, 15), range(15, 20), range(20, 25)]        # groups of the BBOB suite
BLOCKS = 60                                                # blocks of five training instances per race
#         instantiation, seed of irace, number of the first instance
RACES = {"cma1": ("EGRO-CMA", 20261, 101), "cma2": ("EGRO-CMA", 20262, 201),
         "pso1": ("EGRO-PSO", 20263, 301), "pso2": ("EGRO-PSO", 20264, 401)}
RUNS_PER_RACE = 5000
SELECTION = {"dims": (10, 30), "instances": range(501, 511)}
CONFIRMATION = {"dims": (10, 30, 50), "instances": range(601, 616)}
ELITES = 3
FLOOR = 1e-8                                               # smallest error, as in the CEC 2017 protocol


# ------------------------------------------------------------------------------------------------- the runs --
def training_instances(seed, first):
    """Instances of one race, in blocks with one function of each group.

    In each group the functions come in random order, and each of them appears in the two dimensions
    before the next draw.
    """
    rng, columns = random.Random(seed), []
    for group in GROUPS:
        column = []
        while len(column) < BLOCKS:
            functions, start = list(group), rng.randrange(2)
            rng.shuffle(functions)
            for turn in (0, 1):
                column += [(f, (10, 30)[(k + start + turn) % 2]) for k, f in enumerate(functions)]
        columns.append(column)
    return [label(columns[g][b][0], columns[g][b][1], first + b) for b in range(BLOCKS) for g in range(len(GROUPS))]


def label(function, dim, instance):
    return f"f{function}_d{dim}_i{instance}"


def execute(job):
    """One run of EGRO on one instance. The number of the instance is also the seed."""
    method, configuration, name, scale = job
    function, dim, instance = (int(part[1:]) for part in name.split("_"))
    experiments.EVALS_PER_DIM = int(round(10_000 * scale))
    numbers = experiments.bbob(method, function, dim, instance, **experiments.to_library(configuration))
    return dict(method=method, configuration=configuration, instance=name, error=numbers["error"], evals=numbers["evals"])


class Runs:
    """Executes the runs in parallel and stores them, so that none is repeated."""

    def __init__(self, workers, folder, scale=1.0):
        self.path, self.scale, self.cost = os.path.join(folder, "runs.jsonl"), scale, {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as handle:
                for line in handle:
                    if line.endswith("\n"):
                        self._store(json.loads(line))
        print(len(self.cost), "runs read from", self.path, flush=True)
        self.handle, self.failure = open(self.path, "a", encoding="utf-8"), None
        self.pool = multiprocessing.Pool(workers, maxtasksperchild=300)

    @staticmethod
    def _key(method, configuration, instance):
        return method, json.dumps(configuration, sort_keys=True), instance

    def _store(self, run):
        self.cost[self._key(run["method"], run["configuration"], run["instance"])] = max(abs(run["error"]), FLOOR)

    def _receive(self, run):
        self.handle.write(json.dumps(run) + "\n")
        self.handle.flush()
        self._store(run)

    def _fail(self, error):
        self.failure = error

    def request(self, method, configuration, instance):
        key = self._key(method, configuration, instance)
        if key not in self.cost:
            self.cost[key] = None
            self.pool.apply_async(execute, ((method, configuration, instance, self.scale),),
                                  callback=self._receive, error_callback=self._fail)
        return key

    def ready(self, keys):
        if self.failure is not None:
            raise self.failure
        return all(self.cost[key] is not None for key in keys)


# ------------------------------------------------------------------------------------------------ the races --
def race(runs, folder, rscript, names, budget):
    """Run the races in parallel. Each request of irace is a file, which this function answers with the costs."""
    processes, instances = {}, {}
    for file in os.listdir(folder):
        if file.startswith(("request_", "answer_", "writing_")):
            os.remove(os.path.join(folder, file))
    for name in names:
        method, seed, first = RACES[name]
        instances[name] = training_instances(seed, first)
        with open(os.path.join(folder, f"instances_{name}.txt"), "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(instances[name]) + "\n")
        if not os.path.exists(os.path.join(folder, f"elites_{name}.json")):
            kind = method[-3:].lower()
            with open(os.path.join(folder, f"irace_{name}.log"), "w", encoding="utf-8") as log:
                processes[name] = subprocess.Popen(
                    [rscript, os.path.join(HERE, "race.R"), name, os.path.join(HERE, f"parameters_{kind}.txt"),
                     os.path.join(HERE, f"start_{kind}.txt"), str(seed), str(budget), folder.replace("\\", "/")],
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    open_requests, last = {}, time.time()
    while open_requests or any(process.poll() is None for process in processes.values()):
        for file in sorted(f for f in os.listdir(folder) if f.startswith("request_")):
            with open(os.path.join(folder, file), encoding="utf-8") as handle:
                content = json.load(handle)
            os.remove(os.path.join(folder, file))
            tag = file[len("request_"):-len(".json")]
            name = tag.split("_")[0]
            open_requests[tag] = [runs.request(RACES[name][0], e["configuration"], e["instance"]) for e in content]
            for e in content:                              # irace discards configurations only after complete blocks
                block = instances[name].index(e["instance"]) // 5
                for instance in instances[name][5 * block:5 * block + 5]:
                    runs.request(RACES[name][0], e["configuration"], instance)
        for tag in [t for t, keys in open_requests.items() if runs.ready(keys)]:
            temporary = os.path.join(folder, f"writing_answer_{tag}.json")
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump([runs.cost[key] for key in open_requests.pop(tag)], handle)
            os.replace(temporary, os.path.join(folder, f"answer_{tag}.json"))
        if time.time() - last > 60:
            last = time.time()
            print(f"races: {sum(cost is not None for cost in runs.cost.values())} runs", flush=True)
        time.sleep(0.1)
    for name, process in processes.items():
        if process.returncode:
            raise RuntimeError(f"race {name} failed; see irace_{name}.log")


def test(runs, method, configurations, design, step):
    """Run every configuration on every function, dimension, and instance of ``design``."""
    keys = {(name, f, d, i): runs.request(method, values, label(f, d, i)) for d in design["dims"] for f in range(1, 25)
            for name, values in configurations.items() for i in design["instances"]}
    while not runs.ready(keys.values()):
        time.sleep(0.5)
    return [dict(method=method, step=step, configuration=name, function=f, dim=d, instance=i, error=runs.cost[key])
            for (name, f, d, i), key in keys.items()]


# --------------------------------------------------------------------------------------------- the decision --
def scores(rows):
    """Mean of log10(error) over the instances: one row per function and dimension, one column per configuration."""
    names = list(dict.fromkeys(row["configuration"] for row in rows))
    pairs = sorted({(int(row["dim"]), int(row["function"])) for row in rows})
    values = {}
    for row in rows:
        values.setdefault((int(row["dim"]), int(row["function"]), row["configuration"]), []).append(float(row["error"]))
    return names, pairs, np.array([[np.mean(np.log10(values[(*pair, name)])) for name in names] for pair in pairs])


def mean_ranks(rows):
    names, _, table = scores(rows)
    return dict(zip(names, stats.rankdata(np.round(table, 12), axis=1).mean(axis=0)))


def compare(rows, selected, start="start"):
    """Paired Wilcoxon tests between two configurations, over all pairs and in each dimension."""
    names, pairs, table = scores(rows)
    difference = np.round(table[:, names.index(selected)] - table[:, names.index(start)], 12)
    dims, tests = np.array([dim for dim, _ in pairs]), {}
    for scope in ["all", *sorted(set(dims.tolist()))]:
        d = difference if scope == "all" else difference[dims == scope]
        z = d[d != 0]
        better = float(np.sum(np.sign(z) * stats.rankdata(np.abs(z)))) < 0
        tests[scope] = dict(p=float(stats.wilcoxon(z).pvalue) if len(z) else 1.0, better=better, lower=int((d < 0).sum()),
                            equal=int((d == 0).sum()), higher=int((d > 0).sum()), mean=float(d.mean()))
    return tests


def decide(tests):
    """True when the score is significantly lower over all the pairs, and in no dimension significantly higher."""
    worse = any(t["p"] < 0.05 and not t["better"] for scope, t in tests.items() if scope != "all")
    return tests["all"]["p"] < 0.05 and tests["all"]["better"] and not worse


def report(method, selection, confirmation):
    """Print the ranks of the selection, the tests of the confirmation, and the decision."""
    ranks = mean_ranks(selection)
    selected = min((name for name in ranks if name != "start"), key=ranks.get)
    print(f"\n{method}: mean ranks in the selection:", ", ".join(f"{n} {r:.2f}" for n, r in sorted(ranks.items(), key=lambda i: i[1])))
    tests = compare(confirmation, selected)
    print(f"confirmation of {selected} against the starting configuration")
    for scope, t in tests.items():
        print(f"  {'all pairs' if scope == 'all' else f'd = {scope}':<10} lower {t['lower']:>2}, equal {t['equal']:>2}, higher {t['higher']:>2}, "
              f"mean difference of log10 {t['mean']:+.3f}, p = {t['p']:.2g}")
    print("decision:", selected if decide(tests) else "keep the starting configuration")
    return selected, decide(tests)


def check():
    """Recompute the decision from ``results/``."""
    with open(os.path.join(HERE, "results", "tests.csv"), encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for method in experiments.EGRO:
        report(method, *([r for r in rows if r["method"] == method and r["step"] == step] for step in ("selection", "confirmation")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="recompute the decision from the stored runs")
    parser.add_argument("--folder", help="folder for the runs and the files of irace")
    parser.add_argument("--rscript", default="Rscript", help="path of Rscript")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--short", action="store_true", help="very small budgets, only to test the installation")
    args = parser.parse_args()
    if args.check or not args.folder:
        return check()
    folder = os.path.abspath(args.folder)
    os.makedirs(folder, exist_ok=True)
    budget, selection, confirmation, elites = RUNS_PER_RACE, SELECTION, CONFIRMATION, ELITES
    if args.short:
        budget, elites = 1900, 1
        selection, confirmation = {"dims": (10,), "instances": range(501, 503)}, {"dims": (10, 30), "instances": range(601, 603)}
    runs, rows = Runs(args.workers, folder, 0.002 if args.short else 1.0), []
    race(runs, folder, args.rscript, list(RACES), budget)
    for method in experiments.EGRO:
        configurations = {"start": experiments.configuration(method, "start")}
        for name in (n for n in RACES if RACES[n][0] == method):
            with open(os.path.join(folder, f"elites_{name}.json"), encoding="utf-8") as handle:
                best = json.load(handle)["elites"][:elites]
            for position, values in enumerate(best, 1):
                values = {k: str(v) for k, v in values.items()}
                if values not in configurations.values():
                    configurations[f"{name}-{position}"] = values
        first = test(runs, method, configurations, selection, "selection")
        ranks = mean_ranks(first)
        selected = min((name for name in ranks if name != "start"), key=ranks.get)
        pair = {name: configurations[name] for name in ("start", selected)}
        second = test(runs, method, pair, confirmation, "confirmation")
        report(method, first, second)
        print("values:", configurations[selected])
        rows += first + second
    with open(os.path.join(folder, "tests.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    runs.pool.close()
    runs.pool.join()


if __name__ == "__main__":
    main()
