"""Gather the runs made with ``experiments/run.py`` and compare them with the runs of the paper.

    python experiments/summarize.py

Reads ``experiments/results/runs/*.jsonl`` and writes one file of runs per experiment in ``experiments/results/``. Then it
compares these runs with those of the paper (``experiments/reference/*.csv``) and writes ``experiments/RESULTS.md``.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (HERE, os.path.dirname(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import experiments                                            # noqa: E402
import run                                                    # noqa: E402
import tables                                                 # noqa: E402

RESULTS = os.path.join(HERE, "results")
ERRORS = (["algorithm", "function", "dim"], "error")
SUITES = {"bbob": "BBOB", "cec2017": "CEC 2017"}
# Title, file of runs, columns that identify a set of runs, and column of the result
EXPERIMENTS = {
    "cec2017": ("CEC 2017 functions", "cec2017_runs.csv", *ERRORS),
    "real-world": ("Real-world problems", "real_world_runs.csv", ["problem", "algorithm"], "value"),
    "cuckoo": ("Cuckoo-search variants", "cuckoo_runs.csv", *ERRORS),
    "exact-gradient": ("Exact gradient", "exact_gradient_runs.csv", *ERRORS),
    "descents": ("L-BFGS-B alone", "descents_runs.csv", *ERRORS),
    "restarts": ("Population searches with restarts", "restarts_runs.csv", *ERRORS),
    "sensitivity": ("Parameter sensitivity", "sensitivity_runs.csv",
                    ["suite", "algorithm", "parameter", "value", "function", "dim"], "error"),
}

INTRODUCTION = (
    "This file is written by `experiments/summarize.py`. It compares the runs made with this library (`experiments/run.py`, stored in "
    "`experiments/results/`) with the runs of the paper (`experiments/reference/`). Errors below 1e-8 count as zero.\n\n"
    "A run is equal to that of the paper when it has the same number and the same result to six digits. This is expected "
    "only with the same software and processor, as explained in [README.md](README.md). In the other cases, the new run is "
    "one more sample of the same distribution. About 96% of independent samples fall inside the range of 51 runs, and 94% "
    "inside the range of 30 runs.")


# ------------------------------------------------------------------------------------------------ runs --
def read(path):
    """File of runs. The values of the parameters in the sensitivity analysis are kept as text."""
    text = {"value": str} if "sensitivity" in os.path.basename(path) else None
    return pd.read_csv(path, dtype=text, keep_default_na=False, float_precision="round_trip")      # a rewritten file keeps every digit


def changed_parameter(row):
    """Name and value of the parameter that a run of the sensitivity analysis changes."""
    selected = experiments.configuration(row["algorithm"], "selected")
    changed = [(name, value) for name, value in row["parameters"].items() if value != selected[name]]
    return changed[0] if changed else ("default", "")


def library_runs(name):
    """Runs of one experiment made with the library, or None when there are none.

    Starts from the runs stored in ``results/`` and adds or replaces those found in the output of ``run.py``.
    """
    _, file, groups, result = EXPERIMENTS[name]
    path, keys = os.path.join(RESULTS, file), groups + ["run"]
    frames = [read(path)] if os.path.exists(path) else []
    rows = run.read(os.path.join(run.RUNS, name + ".jsonl"))
    if name == "sensitivity":
        rows = [dict(row, **dict(zip(("parameter", "value"), changed_parameter(row)))) for row in rows]
    if rows:
        frames.append(pd.DataFrame(rows)[keys + [result, "evals", "time_s", "software"]])
    if not frames:
        return None
    runs = pd.concat(frames, ignore_index=True).drop_duplicates(subset=keys, keep="last").sort_values(keys)
    if rows:
        runs.to_csv(path, index=False, lineterminator="\n")
    return runs


def paper_runs(name):
    """Runs of the paper in the same format. The result of the truss is the weight after 10,000 evaluations."""
    runs = read(os.path.join(tables.REFERENCE, EXPERIMENTS[name][1]))
    if name == "real-world":
        truss = read(os.path.join(tables.REFERENCE, "truss_runs.csv")).rename(columns={"weight_10000": "value"})
        runs = pd.concat([runs, truss.assign(problem="truss")[["problem", "algorithm", "run", "value"]]], ignore_index=True)
    if name == "sensitivity":                                 # in CEC 2017, the default values are in the main comparison
        default = paper_runs("cec2017").query("algorithm == 'EGRO-CMA' and dim < 50")
        runs = pd.concat([runs, default.assign(suite="cec2017", parameter="default", value="")[runs.columns]], ignore_index=True)
    return runs


def compare(new, paper, groups, result):
    """Add to each new run the range of the paper, and whether the run is equal to that of the paper or inside the range."""
    def clean(frame):
        return frame.assign(result=np.where(frame[result].abs() < tables.ZERO, 0.0, frame[result]))

    new, paper = clean(new), clean(paper)
    limits = paper.groupby(groups, as_index=False).result.agg(["min", "max"])
    same = paper[groups + ["run", "result"]].rename(columns={"result": "paper"})
    runs = new.merge(limits, on=groups).merge(same, on=groups + ["run"], how="left")
    runs["equal"] = np.isclose(runs.result, runs.paper, rtol=1e-6, atol=0.0)
    runs["inside"] = runs.equal | runs.result.between(runs["min"], runs["max"])
    return runs, paper


# ---------------------------------------------------------------------------------------------- tables --
def spread(values, digits=2):
    """Mean ± standard deviation and range of the runs of the paper."""
    values = np.asarray(values, float)
    return (f"{values.mean():.{digits}e} ± {values.std():.1e} ({values.min():.{digits}e} to {values.max():.{digits}e})"
            if values.any() else "0")


def overview(runs, columns):
    """Number of runs that are equal to those of the paper and inside their range, and the time of a run."""
    rows = []
    for key, group in runs.groupby(columns, sort=False):
        rows.append([SUITES.get(k, str(k)) for k in key] + [str(len(group)), str(int(group.equal.sum())), str(int(group.inside.sum())),
                     f"{group.time_s.mean():.0f}"])
    return rows


def per_function(runs, paper, dim):
    """Error of the two instantiations on each function: runs of the paper next to those of the library."""
    header, columns = ["Function"], []
    for algorithm in experiments.EGRO:
        new = runs[(runs.dim == dim) & (runs.algorithm == algorithm)].groupby("function").result
        if len(new) == 0:
            continue
        old = paper[(paper.dim == dim) & (paper.algorithm == algorithm)].groupby("function").result
        header += [f"{algorithm}, paper", f"{algorithm}, library"]
        columns += [old.apply(spread), new.apply(lambda v: tables.number(v.mean()))]
    if not columns:
        return None
    both = pd.concat(columns, axis=1).dropna(how="any")
    return header, [[f"F{function}", *row] for function, row in zip(both.index, both.to_numpy())]


def per_problem(runs, paper):
    """Final value of each algorithm in the real-world problems."""
    labels, rows = dict(tables.PROBLEM_NAMES, truss="Ten-bar truss (lb)"), []
    for problem, label in labels.items():
        for algorithm in experiments.MAIN + experiments.REAL_RESTARTS:
            new = runs[(runs.problem == problem) & (runs.algorithm == algorithm)]
            old = paper[(paper.problem == problem) & (paper.algorithm == algorithm)].result
            if len(new):
                rows.append([label, algorithm, f"{old.mean():.4g} ± {old.std(ddof=0):.2g} ({old.min():.4g} to {old.max():.4g})",
                             f"{new.result.mean():.4g}", str(len(new)), str(int(new.equal.sum())), str(int(new.inside.sum()))])
    return ["Problem", "Algorithm", "Paper", "Library", "Runs", "Equal to the paper", "Inside the range"], rows


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def section(name):
    """Text of one experiment, or None when it has no runs."""
    title, _, groups, result = EXPERIMENTS[name]
    new = library_runs(name)
    if new is None:
        return None
    runs, paper = compare(new, paper_runs(name), groups, result)
    versions = "; ".join(sorted(set(runs.software)))
    count = f"{len(runs):,} runs with {versions}." if len(runs) > 1 else f"One run with {versions}."
    if len(new) > len(runs):
        count += f" Another {len(new) - len(runs):,} runs have settings that are not in the paper and are left out."
    text = [f"## {title}", count]
    if name == "real-world":
        text += ["The columns of the paper and of the library give the mean of the final value. The first one also has the "
                 "standard deviation and the range of its 30 runs.", table(*per_problem(runs, paper))]
        return "\n\n".join(text)
    columns = ["suite", "algorithm", "dim"] if name == "sensitivity" else ["algorithm", "dim"]
    names = {"suite": "Functions", "algorithm": "Algorithm", "dim": "Dimension"}
    text.append(table([*(names[c] for c in columns), "Runs", "Equal to the paper", "Inside the range", "Mean time (s)"],
                      overview(runs.sort_values(columns, key=_order), columns)))
    if name == "cec2017":
        for dim in sorted(runs.dim.unique()):
            part = per_function(runs, paper, dim)
            if part:
                text += [f"### Error of EGRO on each function, d = {dim}",
                         "The columns of the paper give the mean ± standard deviation of its 51 runs, with the range in "
                         "parentheses. The columns of the library give the mean of the new runs.", table(*part)]
    return "\n\n".join(text)


def _order(column):
    """Algorithms in the order of the paper; the other columns in ascending order."""
    if column.name != "algorithm":
        return column
    names = list(dict.fromkeys(experiments.MAIN + experiments.CUCKOO + experiments.LOCAL + experiments.RESTARTS))
    return column.map(names.index)


def main():
    sections = [text for text in map(section, EXPERIMENTS) if text]
    if not sections:
        sys.exit("No runs found. Use experiments/run.py first.")
    text = "\n\n".join(["# Runs of the library next to the paper", INTRODUCTION, *sections]) + "\n"
    with open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
