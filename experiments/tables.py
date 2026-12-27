"""Rebuild the result tables of the paper from the individual runs.

    python experiments/tables.py

Reads the runs of the paper (``experiments/reference/*.csv``) and writes every result table to
``experiments/TABLES.md``. The numbers are the same as in the paper; ``build_tables`` returns them as lists of
rows for programmatic use.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (HERE, os.path.dirname(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import experiments                                            # noqa: E402
from egro.results import STAGES                               # noqa: E402

REFERENCE = os.path.join(HERE, "reference")
FIELD = ("EGRO-CMA", "CMA-ES", "L-SHADE", "DE", "PSO", "GWO", "WOA")            # algorithms ranked in the main comparison
RIVALS = FIELD[1:]
ZERO = 1e-8                                                   # smaller errors count as zero, as in the CEC 2017 protocol
NEMENYI = {7: 2.949, 8: 3.031, 9: 3.102}                      # critical values at 5% for 7, 8, and 9 algorithms (Demsar, 2006)
FAMILIES = {"Unimodal": (1, 3), "Simple multimodal": range(4, 11), "Hybrid": range(11, 21), "Composition": range(21, 31)}
PROBLEM_NAMES = {"FM": "FM parameter estimation", "radar": "Radar polyphase design", "LJ10": "Lennard-Jones, N = 10",
                 "LJ15": "Lennard-Jones, N = 15"}
ORIGIN_COLUMNS = ("initial", "case2", "refill")               # origin of the seed of a cycle, as in experiments.ORIGINS
STAGE_COLUMNS = ("initial_descent", "case2_descent", "refill_descent", "echo_sample", "exploration", "exploitation", "refinement")


def read(name, folder=None):
    """One file of ``reference/``, or None when it does not exist."""
    path = os.path.join(folder or REFERENCE, name)
    return pd.read_csv(path) if os.path.exists(path) else None


# ------------------------------------------------------------------------------------------------ statistics --
def values(frame):
    """Errors of a set of runs in the order of the runs, with the CEC convention for zero."""
    errors = frame.sort_values("run").error.to_numpy()
    return np.where(np.abs(errors) < ZERO, 0.0, errors)


def mean_errors(frame, algorithms):
    """Mean error: one row per function and one column per algorithm."""
    groups = {key: float(np.mean(values(group))) for key, group in frame.groupby(["function", "algorithm"])}
    functions = sorted({function for function, _ in groups})
    return pd.DataFrame([[groups[f, a] for a in algorithms] for f in functions], index=functions, columns=list(algorithms))


def mean_ranks(errors):
    """Mean rank of each algorithm over the functions. Ties receive the average rank."""
    return pd.Series(stats.rankdata(errors.to_numpy(), axis=1).mean(axis=0), index=errors.columns)


def critical_difference(errors):
    k = errors.shape[1]
    return NEMENYI[k] * np.sqrt(k * (k + 1) / (6.0 * len(errors)))


def count(first, second):
    """Number of positions in which the first vector is lower than, equal to, and higher than the second."""
    first, second = np.asarray(first), np.asarray(second)
    return f"{(first < second).sum()}/{(first == second).sum()}/{(first > second).sum()}"


def holm(p):
    """Adjustment of Holm for a list of p-values."""
    p, adjusted, largest = np.asarray(p, float), np.empty(len(p)), 0.0
    for position, index in enumerate(np.argsort(p)):
        largest = max(largest, min(1.0, p[index] * (len(p) - position)))
        adjusted[index] = largest
    return adjusted


def signed_rank(first, second):
    """Paired Wilcoxon test: p-value, and whether the first vector is the lower one."""
    d = np.asarray(first, float) - np.asarray(second, float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0, False
    return float(stats.wilcoxon(d).pvalue), bool(np.sum(np.sign(d) * stats.rankdata(np.abs(d))) < 0)


def rank_sum(first, second):
    """Two-sided rank-sum test between two sets of runs."""
    if np.array_equal(first, second) or len(set(first) | set(second)) == 1:
        return 1.0
    return float(stats.mannwhitneyu(first, second, alternative="two-sided").pvalue)


def direction(first, second):
    """U statistic of the first set of runs minus half of the number of pairs. It is negative when the first set tends to be lower."""
    if np.array_equal(first, second) or len(set(first) | set(second)) == 1:
        return 0.0
    return float(stats.mannwhitneyu(first, second, alternative="two-sided").statistic) - len(first) * len(second) / 2.0


def tests_by_function(frame, first, second):
    """Functions on which the first algorithm is significantly better, not different, and worse (rank-sum test, Holm).

    The rank sums, which are the statistic of the test, tell which algorithm a significant difference favors. The
    medians do not decide it, because they can be equal when the test finds a difference: on F9 with 10 variables,
    EGRO-CMA solves the 51 runs and CMA-ES 29 of them, and both medians are zero."""
    groups = {key: values(group) for key, group in frame[frame.algorithm.isin([first, second])].groupby(["function", "algorithm"])}
    functions = sorted({function for function, _ in groups})
    p = holm([rank_sum(groups[f, first], groups[f, second]) for f in functions])
    difference = np.array([direction(groups[f, first], groups[f, second]) for f in functions])
    better, worse = int(((p < 0.05) & (difference < 0)).sum()), int(((p < 0.05) & (difference > 0)).sum())
    return f"{better}/{len(p) - better - worse}/{worse}"


def number(value):
    return "0" if value == 0 else f"{value:.2e}"


def p_value(p):
    """p-value with two significant digits."""
    if p >= 1e-3:
        return f"{p:#.2g}"
    mantissa, exponent = f"{p:.1e}".split("e")
    return f"{mantissa} x 10^{int(exponent)}"


# ----------------------------------------------------------------------------------------- CEC 2017 functions --
def main_comparison(runs):
    """Errors, ranks, and tests of the seven algorithms at each dimension."""
    tables, ranks, families, single = {}, {}, {}, {}
    dims = sorted(runs.dim.unique())
    for dim in dims:
        frame = runs[runs.dim == dim]
        errors = mean_errors(frame, FIELD)
        best = errors.min(axis=1)
        rows = [[f"F{f}"] + [f"**{number(v)}**" if v == best[f] else number(v) for v in errors.loc[f]] for f in errors.index]
        alone = (errors.eq(best, axis=0).sum(axis=1) == 1)
        rows.append(["Best (sole)"] + [str(int((errors[a].eq(best) & alone).sum())) for a in FIELD])
        n = frame.run.nunique()
        tables[f"Mean error on the CEC 2017 functions, d = {dim} ({n} runs)"] = (["Function", *FIELD], rows)
        ranks[dim] = mean_ranks(errors)
        single[dim] = (errors, frame)
        for name, functions in FAMILIES.items():
            families[name, dim] = mean_ranks(errors.loc[list(functions)])

    header = ["", *(f"d = {dim}" for dim in dims)]
    rows = [[a] + [f"{ranks[dim][a]:.2f}" for dim in dims] for a in FIELD]
    friedman = {dim: stats.friedmanchisquare(*(single[dim][0][a] for a in FIELD)) for dim in dims}
    rows.append(["Critical difference (Nemenyi, 5%)"] + [f"{critical_difference(single[dim][0]):.2f}" for dim in dims])
    rows.append(["Friedman chi-square"] + [f"{friedman[dim].statistic:.1f}" for dim in dims])
    rows.append(["p-value"] + [p_value(friedman[dim].pvalue) for dim in dims])
    tables["Mean Friedman rank over the CEC 2017 functions"] = (header, rows)
    tables["Mean rank by family of functions"] = (
        ["Family", "Dimension", *FIELD],
        [[name, str(dim)] + [f"{families[name, dim][a]:.2f}" for a in FIELD] for name in FAMILIES for dim in dims])

    rows = []
    for rival in RIVALS:
        cells = []
        for dim in dims:
            errors, frame = single[dim]
            cells += [count(errors["EGRO-CMA"], errors[rival]), tests_by_function(frame, "EGRO-CMA", rival)]
        rows.append([rival] + cells)
    tables["EGRO-CMA against each algorithm: functions with lower/equal/higher mean error, and functions on which it is "
           "significantly better/not different/worse"] = (["Algorithm", *(f"d = {dim}, {what}" for dim in dims for what in ("means", "tests"))], rows)
    rows = []
    for dim in dims:
        errors = single[dim][0]
        rows.append([str(dim), count(errors["EGRO-CMA"], errors["CMA-ES"]), p_value(signed_rank(errors["EGRO-CMA"], errors["CMA-ES"])[0]),
                     f"{ranks[dim]['CMA-ES'] - ranks[dim]['EGRO-CMA']:.2f}"])
    tables["EGRO-CMA against CMA-ES, its population search alone"] = (
        ["Dimension", "Functions with lower/equal/higher mean error", "p-value of the signed-rank test", "Difference between the mean ranks"], rows)
    return tables


def instantiations(runs):
    """EGRO-CMA against EGRO-PSO, and EGRO-PSO against the swarm that it uses."""
    rows = []
    for dim in sorted(runs.dim.unique()):
        errors = mean_errors(runs[runs.dim == dim], FIELD + ("EGRO-PSO",))
        ranks = mean_ranks(errors)
        rows.append([str(dim), count(errors["EGRO-CMA"], errors["EGRO-PSO"]),
                     p_value(signed_rank(errors["EGRO-CMA"], errors["EGRO-PSO"])[0]), count(errors["EGRO-PSO"], errors["PSO"]),
                     f"{ranks['EGRO-CMA']:.2f}", f"{ranks['EGRO-PSO']:.2f}", f"{ranks['PSO']:.2f}"])
    return {"The two instantiations (lower/equal/higher mean error, and mean rank among eight algorithms)": (
        ["Dimension", "EGRO-CMA against EGRO-PSO", "p-value", "EGRO-PSO against PSO", "Rank EGRO-CMA", "Rank EGRO-PSO", "Rank PSO"], rows)}


def with_others(runs, others, names, title):
    """Mean ranks when other algorithms enter the comparison."""
    field, dims = FIELD + tuple(names), sorted(set(runs.dim) & set(others.dim))
    both = pd.concat([runs, others], ignore_index=True)
    errors = {dim: mean_errors(both[(both.dim == dim) & both.algorithm.isin(field)], field) for dim in dims}
    ranks = {dim: mean_ranks(errors[dim]) for dim in dims}
    rows = [[a] + [f"{ranks[dim][a]:.2f}" for dim in dims] for a in field]
    for name in names:
        pair = f"EGRO-CMA against {name}: "
        rows.append([pair + "lower/equal/higher mean error"] + [count(errors[dim]["EGRO-CMA"], errors[dim][name]) for dim in dims])
        rows.append([pair + "p-value of the signed-rank test"] + [p_value(signed_rank(errors[dim]["EGRO-CMA"], errors[dim][name])[0]) for dim in dims])
        rows.append([pair + "functions significantly better/not different/worse"]
                    + [tests_by_function(both[both.dim == dim], "EGRO-CMA", name) for dim in dims])
    rows.append(["Critical difference (Nemenyi, 5%)"] + [f"{critical_difference(errors[dim]):.2f}" for dim in dims])
    return {title: (["Algorithm", *(f"d = {dim}" for dim in dims)], rows)}, {dim: ranks[dim] for dim in dims}


def cuckoo(runs, others):
    """The version of ECS with the lower mean rank over the dimensions enters the table of the paper."""
    versions = {}
    for name in ("ECS", "ECS (cited operators)"):
        table, ranks = with_others(runs, others, (name, "iCSPM"), f"Mean rank with {name} and iCSPM")
        versions[name] = (np.mean([r[name] for r in ranks.values()]), table)
    return {title: table for _, tables in sorted(versions.values(), key=lambda v: v[0]) for title, table in tables.items()}


def restarts(runs, others):
    """Each instantiation against its population search, in a single run and with restarts."""
    both, rows = pd.concat([runs, others], ignore_index=True), []
    dims = sorted(set(runs.dim) & set(others.dim))
    for method, search in (("EGRO-CMA", "CMA-ES"), ("EGRO-PSO", "PSO")):
        versions = [name for name in experiments.RESTARTS if experiments.restarts.SINGLE_RUN[name] == search]
        for name in [search] + versions:
            cells = []
            for dim in dims:
                frame = both[(both.dim == dim) & both.algorithm.isin([method, name])]
                errors = mean_errors(frame, (method, name))
                cells += [count(errors[method], errors[name]), p_value(signed_rank(errors[method], errors[name])[0]),
                          tests_by_function(frame, method, name)]
            rows.append([method, name if name != search else f"{name}, single run"] + cells)
    header = ["Method", "Population search alone",
              *(f"d = {dim}, {what}" for dim in dims for what in ("means", "p-value", "tests"))]
    title = ("Each method against its population search alone: functions with lower/equal/higher mean error, p-value of the signed-rank "
             "test, and functions on which the method is significantly better/not different/worse")
    return {title: (header, rows), **with_others(runs, others, ("IPOP-CMA-ES",), "Mean rank with IPOP-CMA-ES")[0]}


def searches(descents, others):
    """The two searches of EGRO-CMA without the method: each one alone, restarted from random points until the budget is spent."""
    if descents is None:
        return {}
    first, second = "CMA-ES multistart", "L-BFGS-B multistart"
    both, rows = pd.concat([descents, others], ignore_index=True), []
    for dim in sorted(set(descents.dim) & set(others.dim)):
        frame = both[(both.dim == dim) & both.algorithm.isin([first, second])]
        errors = mean_errors(frame, (first, second))
        rows.append([str(dim), count(errors[first], errors[second]), p_value(signed_rank(errors[first], errors[second])[0]),
                     tests_by_function(frame, first, second)])
    return {f"{first} against {second}": (["Dimension", "Functions with lower/equal/higher mean error", "p-value of the signed-rank test",
                                           "Functions significantly better/not different/worse"], rows)}


def gradients(runs, exact):
    rows = []
    for function in (1, 3):
        for dim in sorted(exact.dim.unique()):
            sets = [exact[(exact.function == function) & (exact.dim == dim)]]
            sets += [runs[(runs.function == function) & (runs.dim == dim) & (runs.algorithm == a)] for a in ("EGRO-CMA", "CMA-ES")]
            means = [float(np.mean(values(s))) for s in sets]
            solved = [int((values(s) == 0).sum()) for s in sets[:2]]
            budget = ["-" if s.solved_at.isna().any() else f"{100 * s.solved_at.max():.0f}%" for s in sets[:2]]
            rows.append([f"F{function}", str(dim), number(means[0]), str(solved[0]), budget[0], number(means[1]), str(solved[1]), budget[1],
                         number(means[2])])
    return {"EGRO-CMA with the exact gradient and with finite differences": (
        ["Function", "Dimension", "Exact gradient, mean error", "Runs below 1e-8", "Part of the budget", "Finite differences, mean error",
         "Runs below 1e-8", "Part of the budget", "CMA-ES, mean error"], rows)}


def published(runs, errors):
    """Counts against the mean errors printed in the articles of the two closest hybrids."""
    rows = []
    for (algorithm, source), group in errors.groupby(["algorithm", "source"], sort=False):
        for dim in sorted(group.dim.unique()):
            if dim not in set(runs.dim):
                continue
            theirs = group[group.dim == dim].set_index("function")
            ours = mean_errors(runs[(runs.dim == dim) & runs.algorithm.isin(["EGRO-CMA", "EGRO-PSO", "L-SHADE", "CMA-ES"])],
                               ("EGRO-CMA", "EGRO-PSO", "L-SHADE", "CMA-ES"))
            cells = []
            for name in ours:
                sign = []
                for f in ours.index:
                    a, b = ours.loc[f, name], theirs.mean_error[f]
                    b = 0.0 if abs(b) < ZERO else b
                    # equal: closer than half a unit of the last printed digit
                    half = 0.5 * 10.0 ** (np.floor(np.log10(b)) - (theirs.digits[f] - 1)) if b > 0 else 0.0
                    sign.append(0 if a == b or abs(a - b) <= half else np.sign(a - b))
                cells.append(f"{sign.count(-1)}/{sign.count(0)}/{sign.count(1)}")
            rows.append([f"{algorithm}, {source}", str(dim)] + cells)
    return {"Published errors of two hybrids: functions on which our mean error is lower/equal/higher": (
        ["Published algorithm", "Dimension", "EGRO-CMA", "EGRO-PSO", "L-SHADE", "CMA-ES"], rows)}


# ------------------------------------------------------------------------------- parameters and attribution --
def _level(frame):
    """Mean of log10(error) over the instances, one value per function."""
    return np.log10(frame.error.abs().clip(lower=ZERO)).groupby(frame.function).mean()


def _compare(first, second):
    d = np.round(first.to_numpy() - second.loc[first.index].to_numpy(), 12)
    p, better = signed_rank(d, np.zeros(len(d)))
    return count(d, np.zeros(len(d))), p, better


def sensitivity(runs, frame):
    """One row per value of a parameter; the others keep the default."""
    columns = {}
    for suite, method, dim in [("bbob", "EGRO-CMA", 10), ("bbob", "EGRO-CMA", 30), ("cec2017", "EGRO-CMA", 10),
                               ("cec2017", "EGRO-CMA", 30), ("bbob", "EGRO-PSO", 10), ("bbob", "EGRO-PSO", 30)]:
        part = frame[(frame.suite == suite) & (frame.algorithm == method) & (frame.dim == dim)]
        cells, tests = {}, []
        if suite == "bbob":
            base = _level(part[part.parameter == "default"])
        else:
            n = part.run.nunique()
            rivals = runs[(runs.dim == dim) & (runs.run < n) & (runs.algorithm != "EGRO-PSO")]
            errors = mean_errors(rivals, FIELD)
            base = errors["EGRO-CMA"]
            columns["default", suite, method, dim] = f"{mean_ranks(errors)['EGRO-CMA']:.2f}"
        for (name, value), group in part[part.parameter != "default"].groupby(["parameter", "value"], sort=False):
            if suite == "bbob":
                text, p, better = _compare(_level(group), base)
            else:
                own = pd.Series({f: float(np.mean(values(g))) for f, g in group.groupby("function")})
                _, p, better = _compare(own, base)
                text = f"{mean_ranks(errors.assign(**{'EGRO-CMA': own}))['EGRO-CMA']:.2f}"
            cells[name, value] = text
            tests.append((name, value, p, better))
        for (name, value, _, better), p in zip(tests, holm([t[2] for t in tests])):
            columns[name, value, suite, method, dim] = cells[name, value] + ("" if p >= 0.05 else " (+)" if better else " (-)")
    order = [("bbob", "EGRO-CMA", 10), ("bbob", "EGRO-CMA", 30), ("cec2017", "EGRO-CMA", 10), ("cec2017", "EGRO-CMA", 30),
             ("bbob", "EGRO-PSO", 10), ("bbob", "EGRO-PSO", 30)]
    selected = {method: experiments.configuration(method, "selected") for method in experiments.EGRO}
    rows = []
    for name, grid in experiments.search_space("EGRO-PSO").items():
        for value in grid:
            cells = []
            for suite, method, dim in order:
                if _same(value, selected[method].get(name)):
                    cells.append(columns["default", suite, method, dim] if suite == "cec2017" else "default")
                else:
                    cells.append(columns.get((name, value, suite, method, dim), "-"))
            if any(cell != "-" for cell in cells):
                rows.append([f"`{name}`", value] + cells)
    return {"Sensitivity to one parameter at a time": (
        ["Parameter", "Value", "EGRO-CMA, BBOB, d = 10", "d = 30", "EGRO-CMA, CEC 2017, d = 10", "d = 30", "EGRO-PSO, BBOB, d = 10", "d = 30"], rows)}


def _same(value, other):
    try:
        return float(value) == float(other)
    except (TypeError, ValueError):
        return value == other


def attribution(frame):
    """Shares of the stages, and the cycles by the origin of their seed.

    The means are taken over the runs of each function and dimension, and then over these pairs.
    """
    def mean(columns):
        pairs = columns.groupby([frame.algorithm, frame.function, frame.dim]).mean()
        return pairs.groupby("algorithm").mean()

    measures = ("evals", "gain", "score")
    means = mean(frame[[f"{m}_{column}" for m in measures for column in STAGE_COLUMNS]])
    rows = [[stage] + [f"{100 * means.loc[a, f'{m}_{column}']:.1f}" for a in experiments.EGRO for m in measures]
            for stage, column in zip(STAGES, STAGE_COLUMNS)]
    tables = {"Attribution of the evaluations and of the improvement to the stages of EGRO": (
        ["Stage", *(f"{a}, {m} (%)" for a in experiments.EGRO for m in ("evaluations", "gain", "CDS"))], rows)}

    cycles = frame[[f"cycles_{column}" for column in ORIGIN_COLUMNS]]
    improving = mean(frame[[f"improving_{column}" for column in ORIGIN_COLUMNS]])
    number_of_cycles, shares = mean(cycles), mean(cycles.div(cycles.sum(axis=1), axis=0))
    best = mean(pd.DataFrame({column: frame.best_cycle == origin for origin, column in zip(experiments.ORIGINS, ORIGIN_COLUMNS)}))
    rows = []
    for origin, column in zip(experiments.ORIGINS, ORIGIN_COLUMNS):
        row = [origin.capitalize()]
        for a in experiments.EGRO:
            total = number_of_cycles.loc[a, f"cycles_{column}"]
            row += [f"{total:.1f}", f"{100 * shares.loc[a, f'cycles_{column}']:.1f}",
                    f"{100 * improving.loc[a, f'improving_{column}'] / total:.1f}", f"{100 * best.loc[a, column]:.1f}"]
        rows.append(row)
    tables["Cycles of EGRO by the origin of their seed"] = (
        ["Seed", *(f"{a}, {m}" for a in experiments.EGRO for m in (
            "cycles per run", "share of the cycles (%)", "descents that improve the best value (%)", "runs with the best point (%)"))], rows)
    return tables


# ----------------------------------------------------------------------------------------- real-world problems --
def real_world(frame, truss):
    names, rows, tests, swarms = experiments.MAIN, [], [], []
    for problem, label in PROBLEM_NAMES.items():
        runs = {a: frame[(frame.problem == problem) & (frame.algorithm == a)].value.to_numpy() for a in names}
        best = min(names, key=lambda a: runs[a].mean())
        cells = [f"{runs[a].mean():.3g} ({runs[a].std():.2g})" for a in names]
        rows.append([label] + [f"**{c}**" if a == best else c for a, c in zip(names, cells)])
        tests.append([label] + _tests(runs))
        swarms.append((label, runs))
    tables = {"Real-world problems: mean (standard deviation) of the final value": (["Problem", *names], rows)}

    runs = {a: truss[truss.algorithm == a] for a in names}
    rows = [[a, f"{r.weight_1000.mean():.1f} ({r.weight_1000.std(ddof=0):.0f})", f"{r.weight_10000.mean():.1f} ({r.weight_10000.std(ddof=0):.0f})",
             f"{r.weight_10000.min():.1f}", f"{int((r.violation <= experiments.FEASIBILITY).sum())}/{len(r)}"]
            for a, r in sorted(runs.items(), key=lambda item: item[1].weight_10000.mean())]
    tables["Ten-bar truss: best feasible weight, mean (standard deviation)"] = (
        ["Algorithm", "After 1,000 evaluations (lb)", "After 10,000 evaluations (lb)", "Best run (lb)", "Feasible designs"], rows)
    final = {a: r.weight_10000.to_numpy() for a, r in runs.items()}
    tests.append(["Ten-bar truss"] + _tests(final))
    swarms.append(("Ten-bar truss (lb)", final))
    tables["EGRO-CMA against each algorithm in the real-world problems: sign of the difference between the means, and "
           "p-value of the rank-sum test with the adjustment of Holm"] = (["Problem", *RIVALS], tests)
    p = holm([rank_sum(r["EGRO-PSO"], r["PSO"]) for _, r in swarms])
    tables["EGRO-PSO against the swarm that it uses in the real-world problems: means, and p-value of the rank-sum test with the "
           "adjustment of Holm over the five problems"] = (
        ["Problem", "EGRO-PSO", "PSO", "p-value"],
        [[label, f"{r['EGRO-PSO'].mean():.4g}", f"{r['PSO'].mean():.4g}", p_value(q)] for (label, r), q in zip(swarms, p)])
    tables.update(real_world_restarts(frame, truss))
    budgets = [c for c in truss.columns if c.startswith("weight_")]
    tables["Ten-bar truss: mean of the best feasible weight after each number of evaluations"] = (
        ["Algorithm", *(f"{int(c[7:]):,} (lb)" for c in budgets)], [[a] + [f"{r[c].mean():.1f}" for c in budgets] for a, r in runs.items()])
    return tables


def real_world_restarts(frame, truss):
    """The instantiations against the searches with restarts, when these runs exist. Holm is applied over the five problems."""
    known = set(frame.algorithm)
    pairs = [("EGRO-CMA" if experiments.restarts.SINGLE_RUN[a] == "CMA-ES" else "EGRO-PSO", a) for a in experiments.REAL_RESTARTS]
    if not all(a in known for _, a in pairs):
        return {}
    problems = {label: {a: g.value.to_numpy() for a, g in frame[frame.problem == key].groupby("algorithm")} for key, label in PROBLEM_NAMES.items()}
    problems["Ten-bar truss (lb)"] = {a: g.weight_10000.to_numpy() for a, g in truss.groupby("algorithm")}
    columns = []
    for method, search in pairs:
        p = holm([rank_sum(r[method], r[search]) for r in problems.values()])
        columns.append([f"{r[method].mean():.4g} against {r[search].mean():.4g}, {p_value(q)}" for r, q in zip(problems.values(), p)])
    return {"Real-world problems, each method against its population search with restarts: means, and p-value of the rank-sum test with "
            "the adjustment of Holm over the five problems": (
                ["Problem", *(f"{method} against {search}" for method, search in pairs)],
                [[label, *cells] for label, cells in zip(problems, zip(*columns))])}


def _tests(runs):
    p = holm([rank_sum(runs["EGRO-CMA"], runs[a]) for a in RIVALS])
    return [("lower, " if runs["EGRO-CMA"].mean() < runs[a].mean() else "higher, ") + p_value(q) for a, q in zip(RIVALS, p)]


# -------------------------------------------------------------------------------------- complementary results --
def isolated_descents(frame):
    """Descents of L-BFGS-B alone from uniform random points, by the cap on the evaluations of a descent.

    The share of the decrease compares each descent with the one that starts at the same point under the largest cap.
    The values are those of the returned positions."""
    rows, largest = [], frame.cap.max()
    for problem, label in {**PROBLEM_NAMES, "truss": "Ten-bar truss"}.items():
        part = frame[frame.problem == problem].set_index("seed")
        full = part[part.cap == largest]
        total = full.start_value - full.value_at_position
        for cap, group in part.groupby("cap"):
            ends = group.end.value_counts()
            share = ((group.start_value - group.value_at_position) / total)[total > 0]
            apart = int(((group.value - group.value_at_position).abs() > 0.01).sum())
            rows.append([label, f"{cap:,}", *(str(ends.get(end, 0)) for end in ("converged", "cap", "line search")),
                         f"{group.evals.median():,.0f}", f"{group.value_at_position.median():.5g}", f"{100 * share.median():.0f}", str(apart)])
    return {"Descents of L-BFGS-B alone from 120 uniform random points, by the cap on the evaluations of a descent": (
        ["Problem", "Cap", "Converged", "Stopped at the cap", "Ended by the line search", "Median of the evaluations", "Median value",
         "Median share of the decrease (%)", "Descents with the value returned by SciPy more than 0.01 away from that of the position"], rows)}


def longer_descents(real, frame):
    """EGRO-CMA on the two clusters with a larger cap on the descent, against its runs with the selected cap and the same seeds."""
    rows = []
    for (problem, cap), group in frame.groupby(["problem", "T_g"]):
        longer = group.sort_values("run").value.to_numpy()
        selected = real[(real.problem == problem) & (real.algorithm == group.algorithm.iloc[0])].sort_values("run").value.to_numpy()
        rows.append([PROBLEM_NAMES[problem], f"{cap:,}", f"{selected.mean():.1f}", f"{longer.mean():.1f}", count(longer, selected),
                     p_value(signed_rank(longer, selected)[0])])
    return {"EGRO-CMA on the Lennard-Jones clusters with a larger cap on the descent: means, pairs of runs with a lower/equal/higher value "
            "than with the selected cap, and p-value of the signed-rank test": (
                ["Problem", "Cap", "Mean with the selected cap", "Mean with this cap", "Pairs of runs", "p-value"], rows)}


def published_lshade(runs, frame):
    """Our runs of L-SHADE against the mean and the deviation that Fu et al. (2025) print for it, by the test of Welch.

    Both samples have 51 runs. The published values are rounded, so the test is approximate."""
    rows = []
    for dim in sorted(set(runs.dim) & set(frame.dim)):
        theirs, signs = frame[frame.dim == dim].set_index("function"), []
        for function, group in runs[(runs.dim == dim) & (runs.algorithm == "L-SHADE")].groupby("function"):
            errors = values(group)
            mean, deviation, n = float(errors.mean()), float(errors.std(ddof=1)), len(errors)
            other, spread = float(theirs.mean_error[function]), float(theirs.deviation[function])
            other = 0.0 if abs(other) < ZERO else other
            if deviation == 0 and spread == 0:
                p = 1.0 if mean == other else 0.0
            else:
                p = float(stats.ttest_ind_from_stats(mean, deviation, n, other, spread, n, equal_var=False).pvalue)
            signs.append(0 if p >= 0.05 else -1 if mean < other else 1)
        rows.append([str(dim), str(signs.count(-1)), str(signs.count(0)), str(signs.count(1))])
    return {"Our runs of L-SHADE against the mean and the deviation printed by Fu et al. (2025): functions by the test of Welch at 5%": (
        ["Dimension", "Our mean significantly lower", "No difference", "Our mean significantly higher"], rows)}


def radar_matlab(frame):
    """Radar problem on the function that the MATLAB code of the organizers evaluates, which never returns less than 0.5."""
    runs = {a: g.sort_values("run").value.to_numpy() for a, g in frame.groupby("algorithm", sort=False)}
    families, tests = {"EGRO-CMA": [*RIVALS, "IPOP-CMA-ES"], "EGRO-PSO": ["PSO", "PSO multistart", "PSO multistart (1e-6)"]}, {}
    for method, others in families.items():
        for other, p in zip(others, holm([rank_sum(runs[method], runs[other]) for other in others])):
            tests[other, method] = ("lower, " if runs[method].mean() < runs[other].mean() else "higher, ") + p_value(p)
    rows = [[a, f"{v.mean():.4f} ({v.std():.2g})", str(int((v <= 0.5 + 1e-12).sum())), *(tests.get((a, method), "-") for method in families)]
            for a, v in runs.items()]
    return {"Radar polyphase design on the function of the MATLAB code of the organizers: mean (standard deviation), runs at the floor of "
            "0.5, and each instantiation against the algorithm of the row (sign of the difference between the means, and p-value of the "
            "rank-sum test with the adjustment of Holm)": (["Algorithm", "Final value", "Runs at the floor", *families], rows)}


def landing_value(runs, control):
    """Control of the landing value against the runs of the paper: the landing point carries the value of its own position."""
    rows = []
    for dim in sorted(control.dim.unique()):
        for method in experiments.EGRO:
            new = control[(control.dim == dim) & (control.algorithm == method)]
            old = runs[(runs.dim == dim) & (runs.algorithm == method)]
            errors = mean_errors(pd.concat([old.assign(algorithm="paper"), new.assign(algorithm="control")], ignore_index=True), ("control", "paper"))
            pairs = old.merge(new, on=["function", "run"], suffixes=("", "_control"))
            changed = int((np.where(pairs.error.abs() < ZERO, 0.0, pairs.error) != np.where(pairs.error_control.abs() < ZERO, 0.0, pairs.error_control)).sum())
            rows.append([method, str(dim), f"{new.descents.sum():,}", f"{100 * new.differing.sum() / new.descents.sum():.1f}", f"{changed} of {len(pairs)}",
                         count(errors["control"], errors["paper"]), p_value(signed_rank(errors["control"], errors["paper"])[0])])
    return {"Control that gives the landing point the value of its own position, against the runs of the paper: descents, descents "
            "in which the value returned by SciPy differs from that of the position by more than 1e-9 in relative terms, runs whose final "
            "error changes, functions with lower/equal/higher mean error in the control, and p-value of the signed-rank test": (
                ["Method", "Dimension", "Descents", "Differing (%)", "Runs that change", "Functions", "p-value"], rows)}


def landing_value_real_world(real, truss, control):
    """The same control in the real-world problems."""
    columns = ["problem", "algorithm", "run", "value"]
    paper = pd.concat([real[columns], truss.assign(problem="truss", value=truss.weight_10000)[columns]], ignore_index=True)
    pairs = control.merge(paper, on=columns[:3], suffixes=("_control", ""))
    names = {**PROBLEM_NAMES, "truss": "Ten-bar truss (lb)"}
    rows = [[names[problem], method, f"{int(group.descents.sum()):,}", str(int(group.differing.sum())),
             f"{int((group.value != group.value_control).sum())} of {len(group)}", f"{group.value.mean():.6g}", f"{group.value_control.mean():.6g}"]
            for (problem, method), group in pairs.groupby(["problem", "algorithm"], sort=False)]
    return {"The same control in the real-world problems: descents, descents with a differing value, runs whose final value changes, and "
            "means of the final value": (
                ["Problem", "Method", "Descents", "Differing", "Runs that change", "Mean in the paper", "Mean in the control"], rows)}


# ---------------------------------------------------------------------------------------------------- output --
def build_tables(folder=None):
    """Return ``{title: (header, rows)}`` with the result tables of the paper."""
    runs, tables = read("cec2017_runs.csv", folder), {}
    tables.update(main_comparison(runs))
    tables.update(instantiations(runs))
    for name, build in (("published_errors.csv", published), ("cuckoo_runs.csv", cuckoo), ("exact_gradient_runs.csv", gradients),
                        ("descents_runs.csv", lambda r, d: with_others(r, d, ("L-BFGS-B multistart",), "Mean rank with L-BFGS-B alone")[0]),
                        ("restarts_runs.csv", lambda r, o: {**restarts(r, o), **searches(read("descents_runs.csv", folder), o)}),
                        ("sensitivity_runs.csv", sensitivity)):
        frame = read(name, folder)
        if frame is not None:
            tables.update(build(runs, frame))
    frame = read("attribution_runs.csv", folder)
    if frame is not None:
        tables.update(attribution(frame))
    real, truss = read("real_world_runs.csv", folder), read("truss_runs.csv", folder)
    tables.update(real_world(real, truss))
    for name, build in (("isolated_descents.csv", isolated_descents), ("lennard_jones_cap_runs.csv", lambda frame: longer_descents(real, frame)),
                        ("radar_matlab_runs.csv", radar_matlab), ("published_lshade.csv", lambda frame: published_lshade(runs, frame)),
                        ("landing_value_runs.csv", lambda frame: landing_value(runs, frame)),
                        ("landing_value_real_world.csv", lambda frame: landing_value_real_world(real, truss, frame))):
        frame = read(name, folder)
        if frame is not None:
            tables.update(build(frame))
    return tables


INTRODUCTION = (
    "This file is written by `experiments/tables.py` from the runs stored in `experiments/reference/`. The error of a run is the "
    "difference between the best value found and the value of the optimum, and errors below 1e-8 count as zero. The "
    "ranks are those of the Friedman test over the mean errors of the functions, with the average rank for ties. In the "
    "table of the exact gradient, the part of the budget is the first checkpoint at which every run has an error below 1e-8. The "
    "table of sensitivity has two kinds of cells. For the BBOB functions, a cell counts the functions on which the value "
    "of the row gives a lower/equal/higher mean of log10 of the error than the default. For the CEC 2017 functions, it "
    "gives the mean rank of EGRO-CMA among the six other algorithms. The signs mark values significantly better (+) and "
    "worse (-) than the default.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference", default=REFERENCE, help="folder with the runs")
    parser.add_argument("--output", default=os.path.join(HERE, "TABLES.md"), help="file to write")
    args = parser.parse_args()
    lines = ["# Result tables of the paper\n", INTRODUCTION + "\n"]
    for title, (header, rows) in build_tables(args.reference).items():
        lines += [f"## {title}\n", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(row) + " |" for row in rows]
        lines.append("")
    text = "\n".join(lines)
    with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
