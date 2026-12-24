"""Results of a run: the best point, the counters, and the record of each cycle."""
from dataclasses import dataclass, field

import numpy as np

STAGES = ("initial descent", "case-2 descent", "refill descent", "echo sample", "exploration", "exploitation",
          "refinement")


@dataclass
class Cycle:
    """Record of one cycle: a descent followed by its rescue group.

    The points are given in the variables of the user. The object ``echo`` is in the coordinates
    of the search, which are the unit cube when the bounds differ between the variables.
    """

    index: int                    # position of the cycle in the run, counted from 0
    origin: str                   # "initial", "case 2", or "refill": where the seed came from
    parent: int = None            # cycle whose group gave the seed (origin "case 2")
    seed: np.ndarray = None       # start of the descent
    landing: np.ndarray = None    # landing point
    f_landing: float = None       # value at the landing point
    echo: object = None           # egro.echo.Echo
    rho: float = None             # isolation index at the classification
    case: int = None              # 1 or 2; None when the run ended before the classification
    group_x: np.ndarray = None    # best position of the group
    group_f: float = None         # value at that position
    evals: int = 0                # evaluations of the run at the end of the cycle
    f: float = None               # best value of the run at the end of the cycle
    steps: list = field(default_factory=list, repr=False)      # one record per stage


@dataclass
class Result:
    """Outcome of a run.

    Attributes
    ----------
    x : array
        Best point evaluated.
    f : float
        Value of the objective at ``x``.
    evals : int
        Evaluations of the objective, including those of the finite differences and, when
        ``gradient_cost`` is positive, the cost charged for each gradient.
    gradient_evals : int
        Calls to the gradient given by the user.
    stop : str
        Reason for the end of the run: ``"budget"``, ``"target"``, or ``"callback"``.
    method : str
        Name of the method.
    parameters : dict
        Values of the parameters used in the run.
    cycles : list of Cycle
        One record per descent and rescue group.
    improvements : list
        Each improvement of the best value: evaluation count, value, and stage.
    time_s : float
        Duration of the run, in seconds.
    """

    x: np.ndarray
    f: float
    evals: int
    gradient_evals: int = 0
    stop: str = "budget"
    method: str = ""
    parameters: dict = field(default_factory=dict, repr=False)
    cycles: list = field(default_factory=list, repr=False)
    improvements: list = field(default_factory=list, repr=False)
    time_s: float = 0.0

    @property
    def n_descents(self):
        """Number of descents that start a cycle."""
        return len(self.cycles)

    @property
    def n_case1(self):
        """Number of groups that stayed inside the region of the echo."""
        return sum(c.case == 1 for c in self.cycles)

    @property
    def n_case2(self):
        """Number of groups that were drawn out of the region of the echo."""
        return sum(c.case == 2 for c in self.cycles)

    @property
    def history(self):
        """Convergence curve: two arrays, the evaluation counts and the best value after each one.

        The best value is constant between two entries, so the curve is drawn as a step function,
        for example with ``plt.step(*result.history, where="post")``.
        """
        evals = [i.evals for i in self.improvements] + [self.evals]
        values = [i.f for i in self.improvements] + [self.f]
        return np.array(evals), np.array(values, dtype=float)

    def best_at(self, evals):
        """Best value after a given number of evaluations, or after each number of an array."""
        counts, values = self.history
        position = np.searchsorted(counts, evals, side="right") - 1
        return np.where(position >= 0, values[np.maximum(position, 0)], np.nan)[()]

    def stages(self):
        """Work of each stage: a list of dictionaries with applications, evaluations, and improvements.

        ``improvements`` counts how many times the stage improved the best value of the run.
        """
        rows = []
        for stage in STAGES:
            steps = [s for c in self.cycles for s in c.steps if s.stage == stage]
            evals = sum(s.n_evals for s in steps)
            rows.append({"stage": stage, "applications": len(steps), "evals": evals,
                         "share": evals / self.evals if self.evals else 0.0,
                         "improvements": sum(i.stage == stage for i in self.improvements)})
        return rows

    def summary(self):
        """Text with the outcome of the run and the work of each stage."""
        lines = [f"{self.method}: f = {self.f:.10g} after {self.evals:,} evaluations "
                 f"({len(self.x)} variables, stopped by {self.stop}, {self.time_s:.1f} s)"]
        if self.cycles:
            lines.append(f"{self.n_descents} descent{'s' * (self.n_descents != 1)}; {self.n_case1} group"
                         f"{'s' * (self.n_case1 != 1)} in Case 1 and {self.n_case2} in Case 2")
            lines.append(f"{'stage':<16} {'applications':>12} {'evaluations':>12} {'share':>7} {'improvements':>13}")
            for row in self.stages():
                lines.append(f"{row['stage']:<16} {row['applications']:>12,} {row['evals']:>12,} "
                             f"{100 * row['share']:>6.1f}% {row['improvements']:>13,}")
        return "\n".join(lines)

    __str__ = summary
