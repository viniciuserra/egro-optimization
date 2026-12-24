"""Test functions and engineering problems.

Each function of this module builds a :class:`Problem`, which can be called as an objective and
knows its bounds and its best known value::

    from egro import benchmarks

    problem = benchmarks.welded_beam()
    result = egro.minimize(problem, problem.bounds, seed=0)
    problem.cost(result.x), problem.violation(result.x)

The real-world problems of the paper are :func:`fm_sound_wave`, :func:`radar_polyphase_code`,
:func:`lennard_jones` (with 10 and 15 atoms), and :func:`truss_10bar`.
"""
from dataclasses import dataclass

import numpy as np

from .optimizer import penalize


@dataclass
class Problem:
    """A bounded problem, with optional inequality constraints ``g_i(x) <= 0``.

    Calling the problem returns the cost, plus a penalty proportional to the violation of the
    constraints when it has any.
    """

    name: str
    bounds: list
    cost: object                 # function of the variables
    constraints: object = None   # function that returns the values g_i, or None
    best_known: float = None     # best known value of the cost
    x_best: np.ndarray = None    # point with that value, when it is available
    reference: str = ""
    weight: float = 1e6          # penalty per unit of violation

    def __post_init__(self):
        self._objective = self.cost if self.constraints is None else penalize(self.cost, self.constraints, self.weight)

    def __call__(self, x):
        return self._objective(x)

    @property
    def dim(self):
        return len(self.bounds)

    def violation(self, x):
        """Largest violation of the constraints at ``x``: zero or negative when the point is feasible."""
        return -np.inf if self.constraints is None else float(np.max(self.constraints(x)))


# ------------------------------------------------------------------------------------- test functions --
def sphere(dim=10):
    """Sum of squares: convex, with the minimum 0 at the origin."""
    return Problem("Sphere", [(-100.0, 100.0)] * dim, lambda x: float(np.sum(x ** 2)), None, 0.0, np.zeros(dim))


def rosenbrock(dim=10):
    """Curved valley with the minimum 0 at (1, ..., 1)."""
    def f(x):
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))
    return Problem("Rosenbrock", [(-5.0, 10.0)] * dim, f, None, 0.0, np.ones(dim))


def rosenbrock_gradient(x):
    """Gradient of the function of :func:`rosenbrock`."""
    g = np.zeros_like(x)
    g[:-1] = -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return g


def rastrigin(dim=10):
    """Regular grid of local minima, with the global minimum 0 at the origin."""
    def f(x):
        return float(10.0 * len(x) + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))
    return Problem("Rastrigin", [(-5.12, 5.12)] * dim, f, None, 0.0, np.zeros(dim))


def ackley(dim=10):
    """Nearly flat outer region and a narrow basin around the global minimum 0 at the origin."""
    def f(x):
        return float(20.0 + np.e - 20.0 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
                     - np.exp(np.mean(np.cos(2.0 * np.pi * x))))
    return Problem("Ackley", [(-32.0, 32.0)] * dim, f, None, 0.0, np.zeros(dim))


def griewank(dim=10):
    """Parabola with a superposed oscillation, with the global minimum 0 at the origin."""
    def f(x):
        return float(1.0 + np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1)))))
    return Problem("Griewank", [(-600.0, 600.0)] * dim, f, None, 0.0, np.zeros(dim))


# --------------------------------------------------------------------------- classical design problems --
def tension_spring():
    """Weight of a tension/compression spring: wire diameter, mean coil diameter, and number of active coils."""
    def cost(x):
        wire, coil, turns = x
        return (turns + 2.0) * coil * wire ** 2

    def constraints(x):
        wire, coil, turns = x
        return [1.0 - coil ** 3 * turns / (71785.0 * wire ** 4),
                (4.0 * coil ** 2 - wire * coil) / (12566.0 * (coil * wire ** 3 - wire ** 4))
                + 1.0 / (5108.0 * wire ** 2) - 1.0,
                1.0 - 140.45 * wire / (coil ** 2 * turns),
                (wire + coil) / 1.5 - 1.0]
    return Problem("Tension/compression spring", [(0.05, 2.0), (0.25, 1.30), (2.0, 15.0)], cost, constraints,
                   0.012665, np.array([0.051689, 0.356718, 11.288966]), "Belegundu (1982); Coello Coello (2000)")


def pressure_vessel():
    """Cost of a cylindrical pressure vessel: shell and head thicknesses, inner radius, and length.

    The thicknesses are multiples of 0.0625 in. They are rounded inside the functions, which is the
    usual way to treat a discrete variable with a continuous method.
    """
    def plate(value):
        return np.round(value / 0.0625) * 0.0625

    def cost(x):
        shell, head, radius, length = plate(x[0]), plate(x[1]), x[2], x[3]
        return (0.6224 * shell * radius * length + 1.7781 * head * radius ** 2 + 3.1661 * shell ** 2 * length
                + 19.84 * shell ** 2 * radius)

    def constraints(x):
        shell, head, radius, length = plate(x[0]), plate(x[1]), x[2], x[3]
        volume = np.pi * radius ** 2 * length + (4.0 / 3.0) * np.pi * radius ** 3
        return [0.0193 * radius / shell - 1.0, 0.00954 * radius / head - 1.0, 1296000.0 / volume - 1.0,
                length / 240.0 - 1.0]
    return Problem("Pressure vessel", [(0.0625, 6.1875), (0.0625, 6.1875), (10.0, 200.0), (10.0, 200.0)], cost,
                   constraints, 6059.714335, np.array([0.8125, 0.4375, 42.098446, 176.636596]),
                   "Kannan and Kramer (1994); Coello Coello (2000)")


def welded_beam():
    """Cost of a welded beam: weld thickness, weld length, bar height, and bar thickness."""
    load, length, young, shear = 6000.0, 14.0, 30e6, 12e6                      # lb, in, psi, psi
    shear_limit, stress_limit, deflection_limit = 13600.0, 30000.0, 0.25       # psi, psi, in

    def cost(x):
        h, l, t, b = x
        return 1.10471 * h ** 2 * l + 0.04811 * t * b * (14.0 + l)

    def constraints(x):
        h, l, t, b = x
        radius = np.sqrt(l ** 2 / 4.0 + ((h + t) / 2.0) ** 2)
        moment = load * (length + l / 2.0)
        inertia = 2.0 * (np.sqrt(2.0) * h * l * (l ** 2 / 12.0 + ((h + t) / 2.0) ** 2))
        primary, secondary = load / (np.sqrt(2.0) * h * l), moment * radius / inertia
        tau = np.sqrt(primary ** 2 + 2.0 * primary * secondary * l / (2.0 * radius) + secondary ** 2)
        sigma = 6.0 * load * length / (b * t ** 2)
        deflection = 4.0 * load * length ** 3 / (young * t ** 3 * b)
        buckling = (4.013 * young * np.sqrt(t ** 2 * b ** 6 / 36.0) / length ** 2
                    * (1.0 - t / (2.0 * length) * np.sqrt(young / (4.0 * shear))))
        return [tau / shear_limit - 1.0, sigma / stress_limit - 1.0, h / b - 1.0,
                (0.10471 * h ** 2 + 0.04811 * t * b * (14.0 + l)) / 5.0 - 1.0, 0.125 / h - 1.0,
                deflection / deflection_limit - 1.0, 1.0 - buckling / load]
    return Problem("Welded beam", [(0.1, 2.0), (0.1, 10.0), (0.1, 10.0), (0.1, 2.0)], cost, constraints,
                   1.724852, np.array([0.205730, 3.470489, 9.036624, 0.205730]), "Coello Coello (2000)")


def speed_reducer():
    """Weight of a speed reducer with seven variables. The third one, the number of teeth, is an integer."""
    def cost(x):
        b, m, z, l1, l2, d1, d2 = x[0], x[1], np.round(x[2]), x[3], x[4], x[5], x[6]
        return (0.7854 * b * m ** 2 * (3.3333 * z ** 2 + 14.9334 * z - 43.0934) - 1.508 * b * (d1 ** 2 + d2 ** 2)
                + 7.4777 * (d1 ** 3 + d2 ** 3) + 0.7854 * (l1 * d1 ** 2 + l2 * d2 ** 2))

    def constraints(x):
        b, m, z, l1, l2, d1, d2 = x[0], x[1], np.round(x[2]), x[3], x[4], x[5], x[6]
        return [27.0 / (b * m ** 2 * z) - 1.0, 397.5 / (b * m ** 2 * z ** 2) - 1.0,
                1.93 * l1 ** 3 / (m * z * d1 ** 4) - 1.0, 1.93 * l2 ** 3 / (m * z * d2 ** 4) - 1.0,
                np.sqrt((745.0 * l1 / (m * z)) ** 2 + 16.9e6) / (110.0 * d1 ** 3) - 1.0,
                np.sqrt((745.0 * l2 / (m * z)) ** 2 + 157.5e6) / (85.0 * d2 ** 3) - 1.0,
                m * z / 40.0 - 1.0, 5.0 * m / b - 1.0, b / (12.0 * m) - 1.0,
                (1.5 * d1 + 1.9) / l1 - 1.0, (1.1 * d2 + 1.9) / l2 - 1.0]
    return Problem("Speed reducer", [(2.6, 3.6), (0.7, 0.8), (17.0, 28.0), (7.3, 8.3), (7.3, 8.3), (2.9, 3.9),
                                     (5.0, 5.5)], cost, constraints, 2994.471066,
                   np.array([3.5, 0.7, 17.0, 7.3, 7.715320, 3.350215, 5.286654]), "Golinski (1973)")


# ------------------------------------------------------------------------------ problems of the paper --
class _Truss:
    """Planar truss with ten bars, solved by the finite-element method at each evaluation."""

    nodes = np.array([[720.0, 360.0], [720.0, 0.0], [360.0, 360.0], [360.0, 0.0], [0.0, 360.0], [0.0, 0.0]])   # in
    bars = [(4, 2), (2, 0), (5, 3), (3, 1), (2, 3), (0, 1), (4, 3), (5, 2), (2, 1), (3, 0)]
    young, density = 1.0e4, 0.1                    # ksi, lb/in^3
    stress_limit, displacement_limit = 25.0, 2.0   # ksi, in

    def __init__(self):
        self.load = np.zeros(8)                    # nodes 1 to 4 are free; nodes 5 and 6 are fixed
        self.load[[3, 7]] = -100.0                 # kip, vertical, at nodes 2 and 4
        self.geometry = []
        for i, j in self.bars:
            delta = self.nodes[j] - self.nodes[i]
            length = float(np.hypot(*delta))
            self.geometry.append((i, j, length, delta[0] / length, delta[1] / length))

    def weight(self, areas):
        return self.density * float(sum(a * bar[2] for a, bar in zip(areas, self.geometry)))

    def solve(self, areas):
        """Displacements of the free nodes and stress of each bar."""
        stiffness = np.zeros((12, 12))
        for area, (i, j, length, c, s) in zip(areas, self.geometry):
            t = np.array([-c, -s, c, s])
            dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
            stiffness[np.ix_(dofs, dofs)] += (self.young * area / length) * np.outer(t, t)
        u = np.zeros(12)
        free = list(range(8))
        u[free] = np.linalg.solve(stiffness[np.ix_(free, free)], self.load)
        stress = np.array([self.young / length * float(np.dot([-c, -s, c, s], u[[2 * i, 2 * i + 1, 2 * j, 2 * j + 1]]))
                           for i, j, length, c, s in self.geometry])
        return u[free], stress

    def constraints(self, areas):
        """Stress in the ten bars and vertical displacement of the four free nodes, relative to their limits."""
        try:
            u, stress = self.solve(np.asarray(areas, dtype=float))
        except np.linalg.LinAlgError:
            return [1e6] * 14
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(stress))):
            return [1e6] * 14
        return ([abs(s) / self.stress_limit - 1.0 for s in stress]
                + [abs(u[i]) / self.displacement_limit - 1.0 for i in (1, 3, 5, 7)])


def truss_10bar():
    """Weight of a cantilever truss with ten bars, whose cross-section areas are the variables.

    Each evaluation assembles the stiffness matrix and solves ``K u = F``. The stress of every bar
    is limited to 25 ksi, and the vertical displacement of the free nodes to 2 in.
    """
    truss = _Truss()
    return Problem("10-bar truss", [(0.1, 35.0)] * 10, truss.weight, truss.constraints, 5060.85,
                   np.array([30.522, 0.100, 23.200, 15.223, 0.100, 0.551, 7.457, 21.036, 21.528, 0.100]),
                   "Haug and Arora (1979)")


def fm_sound_wave():
    """Estimation of the six parameters of a frequency-modulated sound wave (problem T01 of CEC 2011)."""
    theta, t = 2.0 * np.pi / 100.0, np.arange(101, dtype=float)
    solution = np.array([1.0, 5.0, -1.5, 4.8, 2.0, 4.9])

    def wave(p):
        a1, w1, a2, w2, a3, w3 = p
        return a1 * np.sin(w1 * t * theta + a2 * np.sin(w2 * t * theta + a3 * np.sin(w3 * t * theta)))

    target = wave(solution)
    return Problem("FM sound wave", [(-6.4, 6.35)] * 6, lambda x: float(np.sum((wave(x) - target) ** 2)), None, 0.0,
                   solution, "Das and Suganthan (2010), T01")


def radar_polyphase_code():
    """Design of a spread-spectrum radar polyphase code with 20 phases (problem T07 of CEC 2011)."""
    n = 20
    i, j = np.arange(1, n + 1)[:, None], np.arange(1, n + 1)[None, :]
    odd_terms, even_terms = j >= i, j >= i[:-1] + 1
    odd_start = np.minimum(np.abs(2 * i - j - 1), n)
    even_start = np.minimum(np.abs(2 * i[:-1] - j), n)

    def cost(x):
        total = np.concatenate(([0.0], np.cumsum(np.asarray(x, dtype=float))))
        odd = np.sum(np.cos(total[j] - total[odd_start]) * odd_terms, axis=1)
        even = 0.5 + np.sum(np.cos(total[j] - total[even_start]) * even_terms, axis=1)
        phi = np.concatenate((odd, even))
        return float(max(phi.max(), -phi.min()))
    return Problem("Radar polyphase code", [(0.0, 2.0 * np.pi)] * n, cost, None, 0.5, None,
                   "Das and Suganthan (2010), T07")


def lennard_jones(atoms=10):
    """Potential energy of a cluster of atoms, with three coordinates per atom (problem T02 of CEC 2011).

    The best known values are available for 10 atoms, the size of the competition, and for 15. The
    potential is flat between distant atoms and grows without limit when two atoms approach each
    other. The number of local minima grows quickly with the number of atoms.
    """
    known = {10: -28.422532, 15: -52.322627}
    pairs = np.triu_indices(atoms, k=1)

    def cost(x):
        position = np.asarray(x, dtype=float).reshape(-1, 3)
        difference = position[:, None, :] - position[None, :, :]
        distance2 = np.maximum(np.sum(difference * difference, axis=-1)[pairs], 1e-10)
        inverse6 = 1.0 / distance2 ** 3
        return float(np.sum(inverse6 * inverse6 - 2.0 * inverse6))

    bounds = [(0.0, 4.0), (0.0, 4.0), (0.0, np.pi)]
    for k in range(4, 3 * atoms + 1):
        half = 4.0 + 0.25 * ((k - 4) // 3)
        bounds.append((-half, half))
    return Problem(f"Lennard-Jones cluster ({atoms} atoms)", bounds, cost, None, known.get(atoms), None,
                   "Das and Suganthan (2010), T02; Wales and Doye (1997)")
