"""Parameters of the method: default values of each instantiation, and validation.

The names follow the symbols of the paper. The spreads ``sigma_ref`` and ``sigma_min`` are
fractions of the width of the search space.
"""
import difflib
from types import SimpleNamespace

#                  EGRO-CMA  EGRO-PSO
_SHARED = {
    "n_s":        (10,       5),        # initial seeds, drawn uniformly inside the bounds
    "T_g":        (1000,     5000),     # maximum evaluations of a descent (integer, or function of the dimension)
    "sigma_ref":  (0.30,     0.30),     # reference spread of the ellipsoid
    "sigma_min":  (0.05,     0.005),    # minimum spread of the ellipsoid
    "beta_r":     (0.5,      0.5),      # ratio between the minor and the major axis of the ellipsoid
    "sigma_dist": (0.75,     1.0),      # initial spread of the group, in units of the major axis
    "n_p":        (30,       20),       # agents per group
    "T_diag":     (120,      180),      # iterations of the group before the classification
    "T_inner":    (2400,     300),      # maximum number of iterations of the group
    "margin":     (0.25,     0.10),     # margin of the threshold above the landing value: alpha_in = 1 - beta_r**2 + margin
    "N_spawn":    (40,       20),       # maximum number of seeds that Case 2 adds to the queue
}
_SWARM = {
    "w": 0.729, "c1": 1.494, "c2": 1.494,        # inertia and acceleration before the classification
    "w_e": 0.6, "c1_e": 1.7, "c2_e": 1.7,        # the same coefficients in Case 1 (exploitation)
    "beta_mpd": 0.01,     # the swarm stops when its mean pairwise distance falls to this fraction of the initial one
}

DEFAULTS = {
    "EGRO-CMA": {name: values[0] for name, values in _SHARED.items()},
    "EGRO-PSO": dict({name: values[1] for name, values in _SHARED.items()}, **_SWARM),
}
# arguments of egro.minimize and egro.EGRO, used only to suggest the right name after a typing error
_OPTIONS = ("max_evals", "seed", "gradient", "gradient_cost", "descent", "target", "normalize", "callback", "verbose")
_INTEGERS = {"n_s": 1, "n_p": 2, "T_diag": 1, "T_inner": 2, "N_spawn": 0}


def defaults(method="EGRO-CMA"):
    """Return a dictionary with the default parameters of an instantiation."""
    if method not in DEFAULTS:
        raise ValueError(f"method must be one of {sorted(DEFAULTS)}; got {method!r}.")
    return dict(DEFAULTS[method])


def resolve(base, given, dim):
    """Merge the values given by the user into the defaults ``base`` and check them.

    Returns a namespace with one attribute per parameter, plus ``alpha_in``.
    """
    unknown = [name for name in given if name not in base]
    if unknown:
        close = difflib.get_close_matches(unknown[0], [*base, *_OPTIONS], n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        raise TypeError(f"Unknown option or parameter {unknown[0]!r}.{hint} The parameters of this method are: "
                        f"{', '.join(base)}.")
    values = dict(base, **given)
    values["T_g"] = int(values["T_g"](dim)) if callable(values["T_g"]) else _integer("T_g", values["T_g"], 1)
    for name, minimum in _INTEGERS.items():
        values[name] = _integer(name, values[name], minimum)
    p = SimpleNamespace(**values)
    if p.T_inner <= p.T_diag:
        raise ValueError(f"T_inner ({p.T_inner}) must exceed T_diag ({p.T_diag}).")
    if not 0.0 < p.sigma_min <= p.sigma_ref:
        raise ValueError("sigma_min and sigma_ref must satisfy 0 < sigma_min <= sigma_ref.")
    if not 0.0 < p.beta_r <= 1.0:
        raise ValueError("beta_r must lie between 0 (exclusive) and 1.")
    if not p.sigma_dist > 0.0:
        raise ValueError("sigma_dist must be positive.")
    if not p.margin > 0.0:
        raise ValueError("margin must be positive, so that the landing point itself stays below the threshold.")
    p.alpha_in = round(1.0 - p.beta_r ** 2 + p.margin, 12)
    return p


def _integer(name, value, minimum):
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}; got {value!r}.")
    return int(value)
