"""Echo-Guided Rescue Optimization (EGRO): gradient descents guided by population searches.

Typical use::

    import egro

    result = egro.minimize(cost, bounds, method="EGRO-CMA", seed=0)

where ``cost`` is a function of a vector and ``bounds`` has one pair (lower, upper) per variable.
See :class:`egro.EGRO` for the options.
"""
from . import baselines, benchmarks
from .optimizer import EGRO, egro_cma, egro_pso, maximize, minimize, penalize
from .parameters import defaults
from .results import Cycle, Result

__version__ = "1.0.0"

__all__ = [
    "minimize", "maximize", "egro_cma", "egro_pso", "EGRO", "penalize", "defaults",
    "Result", "Cycle", "baselines", "benchmarks",
]
