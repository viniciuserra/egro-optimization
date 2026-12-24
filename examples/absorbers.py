"""Design of vibration absorbers: the problem of the quickstart, written for the command line.

    python -m egro examples/absorbers.py --max-evals 15000 --seed 0

Three absorbers share 5% of the mass of a structure. The cost is the largest amplitude of the
structure over a band of excitation frequencies, and the stroke of each absorber is limited.
"""
import numpy as np

MASS_RATIO = 0.05                      # mass of all the absorbers / mass of the structure
STROKE_LIMIT = 25.0                    # largest displacement relative to the structure, in static deflections
r = np.linspace(0.5, 1.5, 501)         # excitation frequency / natural frequency of the structure

# the three tuning ratios, followed by the three damping ratios
bounds = [(0.7, 1.3)] * 3 + [(0.001, 0.3)] * 3


def response(x):
    """Amplitude of the structure and stroke of each absorber at every frequency, in static deflections."""
    n = len(x) // 2
    tuning, damping = x[:n, None], x[n:, None]
    link = tuning ** 2 + 2j * damping * tuning * r               # spring and damper of each absorber
    transmission = link / (link - r ** 2)                        # motion of the absorber / motion of the structure
    structure = 1.0 / (1.0 - r ** 2 - MASS_RATIO / n * r ** 2 * transmission.sum(axis=0))
    return np.abs(structure), np.abs(structure * (transmission - 1.0))


def cost(x):
    amplitude, _ = response(x)
    return amplitude.max()


def constraints(x):
    _, stroke = response(x)
    return stroke.max(axis=1) / STROKE_LIMIT - 1.0               # one value per absorber
