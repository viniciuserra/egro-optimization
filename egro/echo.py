"""Geometry of the echo: the region that a descent leaves for its rescue group."""
import numpy as np


class Echo:
    """Ellipsoid defined by the path of a descent.

    The major axis follows the direction from the start of the descent to its landing point. A
    long descent gives a small ellipsoid and a short one gives a large ellipsoid. The landing
    point is a focus of the ellipsoid, whose center lies ahead of it, in the territory that the
    descent did not reach.

    Parameters
    ----------
    start, landing : array
        First and last point of the descent, in the coordinates of the search.
    width : float
        Width of the search space, ``upper - lower``.
    sigma_ref, sigma_min, beta_r : float
        Reference spread and minimum spread, as fractions of ``width``, and ratio between the
        minor and the major axis.

    Attributes
    ----------
    direction : array
        Unit vector of the descent. It is the first coordinate axis when the descent did not move.
    sigma_long, sigma_short : float
        Semi-axes along the direction of the descent and perpendicular to it.
    center : array
        Center of the ellipsoid. It can fall outside the bounds.
    """

    def __init__(self, start, landing, width, sigma_ref, sigma_min, beta_r):
        self.start, self.landing = start, landing
        reference, floor = sigma_ref * width, sigma_min * width
        distance = float(np.linalg.norm(landing - start))
        self.sigma_long = max(reference / (1.0 + distance / reference), floor)
        self.sigma_short = beta_r * self.sigma_long
        focus = float(np.sqrt(max(self.sigma_long ** 2 - self.sigma_short ** 2, 0.0)))
        if distance > 1e-10:
            self.direction = (landing - start) / (distance + 1e-30)
        else:
            self.direction = np.eye(len(landing))[0]
        self.center = landing + focus * self.direction

    def index(self, x):
        """Isolation index of the point ``x``: its squared Mahalanobis distance from the center.

        The index is 1 on the surface of the ellipsoid and ``1 - beta_r**2`` at the landing point.
        """
        delta = x - self.center
        along = float(np.dot(delta, self.direction))
        across2 = max(float(np.dot(delta, delta)) - along ** 2, 0.0)
        return (along / self.sigma_long) ** 2 + across2 / self.sigma_short ** 2

    def shape(self, sigma_0):
        """Matrix ``M`` that maps a standard normal vector ``z`` onto the group: ``center + M z``.

        ``M`` is the square root of ``sigma_0**2 * C_0``, in which ``C_0`` has the axes of the
        ellipsoid and unit mean eigenvalue.
        """
        d = len(self.center)
        mean_eigenvalue = (self.sigma_long ** 2 + self.sigma_short ** 2 * (d - 1)) / d
        along = sigma_0 * self.sigma_long / np.sqrt(mean_eigenvalue)
        across = sigma_0 * self.sigma_short / np.sqrt(mean_eigenvalue)
        projector = np.outer(self.direction, self.direction)
        return along * projector + across * (np.eye(d) - projector)
