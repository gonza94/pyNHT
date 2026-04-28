from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma, gammainc


Array = Any
SPEED_OF_LIGHT = 299_792_458.0


@dataclass(frozen=True)
class NestedAirbagRings:
    """
    Radial rings for the nested-airbag NHT approximation.

    The rings are equal-probability radial bins of a one-dimensional radial
    distribution. The representative radius of each ring is the conditional
    mean radius in that bin:

        r_j = integral_{q_j}^{q_{j+1}} r f(r) dr
              / integral_{q_j}^{q_{j+1}} f(r) dr

    For the Gaussian bunch case used in the Mathematica notebooks, the radial
    phase-space amplitude follows ChiDistribution[2], equivalent to SciPy's
    chi(df=2). That is the radial distribution of a 2D standard normal.

    Attributes
    ----------
    boundaries:
        Ring bin boundaries q_j. Shape: (n_rings + 1,). The final boundary is
        usually infinity.

    radii:
        Dimensionless representative ring radii.

    z_radii:
        Longitudinal ring radii, z_radii = sigma_z * radii.

    tau:
        Time ring radii for matrix assembly, tau = z_radii / c.
    """

    boundaries: np.ndarray
    radii: np.ndarray
    z_radii: np.ndarray
    tau: np.ndarray
    sigma_z: float
    c: float
    distribution_name: str

    @property
    def n_rings(self) -> int:
        return int(self.radii.shape[0])

    @classmethod
    def gaussian(
        cls,
        n_rings: int,
        *,
        sigma_z: float = 1.0,
        c: float = SPEED_OF_LIGHT,
    ) -> NestedAirbagRings:
        """
        Build rings for a Gaussian longitudinal phase-space distribution.

        This reproduces the Mathematica construction:

            dist = ChiDistribution[2]

        followed by equal-CDF bins and conditional mean radii.
        """
        if n_rings <= 0:
            raise ValueError("n_rings must be positive.")

        if sigma_z <= 0:
            raise ValueError("sigma_z must be positive.")

        if c <= 0:
            raise ValueError("c must be positive.")

        boundaries = _rayleigh_equal_probability_boundaries(n_rings)
        radii = _rayleigh_conditional_mean_radii(boundaries)
        z_radii = sigma_z * radii
        tau = z_radii / c

        return cls(
            boundaries=boundaries,
            radii=radii,
            z_radii=z_radii,
            tau=tau,
            sigma_z=sigma_z,
            c=c,
            distribution_name="gaussian_chi2",
        )

    @classmethod
    def from_distribution(
        cls,
        *,
        n_rings: int,
        distribution: Any,
        sigma_z: float = 1.0,
        c: float = SPEED_OF_LIGHT,
        distribution_name: str = "custom",
    ) -> NestedAirbagRings:
        """
        Build rings from a frozen SciPy-like radial distribution.

        The distribution must provide ``ppf``, ``cdf``, and ``pdf`` methods.
        This keeps the API open for future non-Gaussian bunch models without
        changing matrix assembly code.
        """
        if n_rings <= 0:
            raise ValueError("n_rings must be positive.")

        if sigma_z <= 0:
            raise ValueError("sigma_z must be positive.")

        if c <= 0:
            raise ValueError("c must be positive.")

        for method_name in ("ppf", "cdf", "pdf"):
            if not hasattr(distribution, method_name):
                raise TypeError(f"distribution must provide {method_name}().")

        probabilities = np.linspace(0.0, 1.0, n_rings + 1)
        boundaries = np.asarray(distribution.ppf(probabilities), dtype=float)

        if not np.isfinite(boundaries[0]):
            raise ValueError("distribution ppf(0) must be finite.")

        radii = np.empty(n_rings, dtype=float)

        for i in range(n_rings):
            lo = float(boundaries[i])
            hi = float(boundaries[i + 1])

            probability = float(distribution.cdf(hi) - distribution.cdf(lo))
            if probability <= 0:
                raise ValueError("ring probability must be positive.")

            first_moment, _ = quad(
                lambda x: x * distribution.pdf(x),
                lo,
                hi,
                epsabs=1e-12,
                epsrel=1e-12,
                limit=200,
            )
            radii[i] = first_moment / probability

        z_radii = sigma_z * radii
        tau = z_radii / c

        return cls(
            boundaries=boundaries,
            radii=radii,
            z_radii=z_radii,
            tau=tau,
            sigma_z=float(sigma_z),
            c=float(c),
            distribution_name=distribution_name,
        )


def _rayleigh_equal_probability_boundaries(n_rings: int) -> np.ndarray:
    """
    Equal-CDF boundaries for ChiDistribution[2].
    """
    probabilities = np.linspace(0.0, 1.0, n_rings + 1)
    boundaries = np.empty_like(probabilities)

    finite = probabilities < 1.0
    boundaries[finite] = np.sqrt(-2.0 * np.log1p(-probabilities[finite]))
    boundaries[~finite] = np.inf

    return boundaries


def _rayleigh_conditional_mean_radii(boundaries: np.ndarray) -> np.ndarray:
    """
    Conditional mean radii for ChiDistribution[2] bins.

    For f(r) = r exp(-r^2/2),

        integral r f(r) dr = integral r^2 exp(-r^2/2) dr

    and the finite-bin integral is represented with the lower incomplete gamma.
    """
    radii = np.empty(boundaries.shape[0] - 1, dtype=float)
    prefactor = np.sqrt(2.0) * gamma(1.5)

    for i in range(radii.shape[0]):
        lo = float(boundaries[i])
        hi = float(boundaries[i + 1])

        t_lo = 0.5 * lo * lo
        t_hi = np.inf if np.isinf(hi) else 0.5 * hi * hi

        lower = gammainc(1.5, t_lo)
        upper = 1.0 if np.isinf(t_hi) else gammainc(1.5, t_hi)
        first_moment = prefactor * (upper - lower)

        probability = np.exp(-0.5 * lo * lo)
        if np.isfinite(hi):
            probability -= np.exp(-0.5 * hi * hi)

        radii[i] = first_moment / probability

    return radii
