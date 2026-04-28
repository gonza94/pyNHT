# src/pynht/core/kernels.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.special import gamma, hyp2f1, rgamma


Array = Any
KernelKind = Literal["theta", "resistive_wall"]


@dataclass(frozen=True)
class KernelConfig:
    """
    Configuration for analytic Bessel kernel calculations.

    These kernels appear in the NHT impedance matrix.

    theta:
        Phi^(1)_{lmab} = integral_0^inf J_l(w tau_a) J_m(w tau_b) / w dw

    resistive_wall:
        Phi^(1/2)_{lmab} = integral_0^inf J_l(w tau_a) J_m(w tau_b) / sqrt(w) dw

    Notes
    -----
    This module intentionally starts with NumPy/SciPy only.

    Later, if we need differentiability through kernel factors, we can add a
    JAX implementation. For now, these are mostly precomputed basis factors.
    """

    kind: KernelKind
    equal_tol: float = 1e-14


def _is_equal(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _hyp2f1_regularized(a: float, b: float, c: float, z: float) -> float:
    """
    Match Mathematica's Hypergeometric2F1Regularized[a, b, c, z].
    """
    return hyp2f1(a, b, c, z) * rgamma(c)


def _signed_bessel_order_factor(order: int) -> float:
    """
    Sign from Mathematica's integer-order Bessel symmetry.

    The report notebooks use J_-n(x) = (-1)^n J_n(x), so each negative
    head-tail order contributes (-1)^abs(order).
    """
    if order < 0:
        return float((-1) ** abs(order))

    return 1.0


def phi_theta_scalar(
    l: int,
    m: int,
    tau_a: float,
    tau_b: float,
    *,
    equal_tol: float = 1e-14,
) -> float:
    """
    Compute theta-wake kernel:

        Phi^(1)_{lmab} = integral_0^inf J_l(w tau_a) J_m(w tau_b) / w dw

    This corresponds to lambda = 1 in the Weber-Schafheitlin integral.

    Parameters
    ----------
    l, m:
        Azimuthal harmonic indices. This implementation assumes non-negative
        Bessel orders. If using negative head-tail indices, map them before
        calling this routine or use Bessel symmetry carefully.

    tau_a, tau_b:
        Ring radii in time units.

    Returns
    -------
    float
        Analytic kernel value.
    """
    if l < 0 or m < 0:
        raise ValueError("phi_theta_scalar currently expects non-negative l and m.")

    if tau_a <= 0 or tau_b <= 0:
        raise ValueError("tau_a and tau_b must be positive.")

    # Special l = m = 0 case is divergent before the full theta-wake
    # symmetry/delta combination. In the reduced expression used in the report,
    # this term is set to zero for the principal kernel.
    if l == 0 and m == 0:
        return 0.0

    # Equal-radius cases
    if _is_equal(tau_a, tau_b, equal_tol):
        if l == m:
            return 1.0 / (2.0 * l)

        # Eq. used in report for tau_a == tau_b, l != m
        return (2.0 / np.pi) * np.sin(0.5 * np.pi * (l - m)) / (l**2 - m**2)

    # tau_b > tau_a
    if tau_b > tau_a:
        x = tau_a / tau_b

        if l == m:
            return x**l / (2.0 * l)

        return (
            x**l
            * gamma(0.5 * (l + m))
            * 0.5
            * rgamma(1.0 + 0.5 * (m - l))
            * _hyp2f1_regularized(
                0.5 * (l - m),
                0.5 * (l + m),
                1.0 + l,
                x**2,
            )
        )

    # tau_a > tau_b
    x = tau_b / tau_a

    if l == m:
        return x**m / (2.0 * m)

    return (
        x**m
        * gamma(0.5 * (m + l))
        * 0.5
        * rgamma(1.0 + 0.5 * (l - m))
        * _hyp2f1_regularized(
            0.5 * (m - l),
            0.5 * (m + l),
            1.0 + m,
            x**2,
        )
    )


def phi_resistive_wall_scalar(
    l: int,
    m: int,
    tau_a: float,
    tau_b: float,
    *,
    equal_tol: float = 1e-14,
) -> float:
    """
    Compute resistive-wall kernel:

        Phi^(1/2)_{lmab}
        = integral_0^inf J_l(w tau_a) J_m(w tau_b) / sqrt(w) dw

    Parameters
    ----------
    l, m:
        Azimuthal harmonic indices. This implementation assumes non-negative
        Bessel orders.

    tau_a, tau_b:
        Ring radii in time units.

    Returns
    -------
    float
        Analytic kernel value.
    """
    if l < 0 or m < 0:
        raise ValueError(
            "phi_resistive_wall_scalar currently expects non-negative l and m."
        )

    if tau_a <= 0 or tau_b <= 0:
        raise ValueError("tau_a and tau_b must be positive.")

    # Equal-radius cases
    if _is_equal(tau_a, tau_b, equal_tol):
        if l == m:
            return (
                np.sqrt(2.0 / np.pi)
                * gamma(5.0 / 4.0)
                * gamma(l + 1.0 / 4.0)
                / (
                    np.sqrt(tau_a)
                    * gamma(3.0 / 4.0)
                    * gamma(l + 3.0 / 4.0)
                )
            )

        return (
            np.sqrt(np.pi / (2.0 * tau_a))
            * gamma(0.25 + 0.5 * (l + m))
            * rgamma(0.75 + 0.5 * (l - m))
            * rgamma(0.75 + 0.5 * (m - l))
            * rgamma(0.75 + 0.5 * (l + m))
        )

    # tau_b > tau_a
    if tau_b > tau_a:
        x = tau_a / tau_b

        return (
            np.sqrt(0.5)
            * tau_a**l
            / tau_b ** (l + 0.5)
            * gamma(0.25 + 0.5 * (l + m))
            * rgamma(0.75 + 0.5 * (l - m))
            * _hyp2f1_regularized(
                0.25 + 0.5 * (l - m),
                0.25 + 0.5 * (l + m),
                1.0 + l,
                x**2,
            )
        )

    # tau_a > tau_b
    x = tau_b / tau_a

    return (
        np.sqrt(0.5)
        * tau_b**m
        / tau_a ** (m + 0.5)
        * gamma(0.25 + 0.5 * (m + l))
        * rgamma(0.75 + 0.5 * (m - l))
        * _hyp2f1_regularized(
            0.25 + 0.5 * (m - l),
            0.25 + 0.5 * (m + l),
            1.0 + m,
            x**2,
        )
    )


def kernel_scalar(
    kind: KernelKind,
    l: int,
    m: int,
    tau_a: float,
    tau_b: float,
    *,
    equal_tol: float = 1e-14,
) -> float:
    """
    Dispatch scalar kernel calculation.
    """
    if kind == "theta":
        return phi_theta_scalar(l, m, tau_a, tau_b, equal_tol=equal_tol)

    if kind == "resistive_wall":
        return phi_resistive_wall_scalar(l, m, tau_a, tau_b, equal_tol=equal_tol)

    raise ValueError(f"Unknown kernel kind: {kind}")


def signed_kernel_scalar(
    kind: KernelKind,
    l: int,
    m: int,
    tau_a: float,
    tau_b: float,
    *,
    equal_tol: float = 1e-14,
) -> float:
    """
    Dispatch scalar kernel calculation for signed head-tail orders.

    This follows the Mathematica report notebooks:

        J_-n(x) = (-1)^n J_n(x)

    The analytic Weber-Schafheitlin kernels are evaluated with non-negative
    Bessel orders after applying that symmetry factor.
    """
    sign = _signed_bessel_order_factor(l) * _signed_bessel_order_factor(m)

    return sign * kernel_scalar(
        kind,
        abs(l),
        abs(m),
        tau_a,
        tau_b,
        equal_tol=equal_tol,
    )


def build_kernel_matrix(
    basis: Any,
    tau: Array,
    config: KernelConfig,
) -> np.ndarray:
    """
    Build dense kernel matrix Phi_{lm alpha beta} in flattened basis.

    Parameters
    ----------
    basis:
        HeadTailBasis from basis.py.

    tau:
        Ring radii in time units. Shape: (n_rings,)

    config:
        kernelConfig.

    Returns
    -------
    Phi:
        Real dense matrix with shape (basis.size, basis.size).

    Notes
    -----
    This routine uses Python loops intentionally at first. It is clear,
    testable, and fine for small/medium NHT basis sizes.

    Later optimization options:
    - cache by (kind, m_max, n_rings, tau)
    - vectorize
    - JAX implementation
    - Numba implementation
    """
    tau = np.asarray(tau, dtype=float)

    if tau.ndim != 1:
        raise ValueError("tau must be a 1D array.")

    if tau.shape[0] != basis.n_rings:
        raise ValueError("tau length must match basis.n_rings.")

    if np.any(tau <= 0):
        raise ValueError("All tau values must be positive.")

    phi = np.zeros((basis.size, basis.size), dtype=float)

    basis_m = np.asarray(basis.m)
    basis_alpha = np.asarray(basis.alpha)

    for i in range(basis.size):
        l = int(basis_m[i])
        alpha = int(basis_alpha[i])

        for j in range(basis.size):
            m = int(basis_m[j])
            beta = int(basis_alpha[j])

            phi[i, j] = signed_kernel_scalar(
                config.kind,
                l,
                m,
                tau[alpha],
                tau[beta],
                equal_tol=config.equal_tol,
            )

    return phi
