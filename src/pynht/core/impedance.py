# src/pynht/core/impedance.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pynht.core.kernels import (
    KernelConfig,
    build_kernel_matrix,
)

Array = Any

ImpedanceKind = Literal["theta", "resistive_wall"]


@dataclass(frozen=True)
class ImpedanceScale:
    """
    Common NHT scaling factor.

    In Burov-style NHT notation:

        Zhat_lmab = i^(l-m) * kappa / n_r * [impedance integral]

    where

        kappa = N_b r0 R0 / (8 pi^2 gamma Q_beta Q_s)

    Keep kappa outside the impedance model so scans over intensity or
    machine parameters are explicit.
    """

    kappa: float
    n_rings: int


@dataclass(frozen=True)
class ThetaWake:
    """
    Theta-wake impedance model.

    The impedance is

        Z_perp(omega) = W0 * (1/omega - i * pi * delta(omega))

    The kernel integral is handled analytically through Phi^(1).
    """

    W0: float


@dataclass(frozen=True)
class ResistiveWall:
    """
    Resistive-wall impedance model.

    For the vertical Recycler-style case:

        Z_perp(omega) = RW * (1 - i * sign(omega)) / sqrt(|omega|)

    up to the sign convention used in the derivation.

    RW contains geometry, conductivity, circumference, and Yokoya factor.
    """

    RW: float


def phase_factor_matrix(basis: Any) -> np.ndarray:
    """
    Build i^(l-m) matrix in flattened basis.

    Rows carry l, columns carry m.
    """
    l = np.asarray(basis.m).reshape(-1, 1)
    m = np.asarray(basis.m).reshape(1, -1)

    return (1j) ** (l - m)


def parity_matrix(basis: Any) -> np.ndarray:
    """
    Build (-1)^(l+m) matrix in flattened basis.
    """
    l = np.asarray(basis.m).reshape(-1, 1)
    m = np.asarray(basis.m).reshape(1, -1)

    return (-1.0) ** (l + m)


def delta_l0_m0_matrix(basis: Any) -> np.ndarray:
    """
    Matrix that is 1 where l = 0 and m = 0, independent of ring indices.
    """
    l = np.asarray(basis.m).reshape(-1, 1)
    m = np.asarray(basis.m).reshape(1, -1)

    return ((l == 0) & (m == 0)).astype(float)


def build_theta_impedance_matrix(
    basis: Any,
    tau: Array,
    model: ThetaWake,
    scale: ImpedanceScale,
) -> np.ndarray:
    """
    Build the NHT impedance operator Zhat for the theta wake.

    Zero-chromaticity form:

        Zhat_lmab =
            i^(l-m) * kappa/n_r * W0 *
            [ Phi^(1)_lmab * (-1)^(l+m) * (1 - (-1)^(l+m))
              - i*pi*delta_l0*delta_m0 ]

    Notes
    -----
    This assumes the zero-chromatic analytic kernel from kernels.py.
    Chromaticity-dependent sums should be added later as a separate routine.
    """
    phi = build_kernel_matrix(
        basis=basis,
        tau=tau,
        config=KernelConfig(kind="theta"),
    )

    phase = phase_factor_matrix(basis)
    parity = parity_matrix(basis)
    delta00 = delta_l0_m0_matrix(basis)

    symmetry_factor = parity * (1.0 - parity)
    delta_term = -1j * np.pi * delta00

    prefactor = scale.kappa * model.W0 / scale.n_rings

    return phase * prefactor * (phi * symmetry_factor + delta_term)


def build_resistive_wall_impedance_matrix(
    basis: Any,
    tau: Array,
    model: ResistiveWall,
    scale: ImpedanceScale,
) -> np.ndarray:
    """
    Build the NHT impedance operator Zhat for the resistive wall.

    Zero-chromaticity form:

        Zhat_lmab =
            i^(l-m) * kappa/n_r * RW * Phi^(1/2)_lmab
            * [ (1 - i) - (1 + i)(-1)^(l+m) ]

    This follows the convention used in the current NHT/Waker derivation.
    """
    phi = build_kernel_matrix(
        basis=basis,
        tau=tau,
        config=KernelConfig(kind="resistive_wall"),
    )

    phase = phase_factor_matrix(basis)
    parity = parity_matrix(basis)

    rw_factor = (1.0 - 1j) - (1.0 + 1j) * parity

    prefactor = scale.kappa * model.RW / scale.n_rings

    return phase * prefactor * phi * rw_factor


def build_impedance_matrix(
    basis: Any,
    tau: Array,
    model: ThetaWake | ResistiveWall,
    scale: ImpedanceScale,
) -> np.ndarray:
    """
    Dispatch impedance matrix construction.
    """
    if isinstance(model, ThetaWake):
        return build_theta_impedance_matrix(
            basis=basis,
            tau=tau,
            model=model,
            scale=scale,
        )

    if isinstance(model, ResistiveWall):
        return build_resistive_wall_impedance_matrix(
            basis=basis,
            tau=tau,
            model=model,
            scale=scale,
        )

    raise TypeError(f"Unsupported impedance model: {type(model)!r}")
