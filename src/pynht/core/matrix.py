from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pynht.core.basis import diagonal_synchrotron_matrix
from pynht.core.impedance import (
    ImpedanceScale,
    ResistiveWall,
    ThetaWake,
    build_impedance_matrix,
)


Array = Any
ImpedanceModel = ThetaWake | ResistiveWall


@dataclass(frozen=True)
class NHTMatrixParts:
    """
    Components of the zero-chromaticity NHT operator.

    Convention
    ----------
    The assembled eigenvalue problem is

        q X = M X
        M = S - i Zhat

    where q is the coherent tune shift normalized by Q_s, S is the diagonal
    synchrotron sideband matrix with entries l, and Zhat is the scaled
    impedance operator built in impedance.py.

    This module only assembles differentiable physics matrices. It does not
    sort eigenvalues, select unstable modes, classify stability, or track
    modes across scans.
    """

    synchrotron: np.ndarray
    impedance: np.ndarray
    operator: np.ndarray


def build_synchrotron_operator(basis: Any) -> np.ndarray:
    """
    Build the diagonal no-wake synchrotron operator S.

    S_lmab = l delta_lm delta_ab in the flattened basis.
    """
    return np.asarray(diagonal_synchrotron_matrix(np, basis, dtype=complex))


def build_nht_matrix(
    basis: Any,
    *,
    tau: Array | None = None,
    impedance_model: ImpedanceModel | None = None,
    scale: ImpedanceScale | None = None,
) -> np.ndarray:
    """
    Assemble the zero-chromaticity single-bunch NHT operator.

    Convention
    ----------
    This follows the report-notebook sign convention:

        q X = (S - i Zhat) X

    A missing impedance model means the no-wake limit, so M = S. A zero
    intensity scale, represented by scale.kappa = 0, also gives M = S.

    Parameters
    ----------
    basis:
        HeadTailBasis from basis.py.

    tau:
        Ring radii in time units. Required when impedance_model is provided.

    impedance_model:
        Wake/impedance model. If None, return the no-wake operator.

    scale:
        Impedance scaling parameters. Required when impedance_model is
        provided.
    """
    parts = build_nht_matrix_parts(
        basis,
        tau=tau,
        impedance_model=impedance_model,
        scale=scale,
    )
    return parts.operator


def build_nht_matrix_parts(
    basis: Any,
    *,
    tau: Array | None = None,
    impedance_model: ImpedanceModel | None = None,
    scale: ImpedanceScale | None = None,
) -> NHTMatrixParts:
    """
    Assemble and return S, Zhat, and M = S - i Zhat.
    """
    S = build_synchrotron_operator(basis)

    if impedance_model is None:
        Zhat = np.zeros_like(S, dtype=complex)
        return NHTMatrixParts(
            synchrotron=S,
            impedance=Zhat,
            operator=S.copy(),
        )

    if tau is None:
        raise ValueError("tau is required when impedance_model is provided.")

    if scale is None:
        raise ValueError("scale is required when impedance_model is provided.")

    Zhat = build_impedance_matrix(
        basis=basis,
        tau=tau,
        model=impedance_model,
        scale=scale,
    )

    return NHTMatrixParts(
        synchrotron=S,
        impedance=Zhat,
        operator=S - 1j * Zhat,
    )
