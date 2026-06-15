from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import jv


Array = Any


@dataclass(frozen=True)
class FlatFeedback:
    """
    Flat transverse damper / feedback model.

    Convention
    ----------
    This follows the Mathematica damper term

        M_lmab = ... - i g F_lmab

    with

        F_lmab = i^(m-l) / n_r * J_l(chi_a) J_m(chi_b)

    where g is the complex feedback gain, n_r is the number of radial rings,
    and chi_a is the chromatic phase on ring a. If chromatic_phase is omitted,
    chi_a = 0 for every ring, so only the rigid l = m = 0 block is coupled.

    The gain is intentionally complex. Real and imaginary gain scans are
    diagnostics/post-processing choices, not a restriction of the core term.
    """

    gain: complex
    chromatic_phase: Array | None = None


def validate_chromatic_phase(
    basis: Any,
    chromatic_phase: Array | None,
) -> np.ndarray:
    """
    Return validated ring chromatic phases.

    A missing phase vector means zero chromaticity in the damper response.
    """
    if chromatic_phase is None:
        return np.zeros(basis.n_rings, dtype=float)

    phase = np.asarray(chromatic_phase, dtype=float)

    if phase.ndim != 1:
        raise ValueError("chromatic_phase must be a 1D array.")

    if phase.shape[0] != basis.n_rings:
        raise ValueError("chromatic_phase length must match basis.n_rings.")

    if not np.isfinite(phase).all():
        raise ValueError("chromatic_phase values must be finite.")

    return phase


def feedback_response_matrix(
    basis: Any,
    *,
    chromatic_phase: Array | None = None,
) -> np.ndarray:
    """
    Build the dimensionless flat-feedback response F_lmab.

    The matrix is flattened in the same basis convention as the NHT operator.
    Rows carry (l, alpha), columns carry (m, beta).
    """
    phase = validate_chromatic_phase(basis, chromatic_phase)

    l = np.asarray(basis.m).reshape(-1, 1)
    m = np.asarray(basis.m).reshape(1, -1)

    alpha = np.asarray(basis.alpha).reshape(-1, 1)
    beta = np.asarray(basis.alpha).reshape(1, -1)

    phase_factor = (1j) ** (m - l)
    row_bessel = jv(l, phase[alpha])
    col_bessel = jv(m, phase[beta])

    return phase_factor * row_bessel * col_bessel / basis.n_rings


def build_feedback_matrix(
    basis: Any,
    model: FlatFeedback,
) -> np.ndarray:
    """
    Build the gain-scaled feedback operator g F_lmab.

    Matrix assembly applies the notebook convention as ``-i * feedback``.
    """
    response = feedback_response_matrix(
        basis,
        chromatic_phase=model.chromatic_phase,
    )

    return complex(model.gain) * response
