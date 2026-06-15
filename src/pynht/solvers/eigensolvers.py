from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pynht.core.feedback import FlatFeedback
from pynht.core.impedance import ImpedanceScale
from pynht.core.matrix import FeedbackModel, ImpedanceModel, build_nht_matrix


Array = Any


@dataclass(frozen=True)
class EigenSolution:
    """
    Eigenvalues and optional right eigenvectors of a flattened NHT operator.

    Convention
    ----------
    The solved problem is

        M v = q v

    where M is the already assembled NHT operator from core.matrix and q is
    the coherent tune shift normalized by Q_s.

    Eigenvalues are returned in NumPy/LAPACK order. This module deliberately
    does not sort, track, classify, or select modes; those are diagnostics and
    post-processing steps.
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray | None = None


@dataclass(frozen=True)
class EigenScanResult:
    """
    Eigenvalue scan over the impedance strength kappa.

    eigenvalues[i] corresponds to kappas[i]. Modes are not sorted or tracked
    between scan points.
    """

    kappas: np.ndarray
    eigenvalues: np.ndarray


@dataclass(frozen=True)
class EigenGainScanResult:
    """
    Eigenvalue scan over complex feedback gain.

    eigenvalues[i] corresponds to gains[i]. Modes are not sorted or tracked
    between scan points.
    """

    gains: np.ndarray
    eigenvalues: np.ndarray


def flatten_operator_tensor(tensor: Array) -> np.ndarray:
    """
    Flatten a four-index NHT tensor into the matrix used for eigensolving.

    This mirrors the Mathematica operation:

        Flatten[tensor, {{1, 2}, {3, 4}}]

    for a tensor indexed as

        tensor[l_index, alpha_index, m_index, beta_index].

    The resulting matrix has rows flattened as (l, alpha) and columns
    flattened as (m, beta), matching the m-major basis convention used in
    core.basis.
    """
    tensor = np.asarray(tensor)

    if tensor.ndim != 4:
        raise ValueError("tensor must have shape (n_l, n_alpha, n_m, n_beta).")

    n_l, n_alpha, n_m, n_beta = tensor.shape
    return tensor.reshape(n_l * n_alpha, n_m * n_beta)


def validate_square_matrix(matrix: Array) -> np.ndarray:
    """
    Convert to an array and validate that it is a square 2D operator.
    """
    matrix = np.asarray(matrix, dtype=complex)

    if matrix.ndim != 2:
        raise ValueError("matrix must be 2D.")

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")

    return matrix


def solve_eigenvalues(matrix: Array) -> np.ndarray:
    """
    Compute eigenvalues of an assembled NHT matrix.

    This is the Python analogue of Mathematica's Eigenvalues[flattensor].
    No sorting is applied.
    """
    matrix = validate_square_matrix(matrix)
    return np.linalg.eigvals(matrix)


def solve_eigensystem(matrix: Array, *, vectors: bool = True) -> EigenSolution:
    """
    Compute eigenvalues and, optionally, right eigenvectors.

    This is the Python analogue of Mathematica's Eigenvalues and Eigenvectors
    calls on the flattened tensor.
    """
    matrix = validate_square_matrix(matrix)

    if vectors:
        eigenvalues, eigenvectors = np.linalg.eig(matrix)
        return EigenSolution(
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
        )

    return EigenSolution(
        eigenvalues=np.linalg.eigvals(matrix),
        eigenvectors=None,
    )


def scan_eigenvalues_over_kappa(
    basis: Any,
    *,
    tau: Array,
    impedance_model: ImpedanceModel,
    kappas: Array,
    feedback_model: FeedbackModel | None = None,
) -> EigenScanResult:
    """
    Compute eigenvalues while scanning the NHT impedance scale kappa.

    This translates the Mathematica pattern:

        ParallelTable[
            Eigenvalues[Flatten[Table[olm...[kappa_i]], {{1,2},{3,4}}]],
            {kappa_i, kappas}
        ]

    In Python the flattened matrix is built by core.matrix for each kappa:

        M(kappa_i) = S - i Zhat(kappa_i) - i Fhat

    If feedback_model is provided, the same fixed feedback operator is included
    at every kappa value. No mode sorting or tracking is performed across scan
    points.
    """
    kappas = np.asarray(kappas, dtype=float)

    if kappas.ndim != 1:
        raise ValueError("kappas must be a 1D array.")

    eigenvalues = np.empty((kappas.shape[0], basis.size), dtype=complex)

    for i, kappa in enumerate(kappas):
        matrix = build_nht_matrix(
            basis,
            tau=tau,
            impedance_model=impedance_model,
            scale=ImpedanceScale(kappa=float(kappa), n_rings=basis.n_rings),
            feedback_model=feedback_model,
        )
        eigenvalues[i] = solve_eigenvalues(matrix)

    return EigenScanResult(
        kappas=kappas,
        eigenvalues=eigenvalues,
    )


def scan_eigenvalues_over_gain(
    basis: Any,
    *,
    gains: Array,
    chromatic_phase: Array | None = None,
    tau: Array | None = None,
    impedance_model: ImpedanceModel | None = None,
    scale: ImpedanceScale | None = None,
) -> EigenGainScanResult:
    """
    Compute eigenvalues while scanning the flat-feedback gain g.

    The gain values are complex. For each scan point, the assembled operator is

        M(g_i) = S - i Zhat - i g_i F

    with F built from the supplied chromatic_phase. If no impedance model is
    supplied, this scans a damper-only operator. No mode sorting or tracking is
    performed across scan points.
    """
    gains = np.asarray(gains, dtype=complex)

    if gains.ndim != 1:
        raise ValueError("gains must be a 1D array.")

    eigenvalues = np.empty((gains.shape[0], basis.size), dtype=complex)

    for i, gain in enumerate(gains):
        matrix = build_nht_matrix(
            basis,
            tau=tau,
            impedance_model=impedance_model,
            scale=scale,
            feedback_model=FlatFeedback(
                gain=complex(gain),
                chromatic_phase=chromatic_phase,
            ),
        )
        eigenvalues[i] = solve_eigenvalues(matrix)

    return EigenGainScanResult(
        gains=gains,
        eigenvalues=eigenvalues,
    )
