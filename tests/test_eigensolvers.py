import numpy as np
import pytest

from pynht.core.basis import HeadTailBasisConfig, build_head_tail_basis
from pynht.core.feedback import FlatFeedback
from pynht.core.impedance import ResistiveWall
from pynht.core.matrix import build_nht_matrix
from pynht.solvers.eigensolvers import (
    flatten_operator_tensor,
    scan_eigenvalues_over_gain,
    scan_eigenvalues_over_kappa,
    solve_eigensystem,
    solve_eigenvalues,
)


def test_flatten_operator_tensor_matches_mathematica_grouping():
    tensor = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)

    matrix = flatten_operator_tensor(tensor)

    assert matrix.shape == (2 * 3, 4 * 5)
    assert matrix[1 * 3 + 2, 3 * 5 + 4] == tensor[1, 2, 3, 4]


def test_flatten_operator_tensor_requires_four_indices():
    with pytest.raises(ValueError, match="tensor must have shape"):
        flatten_operator_tensor(np.zeros((2, 2)))


def test_solve_eigensystem_dimensions_match_matrix_size():
    matrix = np.array([[1.0, 2.0], [0.0, 3.0]], dtype=complex)

    solution = solve_eigensystem(matrix)

    assert solution.eigenvalues.shape == (2,)
    assert solution.eigenvectors.shape == (2, 2)


def test_solve_eigenvalues_no_wake_gives_head_tail_sidebands():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=1, n_rings=2))
    matrix = build_nht_matrix(basis)

    eigenvalues = solve_eigenvalues(matrix)

    np.testing.assert_allclose(
        np.sort(eigenvalues.real),
        np.sort(np.asarray(basis.m, dtype=float)),
    )
    np.testing.assert_allclose(eigenvalues.imag, 0.0)


def test_scan_eigenvalues_over_kappa_shape_and_zero_first_point():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(
            m_max=1,
            n_rings=1,
            include_negative_m=False,
        ),
    )
    tau = np.array([1.0])
    kappas = np.array([0.0, 1.0e-6, 2.0e-6])

    scan = scan_eigenvalues_over_kappa(
        basis,
        tau=tau,
        impedance_model=ResistiveWall(RW=1.0),
        kappas=kappas,
    )

    assert scan.kappas.shape == (3,)
    assert scan.eigenvalues.shape == (3, basis.size)
    np.testing.assert_allclose(
        np.sort(scan.eigenvalues[0].real),
        np.sort(np.asarray(basis.m, dtype=float)),
    )
    np.testing.assert_allclose(scan.eigenvalues[0].imag, 0.0)


def test_scan_eigenvalues_over_kappa_accepts_fixed_complex_feedback():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(m_max=0, n_rings=1),
    )
    kappas = np.array([0.0])

    scan = scan_eigenvalues_over_kappa(
        basis,
        tau=np.array([1.0]),
        impedance_model=ResistiveWall(RW=1.0),
        kappas=kappas,
        feedback_model=FlatFeedback(gain=2.0 + 3.0j),
    )

    np.testing.assert_allclose(scan.eigenvalues[0], [3.0 - 2.0j])


def test_scan_eigenvalues_over_kappa_requires_1d_kappas():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=1, n_rings=1))

    with pytest.raises(ValueError, match="kappas must be a 1D array"):
        scan_eigenvalues_over_kappa(
            basis,
            tau=np.array([1.0]),
            impedance_model=ResistiveWall(RW=1.0),
            kappas=np.zeros((2, 2)),
        )


def test_scan_eigenvalues_over_gain_preserves_complex_gain_values():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(m_max=0, n_rings=1),
    )
    gains = np.array([0.0 + 0.0j, 2.0 + 3.0j])

    scan = scan_eigenvalues_over_gain(
        basis,
        gains=gains,
    )

    np.testing.assert_allclose(scan.gains, gains)
    assert scan.eigenvalues.shape == (2, basis.size)
    np.testing.assert_allclose(scan.eigenvalues[:, 0], [0.0, 3.0 - 2.0j])


def test_scan_eigenvalues_over_gain_requires_1d_gains():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=1, n_rings=1))

    with pytest.raises(ValueError, match="gains must be a 1D array"):
        scan_eigenvalues_over_gain(
            basis,
            gains=np.zeros((2, 2)),
        )
