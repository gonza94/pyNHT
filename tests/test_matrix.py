import numpy as np
import pytest

from pynht.core.basis import (
    HeadTailBasisConfig,
    build_head_tail_basis,
    diagonal_synchrotron_matrix,
)
from pynht.core.impedance import ImpedanceScale, ResistiveWall, ThetaWake
from pynht.core.matrix import build_nht_matrix, build_nht_matrix_parts
from pynht.core.rings import NestedAirbagRings
from pynht.solvers.eigensolvers import solve_eigenvalues


def test_no_wake_matrix_equals_synchrotron_operator():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=2, n_rings=2))

    M = build_nht_matrix(basis)
    S = diagonal_synchrotron_matrix(np, basis)

    np.testing.assert_allclose(M, S)


def test_zero_intensity_matrix_equals_synchrotron_operator():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=1, n_rings=2))
    tau = np.array([1.0, 2.0])

    M = build_nht_matrix(
        basis,
        tau=tau,
        impedance_model=ResistiveWall(RW=1.0),
        scale=ImpedanceScale(kappa=0.0, n_rings=basis.n_rings),
    )
    S = diagonal_synchrotron_matrix(np, basis)

    np.testing.assert_allclose(M, S)


def test_nht_matrix_uses_s_minus_i_zhat_convention():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(m_max=1, n_rings=1),
    )
    tau = np.array([1.0])

    parts = build_nht_matrix_parts(
        basis,
        tau=tau,
        impedance_model=ResistiveWall(RW=1.0),
        scale=ImpedanceScale(kappa=0.5, n_rings=basis.n_rings),
    )

    np.testing.assert_allclose(
        parts.operator,
        parts.synchrotron - 1j * parts.impedance,
    )


def test_impedance_model_requires_tau_and_scale():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=1, n_rings=1))

    with pytest.raises(ValueError, match="tau is required"):
        build_nht_matrix(
            basis,
            impedance_model=ResistiveWall(RW=1.0),
            scale=ImpedanceScale(kappa=1.0, n_rings=basis.n_rings),
        )

    with pytest.raises(ValueError, match="scale is required"):
        build_nht_matrix(
            basis,
            tau=np.array([1.0]),
            impedance_model=ResistiveWall(RW=1.0),
        )


@pytest.mark.parametrize("impedance_model", [ThetaWake(W0=1.0), ResistiveWall(RW=1.0)])
def test_multiring_nht_matrix_is_finite_and_solvable(impedance_model):
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=10, n_rings=5))
    rings = NestedAirbagRings.gaussian(5, sigma_z=1.0, c=1.0)

    matrix = build_nht_matrix(
        basis,
        tau=rings.tau,
        impedance_model=impedance_model,
        scale=ImpedanceScale(kappa=1.0, n_rings=basis.n_rings),
    )

    assert np.isfinite(matrix).all()
    eigenvalues = solve_eigenvalues(matrix)
    assert np.isfinite(eigenvalues).all()
