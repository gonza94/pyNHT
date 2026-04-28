# tests/test_impedance.py
import numpy as np

from pynht.core.basis import HeadTailBasisConfig, build_head_tail_basis
from pynht.core.impedance import (
    ImpedanceScale,
    ThetaWake,
    ResistiveWall,
    build_impedance_matrix,
)


def test_theta_impedance_shape():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(
            m_max=3,
            n_rings=2,
            include_negative_m=False,
        ),
    )

    tau = np.array([1.0, 2.0])

    Zhat = build_impedance_matrix(
        basis=basis,
        tau=tau,
        model=ThetaWake(W0=1.0),
        scale=ImpedanceScale(kappa=0.5, n_rings=basis.n_rings),
    )

    assert Zhat.shape == (basis.size, basis.size)
    assert np.iscomplexobj(Zhat)


def test_resistive_wall_impedance_shape():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(
            m_max=3,
            n_rings=2,
            include_negative_m=False,
        ),
    )

    tau = np.array([1.0, 2.0])

    Zhat = build_impedance_matrix(
        basis=basis,
        tau=tau,
        model=ResistiveWall(RW=1.77083),
        scale=ImpedanceScale(kappa=0.5, n_rings=basis.n_rings),
    )

    assert Zhat.shape == (basis.size, basis.size)
    assert np.iscomplexobj(Zhat)


def test_zero_impedance_scale_gives_zero_matrix():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(
            m_max=3,
            n_rings=2,
            include_negative_m=False,
        ),
    )

    tau = np.array([1.0, 2.0])

    Zhat = build_impedance_matrix(
        basis=basis,
        tau=tau,
        model=ResistiveWall(RW=1.77083),
        scale=ImpedanceScale(kappa=0.0, n_rings=basis.n_rings),
    )

    np.testing.assert_allclose(Zhat, 0.0)


def test_resistive_wall_rigid_mode_coupling_is_nonzero():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(
            m_max=0,
            n_rings=1,
            include_negative_m=False,
        ),
    )

    tau = np.array([1.0])

    Zhat = build_impedance_matrix(
        basis=basis,
        tau=tau,
        model=ResistiveWall(RW=1.0),
        scale=ImpedanceScale(kappa=1.0, n_rings=basis.n_rings),
    )

    assert Zhat[0, 0] != 0.0


def test_impedance_matrix_accepts_default_negative_modes():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(m_max=1, n_rings=1),
    )

    tau = np.array([1.0])

    Zhat = build_impedance_matrix(
        basis=basis,
        tau=tau,
        model=ResistiveWall(RW=1.0),
        scale=ImpedanceScale(kappa=1.0, n_rings=basis.n_rings),
    )

    assert Zhat.shape == (basis.size, basis.size)
    assert np.iscomplexobj(Zhat)


def test_theta_negative_mode_sign_matches_report_convention():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(m_max=1, n_rings=1),
    )

    tau = np.array([1.0])

    Zhat = build_impedance_matrix(
        basis=basis,
        tau=tau,
        model=ThetaWake(W0=1.0),
        scale=ImpedanceScale(kappa=1.0, n_rings=basis.n_rings),
    )

    row = basis.index(0, 0)  # m value -1
    col = basis.index(1, 0)  # m value 0

    np.testing.assert_allclose(Zhat[row, col], -4j / np.pi)
