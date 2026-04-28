# tests/test_kernels.py
import numpy as np
from scipy.special import gamma

from pynht.core.basis import HeadTailBasisConfig, build_head_tail_basis
from pynht.core.kernels import (
    KernelConfig,
    build_kernel_matrix,
    phi_theta_scalar,
    phi_resistive_wall_scalar,
    signed_kernel_scalar,
)


def test_theta_equal_radius_same_order():
    val = phi_theta_scalar(1, 1, 2.0, 2.0)
    assert np.isclose(val, 0.5)


def test_theta_zero_zero_returns_zero():
    val = phi_theta_scalar(0, 0, 1.0, 1.0)
    assert val == 0.0


def test_theta_off_radius_matches_mathematica_regularized_hypergeometric():
    val = phi_theta_scalar(3, 4, 1.0, 2.0)

    np.testing.assert_allclose(val, 0.0345173819318)


def test_theta_off_radius_reciprocal_gamma_pole_gives_zero_not_nan():
    val = phi_theta_scalar(10, 6, 1.0, 2.0)

    assert np.isfinite(val)
    np.testing.assert_allclose(val, 0.0)


def test_resistive_wall_zero_zero_equal_radius_is_finite():
    val = phi_resistive_wall_scalar(0, 0, 1.0, 1.0)

    expected = (
        np.sqrt(2.0 / np.pi)
        * gamma(5.0 / 4.0)
        * gamma(1.0 / 4.0)
        / (gamma(3.0 / 4.0) * gamma(3.0 / 4.0))
    )

    np.testing.assert_allclose(val, expected)


def test_resistive_wall_off_radius_matches_mathematica_regularized_hypergeometric():
    val = phi_resistive_wall_scalar(3, 4, 1.0, 2.0)

    np.testing.assert_allclose(val, 0.0118855479820)


def test_signed_theta_kernel_uses_report_bessel_symmetry():
    positive = signed_kernel_scalar("theta", 1, 2, 1.0, 1.0)
    negative = signed_kernel_scalar("theta", -1, 2, 1.0, 1.0)

    np.testing.assert_allclose(negative, -positive)


def test_signed_resistive_wall_kernel_uses_report_bessel_symmetry():
    positive = signed_kernel_scalar("resistive_wall", 1, 2, 1.0, 1.0)
    negative = signed_kernel_scalar("resistive_wall", -1, 2, 1.0, 1.0)

    np.testing.assert_allclose(negative, -positive)


def test_build_kernel_matrix_accepts_default_negative_modes():
    cfg = HeadTailBasisConfig(m_max=1, n_rings=2)
    basis = build_head_tail_basis(np, cfg)

    tau = np.array([1.0, 2.0])

    phi = build_kernel_matrix(
        basis=basis,
        tau=tau,
        config=KernelConfig(kind="theta"),
    )

    assert phi.shape == (basis.size, basis.size)


def test_build_theta_overlap_matrix_shape():
    cfg = HeadTailBasisConfig(
        m_max=3,
        n_rings=2,
        include_negative_m=False,
    )
    basis = build_head_tail_basis(np, cfg)

    tau = np.array([1.0, 2.0])

    phi = build_kernel_matrix(
        basis=basis,
        tau=tau,
        config=KernelConfig(kind="theta"),
    )

    assert phi.shape == (basis.size, basis.size)


def test_build_resistive_wall_overlap_matrix_shape():
    cfg = HeadTailBasisConfig(
        m_max=3,
        n_rings=2,
        include_negative_m=False,
    )
    basis = build_head_tail_basis(np, cfg)

    tau = np.array([1.0, 2.0])

    phi = build_kernel_matrix(
        basis=basis,
        tau=tau,
        config=KernelConfig(kind="resistive_wall"),
    )

    assert phi.shape == (basis.size, basis.size)
