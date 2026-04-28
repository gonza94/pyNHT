import numpy as np
import pytest

from pynht.core.basis import HeadTailBasisConfig, build_head_tail_basis
from pynht.core.impedance import ImpedanceScale, ThetaWake
from pynht.core.matrix import build_nht_matrix
from pynht.core.rings import SPEED_OF_LIGHT, NestedAirbagRings


class UnitUniformRadialDistribution:
    def ppf(self, p):
        return np.asarray(p)

    def cdf(self, x):
        return np.clip(x, 0.0, 1.0)

    def pdf(self, x):
        return 1.0 if 0.0 <= x <= 1.0 else 0.0


def test_gaussian_one_airbag_radius_matches_chi2_mean():
    rings = NestedAirbagRings.gaussian(1)

    np.testing.assert_allclose(rings.radii, [np.sqrt(np.pi / 2.0)])
    assert rings.boundaries[0] == 0.0
    assert np.isinf(rings.boundaries[-1])


def test_gaussian_five_airbag_radii_match_mathematica_reference():
    rings = NestedAirbagRings.gaussian(5)

    expected = np.array(
        [
            0.43538189673541006,
            0.8429158590266517,
            1.179008597267786,
            1.558975477624918,
            2.2502888559227348,
        ]
    )

    np.testing.assert_allclose(rings.radii, expected)


def test_gaussian_rings_convert_to_z_and_tau_radii():
    sigma_z = 8.0
    c = 2.0

    rings = NestedAirbagRings.gaussian(3, sigma_z=sigma_z, c=c)

    np.testing.assert_allclose(rings.z_radii, sigma_z * rings.radii)
    np.testing.assert_allclose(rings.tau, rings.z_radii / c)


def test_from_distribution_supports_custom_radial_distribution():
    rings = NestedAirbagRings.from_distribution(
        n_rings=4,
        distribution=UnitUniformRadialDistribution(),
        distribution_name="unit_uniform",
    )

    np.testing.assert_allclose(rings.boundaries, [0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(rings.radii, [0.125, 0.375, 0.625, 0.875])
    assert rings.distribution_name == "unit_uniform"


def test_gaussian_tau_can_feed_nht_matrix():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=1, n_rings=1))
    rings = NestedAirbagRings.gaussian(1, sigma_z=1.0, c=SPEED_OF_LIGHT)

    matrix = build_nht_matrix(
        basis,
        tau=rings.tau,
        impedance_model=ThetaWake(W0=1.0),
        scale=ImpedanceScale(kappa=0.0, n_rings=basis.n_rings),
    )

    assert matrix.shape == (basis.size, basis.size)


def test_ring_builder_validates_inputs():
    with pytest.raises(ValueError, match="n_rings must be positive"):
        NestedAirbagRings.gaussian(0)

    with pytest.raises(ValueError, match="sigma_z must be positive"):
        NestedAirbagRings.gaussian(1, sigma_z=0.0)

    with pytest.raises(ValueError, match="c must be positive"):
        NestedAirbagRings.gaussian(1, c=0.0)
