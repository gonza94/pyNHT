import numpy as np
import pytest
from scipy.special import jv

from pynht.core.basis import HeadTailBasisConfig, build_head_tail_basis
from pynht.core.feedback import (
    FlatFeedback,
    build_feedback_matrix,
    feedback_response_matrix,
)
from pynht.core.matrix import build_nht_matrix, build_nht_matrix_parts


def test_zero_chromatic_feedback_couples_only_rigid_mode_block():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=1, n_rings=2))

    response = feedback_response_matrix(basis)

    expected = np.zeros((basis.size, basis.size), dtype=complex)
    rigid = np.asarray(basis.m) == 0
    expected[np.ix_(rigid, rigid)] = 1.0 / basis.n_rings

    np.testing.assert_allclose(response, expected)


def test_feedback_matrix_preserves_complex_gain():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=0, n_rings=2))
    gain = 2.0 + 3.0j

    feedback = build_feedback_matrix(basis, FlatFeedback(gain=gain))

    np.testing.assert_allclose(
        feedback,
        np.full((basis.size, basis.size), gain / basis.n_rings),
    )
    assert np.iscomplexobj(feedback)


def test_nht_matrix_applies_minus_i_feedback_convention():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=0, n_rings=2))
    gain = 2.0 + 3.0j

    parts = build_nht_matrix_parts(
        basis,
        feedback_model=FlatFeedback(gain=gain),
    )

    np.testing.assert_allclose(
        parts.operator,
        parts.synchrotron - 1j * parts.feedback,
    )
    np.testing.assert_allclose(
        parts.operator,
        np.full((basis.size, basis.size), -1j * gain / basis.n_rings),
    )


def test_feedback_response_matches_notebook_bessel_phase_factor():
    basis = build_head_tail_basis(
        np,
        HeadTailBasisConfig(m_max=1, n_rings=1),
    )
    chromatic_phase = np.array([0.7])

    response = feedback_response_matrix(
        basis,
        chromatic_phase=chromatic_phase,
    )

    row = basis.index(0, 0)  # m value -1
    col = basis.index(2, 0)  # m value +1
    expected = (1j) ** (1 - (-1)) * jv(-1, 0.7) * jv(1, 0.7)

    np.testing.assert_allclose(response[row, col], expected)


def test_feedback_validates_chromatic_phase_shape():
    basis = build_head_tail_basis(np, HeadTailBasisConfig(m_max=1, n_rings=2))

    with pytest.raises(ValueError, match="chromatic_phase length"):
        build_nht_matrix(
            basis,
            feedback_model=FlatFeedback(
                gain=1.0,
                chromatic_phase=np.array([0.0]),
            ),
        )
