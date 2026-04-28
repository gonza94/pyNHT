# tests/test_basis.py
import numpy as np

from pynht.core.basis import (
    HeadTailBasisConfig,
    build_head_tail_basis,
    diagonal_synchrotron_matrix,
    pair_indices,
)


def test_basis_size_with_negative_modes():
    cfg = HeadTailBasisConfig(m_max=2, n_rings=3, include_negative_m=True)
    basis = build_head_tail_basis(np, cfg)

    assert basis.n_modes == 5
    assert basis.n_rings == 3
    assert basis.size == 15


def test_basis_size_without_negative_modes():
    cfg = HeadTailBasisConfig(m_max=2, n_rings=3, include_negative_m=False)
    basis = build_head_tail_basis(np, cfg)

    assert basis.n_modes == 3
    assert basis.n_rings == 3
    assert basis.size == 9


def test_m_major_ordering():
    cfg = HeadTailBasisConfig(
        m_max=1,
        n_rings=2,
        include_negative_m=True,
        ordering="m-major",
    )
    basis = build_head_tail_basis(np, cfg)

    assert basis.m.tolist() == [-1, -1, 0, 0, 1, 1]
    assert basis.alpha.tolist() == [0, 1, 0, 1, 0, 1]


def test_pair_indices_shape():
    cfg = HeadTailBasisConfig(m_max=1, n_rings=2)
    basis = build_head_tail_basis(np, cfg)

    l, m, alpha, beta = pair_indices(np, basis)

    assert l.shape == (basis.size, basis.size)
    assert m.shape == (basis.size, basis.size)
    assert alpha.shape == (basis.size, basis.size)
    assert beta.shape == (basis.size, basis.size)


def test_synchrotron_matrix_diagonal():
    cfg = HeadTailBasisConfig(m_max=1, n_rings=2)
    basis = build_head_tail_basis(np, cfg)

    S = diagonal_synchrotron_matrix(np, basis)

    assert S.shape == (basis.size, basis.size)
    np.testing.assert_allclose(np.diag(S), basis.m)