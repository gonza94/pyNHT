# src/pynht/core/basis.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


ArrayModule = Any
Array = Any

ModeOrdering = Literal["m-major", "ring-major"]


@dataclass(frozen=True)
class HeadTailBasisConfig:
    """
    Configuration for the NHT basis.

    Parameters
    ----------
    m_max:
        Maximum absolute azimuthal head-tail harmonic.
        If include_negative_m=True, modes are -m_max ... +m_max.
        Otherwise, modes are 0 ... m_max.

    n_rings:
        Number of nested airbags / radial rings.

    include_negative_m:
        Whether to explicitly include negative azimuthal harmonics.

    ordering:
        Flattening convention for the combined (m, alpha) index.

        "m-major":
            (m0, alpha0), (m0, alpha1), ..., (m1, alpha0), ...

        "ring-major":
            (m0, alpha0), (m1, alpha0), ..., (m0, alpha1), ...
    """

    m_max: int
    n_rings: int
    include_negative_m: bool = True
    ordering: ModeOrdering = "m-major"

    def __post_init__(self) -> None:
        if self.m_max < 0:
            raise ValueError("m_max must be non-negative.")
        if self.n_rings <= 0:
            raise ValueError("n_rings must be positive.")
        if self.ordering not in {"m-major", "ring-major"}:
            raise ValueError("ordering must be 'm-major' or 'ring-major'.")


@dataclass(frozen=True)
class HeadTailBasis:
    """
    Flattened NHT basis.

    Attributes
    ----------
    m:
        Azimuthal harmonic index for each flattened basis element.

    alpha:
        Radial ring index for each flattened basis element.
        Uses zero-based indexing internally.

    n_modes:
        Number of azimuthal modes.

    n_rings:
        Number of radial rings.

    size:
        Total basis size = n_modes * n_rings.
    """

    m: Array
    alpha: Array
    m_values: Array
    alpha_values: Array
    n_modes: int
    n_rings: int
    size: int
    ordering: ModeOrdering

    def index(self, m_index: int, alpha_index: int) -> int:
        """
        Return flattened index from integer array indices.

        Note
        ----
        m_index is the position inside m_values, not necessarily the value of m.
        alpha_index is zero-based radial index.
        """
        if self.ordering == "m-major":
            return m_index * self.n_rings + alpha_index
        return alpha_index * self.n_modes + m_index


def make_m_values(
    xp: ArrayModule,
    m_max: int,
    include_negative_m: bool = True,
) -> Array:
    """
    Construct azimuthal head-tail harmonic values.

    Examples
    --------
    include_negative_m=True, m_max=2:
        [-2, -1, 0, 1, 2]

    include_negative_m=False, m_max=2:
        [0, 1, 2]
    """
    if include_negative_m:
        return xp.arange(-m_max, m_max + 1, dtype=int)

    return xp.arange(0, m_max + 1, dtype=int)


def make_alpha_values(xp: ArrayModule, n_rings: int) -> Array:
    """
    Construct zero-based radial ring indices.

    Internal convention:
        alpha = 0, 1, ..., n_rings - 1

    Literature often uses:
        alpha = 1, 2, ..., n_rings
    """
    return xp.arange(0, n_rings, dtype=int)


def build_head_tail_basis(
    xp: ArrayModule,
    config: HeadTailBasisConfig,
) -> HeadTailBasis:
    """
    Build flattened NHT basis arrays.

    This does not compute physical ring radii. It only constructs the
    discrete mode/ring indexing used by the matrix elements.

    Parameters
    ----------
    xp:
        Array module, e.g. numpy, jax.numpy, cupy.

    config:
        Basis configuration.

    Returns
    -------
    HeadTailBasis
        Flattened basis object.
    """
    m_values = make_m_values(
        xp=xp,
        m_max=config.m_max,
        include_negative_m=config.include_negative_m,
    )

    alpha_values = make_alpha_values(
        xp=xp,
        n_rings=config.n_rings,
    )

    if config.ordering == "m-major":
        mm, aa = xp.meshgrid(m_values, alpha_values, indexing="ij")
    else:
        aa, mm = xp.meshgrid(alpha_values, m_values, indexing="ij")

    m = mm.reshape(-1)
    alpha = aa.reshape(-1)

    n_modes = int(m_values.shape[0])
    n_rings = int(alpha_values.shape[0])
    size = int(m.shape[0])

    return HeadTailBasis(
        m=m,
        alpha=alpha,
        m_values=m_values,
        alpha_values=alpha_values,
        n_modes=n_modes,
        n_rings=n_rings,
        size=size,
        ordering=config.ordering,
    )


def pair_indices(xp: ArrayModule, basis: HeadTailBasis) -> tuple[Array, Array, Array, Array]:
    """
    Build pairwise index arrays for matrix assembly.

    Returns
    -------
    l, m, alpha, beta:
        Arrays with shape (basis.size, basis.size)

    These correspond to matrix element labels:

        M_{l m alpha beta}

    where rows carry (l, alpha) and columns carry (m, beta).
    """
    row_m = basis.m.reshape(-1, 1)
    col_m = basis.m.reshape(1, -1)

    row_alpha = basis.alpha.reshape(-1, 1)
    col_alpha = basis.alpha.reshape(1, -1)

    l = xp.broadcast_to(row_m, (basis.size, basis.size))
    m = xp.broadcast_to(col_m, (basis.size, basis.size))
    alpha = xp.broadcast_to(row_alpha, (basis.size, basis.size))
    beta = xp.broadcast_to(col_alpha, (basis.size, basis.size))

    return l, m, alpha, beta


def diagonal_synchrotron_matrix(
    xp: ArrayModule,
    basis: HeadTailBasis,
    dtype: Any = complex,
) -> Array:
    """
    Construct the diagonal synchrotron matrix S.

    In Burov's NHT convention:

        S_{l m alpha beta} = l delta_lm delta_alpha_beta

    Since the basis is flattened, this becomes simply diag(l).

    Returns
    -------
    S:
        Complex matrix with shape (basis.size, basis.size).
    """
    return xp.diag(basis.m.astype(dtype))


def validate_basis(basis: HeadTailBasis) -> None:
    """
    Basic consistency checks.

    Useful in tests and debugging. Avoid calling this inside JIT-compiled code.
    """
    if basis.size != basis.n_modes * basis.n_rings:
        raise ValueError("basis.size is inconsistent with n_modes * n_rings.")

    if basis.m.shape[0] != basis.size:
        raise ValueError("basis.m has incorrect shape.")

    if basis.alpha.shape[0] != basis.size:
        raise ValueError("basis.alpha has incorrect shape.")