# Copyright 2020 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multiplicative Jastrow factors."""

import enum
import math
import operator
from typing import Any, Callable, Iterable, Mapping, Union, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ferminet import network_blocks

ParamTree = Union[jnp.ndarray, Iterable['ParamTree'], Mapping[Any, 'ParamTree']]


class JastrowType(enum.Enum):
  """Available multiplicative Jastrow factors."""

  # Declares a fixed set of choices for members of JastrowType. enum.auto() automatically assigned an index.
  NONE = enum.auto()
  SIMPLE_EE = enum.auto()
  BILAYER = enum.auto()
  RYTOVA_KELDYSH = enum.auto()


def safe_norm(ee: jnp.ndarray):
  n = ee.shape[0]
  return (
      jnp.linalg.norm(ee + jnp.eye(n)[..., None], axis=-1) * (1.0 - jnp.eye(n))
  )[
      ..., None
  ]  # extra dim for consistency with previous code versions


def safe_sq_dist(ee: jnp.ndarray) -> jnp.ndarray:
  """Returns squared Euclidean pair distances with exact zero diagonal."""
  n = ee.shape[0]
  eye = jnp.eye(n, dtype=ee.dtype)
  return jnp.sum(ee**2, axis=-1) * (1.0 - eye)


def make_periodic_r_ee_sq(lattice: jnp.ndarray):
  """Returns a function mapping displacements to squared periodic distances.

  Computes ``(1 / (2*pi)^2) * (cos_term + sin_term) * (1 - eye)`` with no
  ``sqrt``, so it is C^inf smooth everywhere including at ``r = 0`` and across
  periodic cell boundaries.

  Args:
      lattice: Matrix whose columns are the simulation lattice vectors of the
        system, shape ``(ndim, ndim)``.

  Returns:
      Function mapping displacement vectors ``ee`` of shape ``(n, n, ndim)`` to
      squared periodic distances of shape ``(n, n)``.
  """
  lattice = jnp.asarray(lattice)
  reciprocal_vecs = jnp.linalg.inv(lattice)
  lattice_metric = lattice.T @ lattice

  def apply(ee: jnp.ndarray) -> jnp.ndarray:
    s_ee = jnp.einsum('il,jkl->jki', reciprocal_vecs, ee)
    n = ee.shape[0]
    a = 1.0 - jnp.cos(2.0 * jnp.pi * s_ee)
    b = jnp.sin(2.0 * jnp.pi * s_ee)
    cos_term = jnp.einsum('...m,mn,...n->...', a, lattice_metric, a)
    sin_term = jnp.einsum('...m,mn,...n->...', b, lattice_metric, b)
    eye = jnp.eye(n, dtype=cos_term.dtype)
    return (1.0 / (2.0 * jnp.pi) ** 2) * (cos_term + sin_term) * (1.0 - eye)

  return apply


def make_periodic_r_ee(lattice: jnp.ndarray):
  """Util function for transforming r_ee into the periodic version.

  Some of this could be refactored with ferminet.pbc.feature_layer

  Args:
      lattice: Matrix whose columns are the primitive lattice vectors of the
        system, shape (ndim, ndim).

  Returns:
      Function mapping electron-electron displacement vectors (ee) to periodic
      distances of shape (..., 1).
  """

  # Calculate reciprocal vectors, factor 2pi omitted
  lattice = jnp.asarray(lattice)
  reciprocal_vecs = jnp.linalg.inv(lattice)
  lattice_metric = lattice.T @ lattice

  def apply(ee: jnp.ndarray):
    s_ee = jnp.einsum('il,jkl->jki', reciprocal_vecs, ee)

    n = ee.shape[0]
    a = 1 - jnp.cos(2 * jnp.pi * s_ee)
    b = jnp.sin(2 * jnp.pi * s_ee)
    cos_term = jnp.einsum('...m,mn,...n->...', a, lattice_metric, a)
    sin_term = jnp.einsum('...m,mn,...n->...', b, lattice_metric, b)
    eye = jnp.eye(n, dtype=cos_term.dtype)
    r_sq = cos_term + sin_term
    periodic_r_ee = (
        (1.0 / (2 * jnp.pi))
        * jnp.sqrt(jnp.maximum(r_sq, 1e-24) + eye)
        * (1.0 - eye)
    )
    return periodic_r_ee[..., None]

  return apply


def _jastrow_ee(
    r_ee: jnp.ndarray,
    params: ParamTree,
    nspins: tuple[int, int],
    ndim: int,
    jastrow_fun: Callable[[jnp.ndarray, float, jnp.ndarray], jnp.ndarray],
) -> jnp.ndarray:
  """Jastrow factor for electron-electron cusps."""
  r_ees = [
      jnp.split(r, nspins[0:1], axis=1)
      for r in jnp.split(r_ee, nspins[0:1], axis=0)
  ]
  r_ees_parallel = jnp.concatenate([
      r_ees[0][0][jnp.triu_indices(nspins[0], k=1)],
      r_ees[1][1][jnp.triu_indices(nspins[1], k=1)],
  ])

  if r_ees_parallel.shape[0] > 0:
    jastrow_ee_par = jnp.sum(
        jastrow_fun(r_ees_parallel, 1 / (ndim + 1), params['ee_par'])  # pyrefly: ignore[bad-argument-type, bad-index]
    )
  else:
    jastrow_ee_par = jnp.asarray(0.0)

  if r_ees[0][1].shape[0] > 0:
    jastrow_ee_anti = jnp.sum(
        jastrow_fun(r_ees[0][1], 1 / (ndim - 1), params['ee_anti'])  # pyrefly: ignore[bad-argument-type, bad-index]
    )
  else:
    jastrow_ee_anti = jnp.asarray(0.0)

  return jastrow_ee_anti + jastrow_ee_par


def make_simple_ee_jastrow(lattice: jnp.ndarray | None = None, ndim: int = 3):
  """Creates a Jastrow factor for electron-electron cusps."""

  # If working in PBC, use periodic distance for the Jastrow
  if lattice is not None:
    norm = make_periodic_r_ee(lattice)
  else:
    norm = safe_norm

  def simple_ee_cusp_fun(
      r: jnp.ndarray, cusp: float, alpha: jnp.ndarray
  ) -> jnp.ndarray:
    """Jastrow function satisfying electron cusp condition."""
    return -(cusp * alpha**2) / (alpha + r)

  def init() -> Mapping[str, jnp.ndarray]:
    params = {}
    params['ee_par'] = jnp.ones(
        shape=1,
    )
    params['ee_anti'] = jnp.ones(
        shape=1,
    )
    return params

  def apply(
      ee: jnp.ndarray,
      params: ParamTree,
      nspins: tuple[int, int],
  ) -> jnp.ndarray:
    """Jastrow factor for electron-electron cusps."""
    r_ee = norm(ee)
    return _jastrow_ee(
        r_ee, params, nspins, ndim, jastrow_fun=simple_ee_cusp_fun
    )

  return init, apply

def make_bilayer_jastrow(
    lattice: jnp.ndarray | None = None,
    ndim: int = 2,
    mass_e: float = 1.0,
    mass_h: float = 1.0,
    dielectric_constant: float = 1.0,
    interlayer_distance: float = 1.0,
):
    """Creates a Jastrow factor for 2- or 4-channel electron-hole bilayers.
    
    Pair function in J(R) is u(r) = -ca^2/(a+r) 
    where a is trainable and c is fixed by the cusp condition using masses, dielectric constant and particle flavours.
    J(R) is formed by summing u(r) between all pairs of electrons, and all pairs of holes (but not interlayer pairs of electrons and holes)
    

    For effective mass ``m_alpha`` and screened Coulomb repulsion
    ``1 / (epsilon_r * r)`` in ``ndim`` dimensions, the short-distance Kato cusp
    coefficients are:
      - identical spin/flavour in layer ``alpha``:
        ``m_alpha / (epsilon_r * (ndim + 1))`` (i.e. ``m_alpha / (3 * epsilon_r)``
        in 2D),
      - different spin/flavour in layer ``alpha``:
        ``m_alpha / (epsilon_r * (ndim - 1))`` (i.e. ``m_alpha / epsilon_r`` in
        2D),
      - interlayer electron-hole pairs: ``0`` when ``interlayer_distance > 0``
        (since ``-1 / sqrt(r^2 + d^2)`` has no cusp at ``r = 0``), and
        ``-2 * m_e * m_h / ((m_e + m_h) * epsilon_r * (ndim - 1))`` when
        ``interlayer_distance == 0``.
    """
    
    if mass_e <= 0.0 or mass_h <= 0.0:
      raise ValueError(
          f'Effective masses must be positive, got mass_e={mass_e}, '
          f'mass_h={mass_h}.'
      )
    if dielectric_constant <= 0.0:
      raise ValueError(
          'dielectric_constant must be positive, got '
          f'{dielectric_constant}.'
      )
    if interlayer_distance < 0.0:
      raise ValueError(
          'interlayer_distance must be >= 0, got '
          f'{interlayer_distance}.'
      )
    
    if lattice is not None: #PBC, use periodic distance features.
      norm = make_periodic_r_ee(lattice)
    else: #OBC, which we probably won't use here. Here just compute ordinary Euclidean distances
      norm = safe_norm  
    
    # Useful factors for u(R)
    denom_same = float(ndim + 1.0)
    denom_diff = float(max(ndim - 1.0, 1.0))
    scale_e = float(mass_e) / float(dielectric_constant)
    scale_h = float(mass_h) / float(dielectric_constant)
    
    indis_e = scale_e / denom_same #same spin e-e
    dis_e = scale_e / denom_diff #different spin e-e
    indis_h = scale_h / denom_same
    dis_h = scale_h / denom_diff
    
    if interlayer_distance > 0.0:
      eh_cusp = 0.0
    else:
      two_mu_eh = 2.0 * float(mass_e) * float(mass_h) / (
          float(mass_e) + float(mass_h)
      )
      eh_cusp = -(two_mu_eh / float(dielectric_constant)) / denom_diff
      
    cusp_matrix_4 = jnp.array([
        [indis_e, dis_e, eh_cusp, eh_cusp],
        [dis_e, indis_e, eh_cusp, eh_cusp],
        [eh_cusp, eh_cusp, indis_h, dis_h],
        [eh_cusp, eh_cusp, dis_h, indis_h],
    ])
    cusp_matrix_2 = jnp.array([
        [indis_e, eh_cusp],
        [eh_cusp, indis_h],
    ])
    
    def jastrow_fun( 
    # Essentially same as heg e-e jastrow factor, but summing the two layers, 
    # Accounting for screened Coulomb, different masses, and that interlayer produces no cusps so no Jastrow factors needed between interlayer pairs.
        r: jnp.ndarray, cusp: float | jnp.ndarray, alpha: jnp.ndarray
    ) -> jnp.ndarray:
      return -(cusp * alpha**2) / (alpha + r)
      
    # Initialize the trainable parameter alpha for each pair of interations between e_up, e_down, h_up, h_down
    def init() -> Mapping[str, jnp.ndarray]:
      return {'ee': jnp.ones((4, 4))}
    
    def apply( #Calculates the Jastrow factor J(R) given the current trained parameters and walker positions
      ee: jnp.ndarray, #Shape (N_tot, N_tot, 2), displacement vectors between each pair of particles
      params: Mapping[str, jnp.ndarray], # The learnable Jastrow parameters
      nspins: Sequence[int],
  ) -> jnp.ndarray:
      
      if len(nspins) == 4: 
        cusp_matrix = cusp_matrix_4
      elif len(nspins) == 2: #If only specify n_e n_h without specifying up/down numbers, we assume spin-polarized configurations where all electrons and holes are spin up (but still in separate layers). So only two particle species, so 2x2 matrix.
        cusp_matrix = cusp_matrix_2
      else:
        raise ValueError(
            f'Bilayer Jastrow requires 2 or 4 spin channels, got {nspins}.'
        )
  
      if interlayer_distance > 0.0:
      # When layers are separated (d > 0), interlayer e-h pairs have zero cusp
      # and can coincide in the 2D plane. Evaluate norms only on intralayer
      # blocks so coincident e-h positions never differentiate through sqrt(0).
        if len(nspins) == 2:
          e_spins = (int(nspins[0]),)
          h_spins = (int(nspins[1]),)
          h_offset = 1 # The starting row/column index of the hole channels
        else:
          e_spins = (int(nspins[0]), int(nspins[1]))
          h_spins = (int(nspins[2]), int(nspins[3]))
          h_offset = 2
        n_e = sum(e_spins)
        n_h = sum(h_spins)
        
        total = jnp.asarray(0.0, dtype=ee.dtype)
        
        #Computes sum of Jastrow terms over all electron-electron pairs
        if n_e >= 2:
          r_e = norm(ee[:n_e, :n_e]) #For PBC this is converts to periodic distance features, shape (N_e, N_e, 1)
          split_e = network_blocks.array_partitions(e_spins)
          blocks_e = [ #Block matrices with distances between pairs of particles, grouped by spin combinations
              jnp.split(b, split_e, axis=1)
              for b in jnp.split(r_e, split_e, axis=0)
          ] #So there's 4 blocks, of the 4 combinations of spin up/down pairs
          
          for i, ni in enumerate(e_spins): #In our case of len(e_spins) = 2, this basically gives (0, n_e_up), (1, n_e_down)
            for j in range(i, len(e_spins)): 
              nj = e_spins[j]
              if i == j:
                if ni < 2:
                  continue #i.e. Don't calculate Jastrow factor of electron with itself...
                r = blocks_e[i][i][jnp.triu_indices(ni, k=1)] #i.e. all the distances between pairs of same spin electrons, discarding symmetric repetitions
              else:
                if ni == 0 or nj == 0:
                  continue
                r = blocks_e[i][j].reshape(-1) #Here we have two different particle species so don't need to use triu_indices like above to discard symmetric repetitions, just flatten the entire block of distances
              total += jnp.sum(
                  jastrow_fun(r, cusp_matrix[i, j], params['ee'][i, j]) #i.e. add in the u(r) (only a function of radius!) in J(R) for each electron-electron pair. The trainable parameter and cusp coefficients only depend on the spins. 
                )
        if n_h >= 2:
          r_h = norm(ee[n_e:, n_e:])
          split_h = network_blocks.array_partitions(h_spins)
          blocks_h = [
              jnp.split(b, split_h, axis=1)
              for b in jnp.split(r_h, split_h, axis=0)
          ]
          
          for i, ni in enumerate(h_spins):
            for j in range(i, len(h_spins)):
              nj = h_spins[j]
              if i == j:
                if ni < 2:
                  continue
                r = blocks_h[i][i][jnp.triu_indices(ni, k=1)]
              else:
                if ni == 0 or nj == 0:
                  continue
                r = blocks_h[i][j].reshape(-1)
              total += jnp.sum(
                  jastrow_fun(
                      r,
                      cusp_matrix[h_offset + i, h_offset + j],
                      params['ee'][h_offset + i, h_offset + j], 
                  )
              )
        return total
      
      else: #If interalayer_distance ==0
        r_ee = norm(ee) #Distance between all pairs of particles, including e-e/h-h/e-h
        split_idx = network_blocks.array_partitions(nspins)
        row_blocks = jnp.split(r_ee, split_idx, axis=0)  
        blocks = [jnp.split(b, split_idx, axis=1) for b in row_blocks] #For 4 fermionic species this gives 4x4 block

        total = jnp.asarray(0.0, dtype=ee.dtype)
        for i, ni in enumerate(nspins):
          for j in range(i, len(nspins)):
            nj = nspins[j]
            if i == j:
              if ni < 2:
                continue
              r = blocks[i][i][jnp.triu_indices(ni, k=1)]
            else:
              if ni == 0 or nj == 0:
                continue
              r = blocks[i][j].reshape(-1)
            total += jnp.sum(
                jastrow_fun(r, cusp_matrix[i, j], params['ee'][i, j])  
            )
        return total

    return init, apply
      

def _validate_positive_float(val: Any, name: str) -> float:
  fval = float(val)
  if not math.isfinite(fval) or fval <= 0.0:
    raise ValueError(f'{name} must be finite and positive, got {val!r}.')
  return fval


def _validate_finite_float(val: Any, name: str) -> float:
  fval = float(val)
  if not math.isfinite(fval):
    raise ValueError(f'{name} must be finite, got {val!r}.')
  return fval


def _validate_layer_index(val: Any) -> int:
  if isinstance(val, bool) or getattr(val, 'dtype', None) == jnp.bool_:
    raise ValueError(
        f'layers entries must be integers in {{0, 1}}, got {val!r}.'
    )
  try:
    idx = operator.index(val)
  except TypeError as exc:
    raise ValueError(
        f'layers entries must be integers in {{0, 1}}, got {val!r}.'
    ) from exc
  if idx not in (0, 1):
    raise ValueError(
        f'layers entries must be integers in {{0, 1}}, got {val!r}.'
    )
  return idx


def _validate_positive_int(val: Any, name: str) -> int:
  if isinstance(val, bool) or getattr(val, 'dtype', None) == jnp.bool_:
    raise ValueError(f'{name} must be a positive integer, got {val!r}.')
  try:
    ival = operator.index(val)
  except TypeError as exc:
    raise ValueError(
        f'{name} must be a positive integer, got {val!r}.'
    ) from exc
  if ival < 1:
    raise ValueError(f'{name} must be >= 1, got {val!r}.')
  return ival


def _expand_channel_spec(
    values: Sequence[Any], n_ch: int, name: str
) -> tuple[Any, ...]:
  vals = tuple(values)
  if len(vals) == n_ch:
    return vals
  if n_ch >= 4 and n_ch % 2 == 0 and len(vals) == n_ch // 2:
    return tuple(v for v in vals for _ in range(2))
  raise ValueError(
      f'{name} must have length {n_ch} or (for even len(nspins) >= 4) '
      f'{n_ch // 2}, got length {len(vals)} ({vals}).'
  )


def _inv_softplus(y: float) -> float:
  """Numerically stable inverse of softplus(x) = log(1 + exp(x)) for y > 0."""
  return y + math.log(-math.expm1(-y))


def eval_rk_jastrow_pair(
    r_sq: jnp.ndarray,
    c_log: float | jnp.ndarray,
    r0: float | jnp.ndarray,
    b: jnp.ndarray,
    gamma: jnp.ndarray,
    reg_eps_sq: float | jnp.ndarray,
) -> jnp.ndarray:
  """Evaluates the 2D Rytova-Keldysh logarithmic Jastrow pair function.

  Computes:
    ``u(r^2) = [0.5 * c_log * r^2 * ln((r^2 + eps^2) / r0^2) + b * r^2] / (1 + gamma * r^2)^2``

  Note:
    The ``ln(r / r0)`` factor is smoothly regularized below
    ``r ~ eps = reg_eps_fraction * r0`` (default ``1e-6 * r0``) via
    ``0.5 * ln((r^2 + eps^2) / r0^2)`` so reverse-mode AD and ``folx``
    forward-Laplacian differentiation remain finite and NaN-free even at exact
    contact (``r = 0``). Exact logarithmic coalescence cancellation therefore
    holds for ``r >> reg_eps_fraction * r0``; short-range contact pair-density
    estimators should extrapolate from ``r >= 1e-4 * r0`` (or use a smaller
    ``reg_eps_fraction`` in float64).

  Args:
    r_sq: Squared (Euclidean or smooth periodic) pair distances.
    c_log: Exact 2D logarithmic coalescence coefficient ``c_{ab}``.
    r0: Sheet Rytova-Keldysh screening length ``r_{0, l} > 0``.
    b: Trainable short-range quadratic coefficient ``b_{ab}``.
    gamma: Positive decay rate ``gamma_{ab} = softplus(raw_gamma_{ab})``.
    reg_eps_sq: Regularization floor ``eps^2 = (reg_eps_fraction * r0)^2 > 0``
      keeping ``ln((r^2 + eps^2) / r0^2)`` smooth and NaN-free at ``r = 0``.

  Returns:
    Pair Jastrow contribution ``u(r^2)`` with the same shape as ``r_sq``.
  """
  log_term = 0.5 * c_log * r_sq * jnp.log((r_sq + reg_eps_sq) / (r0**2))
  denom = (1.0 + gamma * r_sq) ** 2
  return (log_term + b * r_sq) / denom


def make_rytova_keldysh_jastrow(
    lattice: jnp.ndarray | None = None,
    ndim: int = 2,
    masses: Sequence[float] | None = None,
    mass_e: float = 1.0,
    mass_h: float = 1.0,
    mass_q3: float | None = None,
    charges: Sequence[float] | None = None,
    layers: Sequence[int] | None = None,
    dielectric_constant: float = 1.0,
    screening_length: float = 1.0,
    screening_lengths: Sequence[float] | None = None,
    include_eh_coalescence: bool = True,
    reg_eps_fraction: float = 1e-6,
    init_gamma_scale: float = 1.0,
    n_channels: int | None = None,
    antisymmetric_channel_pairs: Sequence[tuple[int, int]] | None = None,
):
  """Creates an exact 2D Rytova-Keldysh logarithmic Jastrow factor.

  For two particles in channels ``a, b`` on the same 2D sheet ``l in {0, 1}``
  with dielectric constant ``kappa = dielectric_constant``, screening length
  ``r_{0,l} > 0``, charges ``s_a, s_b``, and reduced mass
  ``mu_{ab} = m_a m_b / (m_a + m_b)``, the Rytova-Keldysh interaction diverges
  logarithmically as ``V_RK(r) = -(s_a s_b / (kappa * r_{0,l})) * ln(r / (2 r_{0,l})) + const``.
  Cancelling this divergence in the 2D local energy
  ``-(1 / (2 mu_{ab})) (nabla^2 Psi / Psi) + V_RK(r)`` requires
  ``u_{ab}(r^2) ~ c_{ab} r^2 ln(r / r_{0,l}) + b_{ab} r^2`` with:

    - Spatially antisymmetric fermion pairs (``a == b`` or ``(a, b)`` in
      ``antisymmetric_channel_pairs``, e.g. opposite-spin triplet projection
      ``e_triplet`` with ``|m| = 1``):
      ``c_{ab} = -(mu_{ab} * s_a * s_b) / (4 * kappa * r_{0,l})``
    - Distinguishable / spatially symmetric pairs (``a != b`` not in
      ``antisymmetric_channel_pairs``, ``m = 0``):
      ``c_{ab} = -(mu_{ab} * s_a * s_b) / (2 * kappa * r_{0,l})``
      (or ``0.0`` for ``s_a * s_b < 0`` when ``include_eh_coalescence=False``)
    - Different sheets (``l_a != l_b``):
      ``c_{ab} = 0.0`` (smooth inter-sheet interaction at ``r = 0``), while
      ``b_{ab}`` and ``gamma_{ab}`` remain trainable correlation parameters.

  Regularization note:
    To keep automatic differentiation and ``folx`` forward-Laplacian evaluation
    strictly NaN-free at exact particle contact (``r = 0``), the ``ln(r / r_0)``
    term is regularized below ``r ~ reg_eps_fraction * r_0`` (default
    ``1e-6 * r_0``) as ``0.5 * ln((r^2 + (reg_eps_fraction * r_0)^2) / r_0^2)``.
    Consequently, exact logarithmic coalescence cancellation holds for
    ``r >> reg_eps_fraction * r_0``, and short-range contact pair-density
    estimators should extrapolate from ``r >= 1e-4 * r_0`` (or pass a smaller
    ``reg_eps_fraction`` when running in float64).

  Supports ``nspins`` of length 1, 2, 3, 4, or 6 (and arbitrary channel counts
  with explicit per-channel or block-length specifications).
  """
  if ndim != 2:
    raise ValueError(
        f'Rytova-Keldysh Jastrow requires ndim=2, got ndim={ndim}.'
    )

  kappa = _validate_positive_float(dielectric_constant, 'dielectric_constant')
  m_e = _validate_positive_float(mass_e, 'mass_e')
  m_h = _validate_positive_float(mass_h, 'mass_h')
  m_q3 = (
      None
      if mass_q3 is None
      else _validate_positive_float(mass_q3, 'mass_q3')
  )
  reg_eps_frac = _validate_positive_float(reg_eps_fraction, 'reg_eps_fraction')
  gamma_scale = _validate_positive_float(init_gamma_scale, 'init_gamma_scale')

  masses_tuple = (
      None
      if masses is None
      else tuple(_validate_positive_float(m, 'masses') for m in masses)
  )
  if masses_tuple is not None and len(masses_tuple) == 0:
    raise ValueError('masses must be non-empty when provided.')

  charges_tuple = (
      None
      if charges is None
      else tuple(_validate_finite_float(q, 'charges') for q in charges)
  )
  if charges_tuple is not None and len(charges_tuple) == 0:
    raise ValueError('charges must be non-empty when provided.')

  layers_tuple = (
      None
      if layers is None
      else tuple(_validate_layer_index(l) for l in layers)
  )
  if layers_tuple is not None and len(layers_tuple) == 0:
    raise ValueError('layers must be non-empty when provided.')

  if screening_lengths is not None:
    r0_seq = tuple(
        _validate_positive_float(r0, 'screening_lengths')
        for r0 in screening_lengths
    )
    if len(r0_seq) == 1:
      r0_by_layer = (r0_seq[0], r0_seq[0])
      r0_ref = r0_seq[0]
    elif len(r0_seq) == 2:
      r0_by_layer = (r0_seq[0], r0_seq[1])
      r0_ref = 0.5 * (r0_seq[0] + r0_seq[1])
    else:
      raise ValueError(
          'screening_lengths must have length 1 or 2 (per sheet), '
          f'got {screening_lengths}.'
      )
  else:
    r0_scalar = _validate_positive_float(screening_length, 'screening_length')
    r0_by_layer = (r0_scalar, r0_scalar)
    r0_ref = r0_scalar

  if n_channels is not None:
    param_size = _validate_positive_int(n_channels, 'n_channels')
  else:
    param_size = max(
        len(masses_tuple) if masses_tuple is not None else 0,
        len(charges_tuple) if charges_tuple is not None else 0,
        len(layers_tuple) if layers_tuple is not None else 0,
        6,
    )

  include_eh = bool(include_eh_coalescence)
  antisym_pairs: set[tuple[int, int]] = set()
  if antisymmetric_channel_pairs is not None:
    for pair in antisymmetric_channel_pairs:
      if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
        raise ValueError(
            'antisymmetric_channel_pairs entries must be 2-tuples of '
            f'non-negative channel indices, got {pair!r}.'
        )
      ca_raw, cb_raw = pair
      if (
          isinstance(ca_raw, (bool, np.bool_))
          or isinstance(cb_raw, (bool, np.bool_))
          or not isinstance(ca_raw, (int, np.integer))
          or not isinstance(cb_raw, (int, np.integer))
          or int(ca_raw) < 0
          or int(cb_raw) < 0
      ):
        raise ValueError(
            'antisymmetric_channel_pairs indices must be non-negative '
            f'integers, got {pair!r}.'
        )
      ca, cb = int(ca_raw), int(cb_raw)
      antisym_pairs.add((ca, cb))
      antisym_pairs.add((cb, ca))
  sq_dist_fn = (
      make_periodic_r_ee_sq(lattice) if lattice is not None else safe_sq_dist
  )

  target_gamma = gamma_scale / (r0_ref**2)
  raw_gamma_init = _inv_softplus(target_gamma)

  def _resolve_channel_params(
      n_ch: int,
  ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    if masses_tuple is not None:
      ch_masses = _expand_channel_spec(masses_tuple, n_ch, 'masses')
    elif n_ch == 1:
      ch_masses = (m_e,)
    elif n_ch == 2:
      ch_masses = (m_e, m_h)
    elif n_ch == 3:
      ch_masses = (m_e, m_h, m_h if m_q3 is None else m_q3)
    elif n_ch == 4:
      ch_masses = (m_e, m_e, m_h, m_h)
    elif n_ch == 6:
      m3 = m_h if m_q3 is None else m_q3
      ch_masses = (m_e, m_e, m_h, m_h, m3, m3)
    else:
      raise ValueError(
          'Explicit masses must be provided for Rytova-Keldysh Jastrow when '
          f'len(nspins)={n_ch}.'
      )

    if charges_tuple is not None:
      ch_charges = _expand_channel_spec(charges_tuple, n_ch, 'charges')
    elif n_ch == 1:
      ch_charges = (-1.0,)
    elif n_ch == 2:
      ch_charges = (-1.0, 1.0)
    elif n_ch == 3:
      ch_charges = (-1.0, 1.0, 1.0)
    elif n_ch == 4:
      ch_charges = (-1.0, -1.0, 1.0, 1.0)
    elif n_ch == 6:
      ch_charges = (-1.0, -1.0, 1.0, 1.0, 1.0, 1.0)
    else:
      raise ValueError(
          'Explicit charges must be provided for Rytova-Keldysh Jastrow when '
          f'len(nspins)={n_ch}.'
      )

    if layers_tuple is not None:
      ch_layers = _expand_channel_spec(layers_tuple, n_ch, 'layers')
    else:
      ch_layers = (0,) * n_ch

    return ch_masses, ch_charges, ch_layers

  def init() -> Mapping[str, jnp.ndarray]:
    return {
        'b': jnp.zeros((param_size, param_size)),
        'raw_gamma': jnp.full((param_size, param_size), raw_gamma_init),
    }

  def apply(
      ee: jnp.ndarray,
      params: Mapping[str, jnp.ndarray],
      nspins: Sequence[int],
  ) -> jnp.ndarray:
    n_ch = len(nspins)
    if n_ch == 0:
      return jnp.asarray(0.0, dtype=ee.dtype)

    b_mat = params['b']
    raw_gamma_mat = params['raw_gamma']
    if n_ch > b_mat.shape[0] or n_ch > raw_gamma_mat.shape[0]:
      raise ValueError(
          f'Rytova-Keldysh Jastrow params have size '
          f'({b_mat.shape[0]}, {raw_gamma_mat.shape[0]}), which is smaller '
          f'than len(nspins)={n_ch}. Pass n_channels>={n_ch}.'
      )

    ch_masses, ch_charges, ch_layers = _resolve_channel_params(n_ch)
    for ca, cb in antisym_pairs:
      if ca >= n_ch or cb >= n_ch:
        raise ValueError(
            f'antisymmetric_channel_pairs contains out-of-range pair '
            f'{(ca, cb)} for len(nspins)={n_ch}.'
        )
    n_tot = sum(int(ni) for ni in nspins)
    if n_tot < 2:
      return jnp.asarray(0.0, dtype=ee.dtype)

    r_ee_sq = sq_dist_fn(ee)
    gamma_mat = jax.nn.softplus(raw_gamma_mat)

    # Vectorize across all pairs in a single (N, N) evaluation so folx sparse
    # Jacobian propagation stays compact even for 6-channel mixed-probe runs.
    c_log_ch = np.zeros((n_ch, n_ch), dtype=np.float64)
    r0_ch = np.full((n_ch, n_ch), r0_ref, dtype=np.float64)
    reg_eps_sq_ch = np.full(
        (n_ch, n_ch), (reg_eps_frac * r0_ref) ** 2, dtype=np.float64
    )
    for i in range(n_ch):
      for j in range(i, n_ch):
        l_i = ch_layers[i]
        l_j = ch_layers[j]
        if l_i == l_j:
          r0_ij = r0_by_layer[l_i]
          m_i = ch_masses[i]
          m_j = ch_masses[j]
          s_i = ch_charges[i]
          s_j = ch_charges[j]
          mu_ij = (m_i * m_j) / (m_i + m_j)
          if i == j or (i, j) in antisym_pairs:
            c_log = -(mu_ij * (s_i * s_j)) / (4.0 * kappa * r0_ij)
          elif (not include_eh) and (s_i * s_j < 0.0):
            c_log = 0.0
          else:
            c_log = -(mu_ij * s_i * s_j) / (2.0 * kappa * r0_ij)
        else:
          r0_ij = r0_ref
          c_log = 0.0
        c_log_ch[i, j] = c_log_ch[j, i] = c_log
        r0_ch[i, j] = r0_ch[j, i] = r0_ij
        reg_eps_sq_ch[i, j] = reg_eps_sq_ch[j, i] = (reg_eps_frac * r0_ij) ** 2

    ch_idx = np.concatenate([
        np.full(int(ni), i, dtype=np.int32)
        for i, ni in enumerate(nspins)
        if int(ni) > 0
    ])
    row_idx = ch_idx[:, None]
    col_idx = ch_idx[None, :]
    c_mat = jnp.asarray(c_log_ch[row_idx, col_idx], dtype=ee.dtype)
    r0_mat = jnp.asarray(r0_ch[row_idx, col_idx], dtype=ee.dtype)
    reg_mat = jnp.asarray(reg_eps_sq_ch[row_idx, col_idx], dtype=ee.dtype)
    b_pair = b_mat[row_idx, col_idx]
    gamma_pair = gamma_mat[row_idx, col_idx]
    triu_mask = jnp.triu(jnp.ones((n_tot, n_tot), dtype=ee.dtype), k=1)

    u_mat = eval_rk_jastrow_pair(
        r_sq=r_ee_sq,
        c_log=c_mat,
        r0=r0_mat,
        b=b_pair,
        gamma=gamma_pair,
        reg_eps_sq=reg_mat,
    )
    return jnp.sum(u_mat * triu_mask)

  return init, apply


def get_jastrow(
    jastrow: JastrowType,
    lattice: jnp.ndarray | None = None,
    ndim: int = 3,
    jastrow_kwargs: Mapping[str, Any] | None = None,
):
  jastrow_init, jastrow_apply = None, None
  if jastrow == JastrowType.SIMPLE_EE:
    jastrow_init, jastrow_apply = make_simple_ee_jastrow(lattice, ndim)
  elif jastrow == JastrowType.BILAYER:
    kwargs = dict(jastrow_kwargs) if jastrow_kwargs is not None else {}
    jastrow_init, jastrow_apply = make_bilayer_jastrow(
        lattice, ndim, **kwargs
    )
  elif jastrow == JastrowType.RYTOVA_KELDYSH:
    kwargs = dict(jastrow_kwargs) if jastrow_kwargs is not None else {}
    jastrow_init, jastrow_apply = make_rytova_keldysh_jastrow(
        lattice, ndim, **kwargs
    )
  elif jastrow != JastrowType.NONE:
    raise ValueError(f'Unknown Jastrow Factor type: {jastrow}')

  return jastrow_init, jastrow_apply
