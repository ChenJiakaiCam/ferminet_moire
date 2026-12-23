# Copyright 2022 DeepMind Technologies Limited.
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
# limitations under the License

"""Feature layer for periodic boundary conditions.

See Cassella, G., Sutterud, H., Azadi, S., Drummond, N.D., Pfau, D.,
Spencer, J.S. and Foulkes, W.M.C., 2022. Discovering Quantum Phase Transitions
with Fermionic Neural Networks. arXiv preprint arXiv:2202.05183.
"""

import math
import operator
from typing import Any, Optional, Sequence, Tuple

import chex
from ferminet import networks
import jax.numpy as jnp


def _validate_layer_index(val: Any) -> int:
  """Validates that a layer index is an integer (not bool) in {0, 1}."""
  if isinstance(val, bool) or getattr(val, 'dtype', None) == jnp.bool_:
    raise ValueError(
        f'channel_layers entries must be integers in {{0, 1}}, got {val!r}.'
    )
  try:
    idx = operator.index(val)
  except TypeError as exc:
    raise ValueError(
        f'channel_layers entries must be integers in {{0, 1}}, got {val!r}.'
    ) from exc
  if idx not in (0, 1):
    raise ValueError(
        f'channel_layers entries must be integers in {{0, 1}}, got {val!r}.'
    )
  return idx


def _resolve_channel_layers(
    channel_layers: Sequence[int],
    nspins: Optional[Sequence[int]],
) -> Tuple[int, ...]:
  """Resolves per-channel or per-block layer indices to length len(nspins)."""
  if nspins is None:
    raise ValueError(
        'nspins must be provided when channel_layers is specified.'
    )
  raw = tuple(_validate_layer_index(x) for x in channel_layers)
  n_ch = len(nspins)
  if len(raw) == n_ch:
    return raw
  if n_ch >= 4 and n_ch % 2 == 0 and len(raw) == n_ch // 2:
    return tuple(layer for layer in raw for _ in range(2))
  raise ValueError(
      'channel_layers must have length equal to len(nspins) '
      f'({n_ch}) or len(nspins)//2 for even len(nspins) >= 4, '
      f'got len(channel_layers)={len(raw)} for nspins={nspins}.'
  )


def periodic_norm(metric: jnp.ndarray, scaled_r: jnp.ndarray) -> jnp.ndarray:
  """Returns the periodic norm of a set of vectors.

  Args:
    metric: metric tensor in fractional coordinate system, A.T A, where A is the
      lattice vectors.
    scaled_r: vectors in fractional coordinates of the lattice cell, with
      trailing dimension ndim, to compute the periodic norm of.
  """
  return jnp.sqrt(periodic_norm_sq(metric, scaled_r))


def periodic_norm_sq(metric: jnp.ndarray, scaled_r: jnp.ndarray) -> jnp.ndarray:
  """Returns the squared periodic norm of a set of vectors without sqrt."""
  
  chex.assert_rank(metric, expected_ranks=2)
  a = (1 - jnp.cos(2 * jnp.pi * scaled_r))
  b = jnp.sin(2 * jnp.pi * scaled_r)
  cos_term = jnp.einsum('...m,mn,...n->...', a, metric, a)
  sin_term = jnp.einsum('...m,mn,...n->...', b, metric, b)
  return (1 / (2 * jnp.pi) ** 2) * (cos_term + sin_term)

def make_pbc_feature_layer(
    natoms: int,
    nspins: Optional[Sequence[int]] = None,
    ndim: int = 3,
    rescale_inputs: bool = False,
    lattice: Optional[jnp.ndarray] = None,
    primitive_lattice: Optional[jnp.ndarray] = None,
    include_r_ae: bool = True,
    interlayer_distance: float = 0.0,
    distance_scale: float = 1.0,
    channel_layers: Optional[Sequence[int]] = None,
    smooth_coplanar_r_ee: float = 0.0,
    **kwargs: Any,
) -> networks.FeatureLayer:
  """Returns the init and apply functions for periodic features.

  Args:
      natoms: number of atoms.
      nspins: tuple of the number of particles in each spin/species channel,
        e.g. ``(n_up, n_down)`` or ``(n_e_up, n_e_down, n_h_up, n_h_down)``.
      ndim: dimension of the system.
      rescale_inputs: If true, rescales r_ae for stability. Note that unlike in
        the OBC case, we do not rescale r_ee as well.
      lattice: Matrix whose columns are the simulation (supercell) lattice
        vectors of the system, shape (ndim, ndim). Used for two-particle (ee)
        periodic features.
      primitive_lattice: Optional matrix whose columns are the primitive unit
        cell (e.g. moire unit cell) lattice vectors of the system, shape
        (ndim, ndim). Used for single-particle (ae) periodic features. Defaults
        to ``lattice`` when None.
      include_r_ae: Flag to enable electron-atom distance features. Set to False
        to avoid cusps with ghost atoms in, e.g., homogeneous electron gas. If
        not needed, set cfg.network.make_feature_layer_kwargs['include_r_ae'] =
        False
      interlayer_distance: Optional out-of-plane bilayer separation ``d >= 0``.
        When positive and ``channel_layers`` is None, requires ``nspins`` of
        length 2 or 4 and assigns interlayer electron-hole pairs the 3D distance
        ``sqrt(r_periodic^2 + d^2)``. When ``channel_layers`` is provided, pairs
        on different sheets use ``sqrt(r_periodic^2 + d^2)``.
      distance_scale: Characteristic length scale (e.g. moire lattice constant
        ``a_M``) by which periodic distance features ``r_ae`` and ``r_ee`` are
        divided so that network distance inputs are dimensionless O(1).
      channel_layers: Optional sequence of sheet indices in ``{0, 1}`` per
        channel in ``nspins`` (or per 2-spin carrier block when
        ``len(nspins) >= 4`` is even and ``len(channel_layers) == len(nspins)//2``).
        Requires ``nspins`` to be provided.
      smooth_coplanar_r_ee: Optional smoothing length in Bohr (``>= 0.0``) for
        coplanar ``r_ee`` distance features. Internally divided by
        ``distance_scale`` to ``eps = smooth_coplanar_r_ee / distance_scale``,
        giving ``sqrt(r_ee_sq + eps^2) - eps`` on coplanar pairs so that
        ``r_ee(0) = 0`` and ``dr_ee/dr|_{r=0} = 0`` (eliminating spurious linear
        cusps and ``sqrt(0)`` NaNs in AD/``folx``) while leaving interlayer
        pairs (``z_sq > 0``) exact.
      **kwargs: Unused additional keyword arguments.
  """

  del kwargs

  if lattice is None:
    lattice = jnp.eye(ndim)
  else:
    lattice = jnp.asarray(lattice)

  if primitive_lattice is None:
    primitive_lattice = lattice
  else:
    primitive_lattice = jnp.asarray(primitive_lattice)
    if primitive_lattice.shape != lattice.shape:
      raise ValueError(
          'primitive_lattice must have the same shape as lattice '
          f'{lattice.shape}, got {primitive_lattice.shape}.'
      )

  distance_scale = float(distance_scale)
  if not math.isfinite(distance_scale) or distance_scale <= 0.0:
    raise ValueError(
        f'distance_scale must be finite and positive, got {distance_scale}.'
    )

  smooth_coplanar_r_ee = float(smooth_coplanar_r_ee)
  if not math.isfinite(smooth_coplanar_r_ee) or smooth_coplanar_r_ee < 0.0:
    raise ValueError(
        'smooth_coplanar_r_ee must be finite and >= 0.0, got '
        f'{smooth_coplanar_r_ee}.'
    )
  eps_smooth_sq = (
      (smooth_coplanar_r_ee / distance_scale) ** 2
      if smooth_coplanar_r_ee > 0.0
      else 0.0
  )

  # Calculate reciprocal vectors, factor 2pi omitted:
  # - ae uses primitive_lattice (primitive / moire unit cell)
  # - ee uses lattice (simulation supercell)
  ae_reciprocal_vecs = jnp.linalg.inv(primitive_lattice)
  ee_reciprocal_vecs = jnp.linalg.inv(lattice)
  scaled_prim_lattice = primitive_lattice / distance_scale
  ae_lattice_metric = scaled_prim_lattice.T @ scaled_prim_lattice
  scaled_sim_lattice = lattice / distance_scale
  ee_lattice_metric = scaled_sim_lattice.T @ scaled_sim_lattice
  
  # z_sq is just a n_total*n_total matrix that is (d / distance_scale)**2
  # between all pairs of particles that are on different layers, and 0 between
  # pairs of particles on the same layer
  z_sq = None
  if channel_layers is not None:
    resolved_layers = _resolve_channel_layers(channel_layers, nspins)
    interlayer_d = float(interlayer_distance)
    if not math.isfinite(interlayer_d) or interlayer_d < 0.0:
      raise ValueError(
          'interlayer_distance must be finite and >= 0.0, got '
          f'{interlayer_distance}.'
      )
    if interlayer_d > 0.0:
      assert nspins is not None
      occupied_layers = {
          layer_c
          for n_c, layer_c in zip(nspins, resolved_layers)
          if int(n_c) > 0
      }
      if len(occupied_layers) > 1:
        scaled_d = interlayer_d / distance_scale
        z_vals = []
        for n_c, layer_c in zip(nspins, resolved_layers):
          z_vals.extend([float(layer_c) * scaled_d] * int(n_c))
        z_part = jnp.asarray(z_vals)
        z_sq = (z_part[:, None] - z_part[None, :]) ** 2
  elif interlayer_distance > 0.0 and nspins is not None:
    if len(nspins) == 4:
      n_lower = int(nspins[0]) + int(nspins[1])
    elif len(nspins) == 2:
      n_lower = int(nspins[0])
    else:
      raise ValueError(
          'interlayer_distance > 0 in make_pbc_feature_layer requires '
          f'len(nspins) in (2, 4), got nspins={nspins}.'
      )
    n_total = sum(int(x) for x in nspins)
    scaled_d = float(interlayer_distance) / distance_scale
    z = scaled_d * jnp.ones((n_total, n_total))
    z = z.at[:n_lower, :n_lower].set(0.0)
    z = z.at[n_lower:, n_lower:].set(0.0)
    z_sq = z**2

  def init() -> Tuple[Tuple[int, int], networks.Param]:
    if include_r_ae:
      return (natoms * (2 * ndim + 1), 2 * ndim + 1), {}
    else:
      return (natoms * (2 * ndim), 2 * ndim + 1), {}

  def apply(
      ae, r_ae, ee, r_ee, **params: jnp.ndarray
  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    del params
    # One-e features in primitive-cell phase coordinates, (s_ae)_i = b_prim_i . ae
    s_ae = jnp.einsum('il,jkl->jki', ae_reciprocal_vecs, ae)
    # Two-e features in supercell phase coordinates, (s_ee)_i = b_super_i . ee
    s_ee = jnp.einsum('il,jkl->jki', ee_reciprocal_vecs, ee)
    # Periodized features
    ae = jnp.concatenate(
        (jnp.sin(2 * jnp.pi * s_ae), jnp.cos(2 * jnp.pi * s_ae)), axis=-1)
    ee = jnp.concatenate(
        (jnp.sin(2 * jnp.pi * s_ee), jnp.cos(2 * jnp.pi * s_ee)), axis=-1)
    # Distance features defined on orthonormal projections
    r_ae = periodic_norm(ae_lattice_metric, s_ae)
    if rescale_inputs:
      r_ae = jnp.log(1 + r_ae)
    # Don't take gradients through |0|
    n = ee.shape[0]
    # s_ee += jnp.eye(n)[..., None]
    r_ee_sq = periodic_norm_sq(ee_lattice_metric, s_ee) #Avoided adding 1 to periodic fractional coordinate (which was used in OBC) since shifting s by 1 will make periodic coordinates back to 0
    eye = jnp.eye(n, dtype=r_ee_sq.dtype)
    
    if z_sq is not None:
      # r_ee_sq = periodic_norm_sq(lattice_metric, s_ee)
      # r_ee is a periodic scalar distance feature between particle i and j
      # So here essentially we're replacing the original periodic distance feature r_ij with 
      # sqrt(r_ij^2 + d^2) where d is the actual interlayer distance
      # Rationale is that firstly the original periodic distance feature Taylor expands to the real distance at small in-plane separation r, and here we preserved that property
      # Secondly this also removes the cusp when two particles on different layers have vanishing in-plane separation
      z_sq_typed = z_sq.astype(r_ee_sq.dtype)
      if smooth_coplanar_r_ee > 0.0:
        eps_sq_arr = jnp.asarray(eps_smooth_sq, dtype=r_ee_sq.dtype)
        eps_mat = jnp.where(
            z_sq_typed == 0,
            eps_sq_arr,
            jnp.asarray(0.0, dtype=r_ee_sq.dtype),
        )
        offset_mat = jnp.where(
            z_sq_typed == 0,
            jnp.sqrt(eps_sq_arr),
            jnp.asarray(0.0, dtype=r_ee_sq.dtype),
        )
        r_ee = (
            jnp.sqrt(r_ee_sq + z_sq_typed + eps_mat + eye) - offset_mat
        ) * (1.0 - eye)
      else:
        r_ee = jnp.sqrt(r_ee_sq + z_sq_typed + eye) * (1.0 - eye)
    else:
      if smooth_coplanar_r_ee > 0.0:
        eps_sq_arr = jnp.asarray(eps_smooth_sq, dtype=r_ee_sq.dtype)
        offset_val = jnp.sqrt(eps_sq_arr)
        r_ee = (jnp.sqrt(r_ee_sq + eps_sq_arr + eye) - offset_val) * (
            1.0 - eye
        )
      else:
        r_ee = jnp.sqrt(r_ee_sq + eye) * (1.0 - eye)

    if include_r_ae:
      ae_features = jnp.concatenate((r_ae[..., None], ae), axis=2)
    else:
      ae_features = ae
    ae_features = jnp.reshape(ae_features, [jnp.shape(ae_features)[0], -1])
    ee_features = jnp.concatenate((r_ee[..., None], ee), axis=2)
    return ae_features, ee_features

  return networks.FeatureLayer(init=init, apply=apply)
