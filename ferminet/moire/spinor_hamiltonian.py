# Copyright 2026 Jiakai Chen.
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

"""Local energy for 2x2 layer-pseudospin moire continuum Hamiltonians.

Implements the exact many-body local energy for twisted TMD homobilayer 2x2
continuum models (e.g. twisted bilayer MoTe2, Li et al. arXiv:2503.11756,
Reddy et al. PRB 108, 085117 (2023), Wu et al. PRL 122, 086402 (2019)) using
the continuous-spin representation (Melton & Mitas, PRE 96, 043305 (2017)):

  Psi(R, S) = sum_{tau in {b, t}^N} Psi_tau(R) prod_{i=1}^N chi_{tau_i}(s_i),
  chi_b(s) = exp(+i s),  chi_t(s) = exp(-i s),  s_i in [0, 2 pi).

For any wavefunction strictly inside the physical spinor subspace
``span{exp(+i s_i), exp(-i s_i)}`` for each particle ``i``, the layer-spin
Pauli operators satisfy exact continuous-spin derivative identities:

  sigma_i^z Psi = -i d_{s_i} Psi,   d_{s_i}^2 Psi = -Psi,
  P_{b,i} Psi / Psi = (1 - i g_{s,i}) / 2,
  P_{t,i} Psi / Psi = (1 + i g_{s,i}) / 2,
  sigma_i^+ Psi / Psi = exp(+2 i s_i) P_{t,i} Psi / Psi,
  sigma_i^- Psi / Psi = exp(-2 i s_i) P_{b,i} Psi / Psi,

where ``g_{s,i} = d(log Psi) / d s_i``.

Furthermore, using ``d_{s_i}^2 Psi = -Psi``, the layer-dependent shifted
kinetic operator

  T_i = (1 / (2 m_i)) (-i grad_{r_i} - K_bar_i - dK_i sigma_i^z)^2

simplifies identically to

  T_i = -1/2 grad_{z_i}^2 + (i / sqrt(m_i)) K_bar_i . grad_{z_i}
        + |K_bar_i|^2 / (2 m_i)

along the 2N-dimensional directional map
``r_i(z) = r_i + z_i / sqrt(m_i)``, ``s_i(z) = s_i - (dK_i . z_i) / sqrt(m_i)``
evaluated at ``z = 0``. This computes the entire kinetic energy (including all
layer-dependent ``K_+ / K_-`` momentum shifts and spin-orbit cross terms
``sigma_i^z grad_{r_i}``) in a SINGLE ``folx.forward_laplacian`` pass over 2N
coordinates — with zero extra network evaluations and exact machine-precision
agreement with discrete 2^N spinor matrix-operator evaluation!

All quantities are in Hartree atomic units (Bohr, Bohr^-1, Hartree, m_0).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

from ferminet import hamiltonian
from ferminet import network_blocks
from ferminet import networks
from ferminet.moire import ewald
from ferminet.moire import geometry
from ferminet.moire import tmd_homobilayer
import folx
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


ScalarOrSequence = Union[float, int, Sequence[float], np.ndarray]


def _normalize_shell_tuple(
    value: ScalarOrSequence,
    name: str,
    max_shells: int = 2,
) -> Tuple[float, ...]:
  """Normalizes a scalar or 1D sequence of harmonic parameters."""
  arr = np.asarray(value, dtype=np.float64)
  if arr.ndim == 0:
    vals = (float(arr),)
  elif arr.ndim == 1:
    vals = tuple(float(x) for x in arr)
  else:
    raise ValueError(f'{name} must be a scalar or 1D sequence, got shape {arr.shape}.')
  if not vals or len(vals) > max_shells:
    raise ValueError(
        f'{name} must have between 1 and {max_shells} shells, got {len(vals)}.'
    )
  if not all(math.isfinite(x) for x in vals):
    raise ValueError(f'{name} must contain finite values, got {vals}.')
  return vals


def _resolve_channel_counts(nspins: Sequence[int]) -> Tuple[int, ...]:
  """Validates and returns integer particle counts per physical spin/valley channel."""
  counts = tuple(
      tmd_homobilayer.require_strict_int(n, f'nspins[{i}]', min_value=0)
      for i, n in enumerate(nspins)
  )
  if not counts or sum(counts) <= 0:
    raise ValueError(f'nspins must contain at least one particle, got {nspins!r}.')
  return counts


def _inv_sqrt_spd_2x2(mat: Any, name: str = 'mass_tensor') -> np.ndarray:
  """Returns the unique symmetric SPD square root ``M^{-1/2}`` of a 2x2 tensor."""
  m_np = geometry.validate_mass_tensor_2d(mat, name=name)
  evals, evecs = np.linalg.eigh(m_np)
  inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
  return 0.5 * (inv_sqrt + inv_sqrt.T)


def _resolve_particle_masses(
    nspins: Sequence[int],
    mass: Union[float, Sequence[float]],
) -> np.ndarray:
  """Returns per-particle effective masses of shape ``(N_tot,)``."""
  counts = _resolve_channel_counts(nspins)
  n_tot = sum(counts)
  if isinstance(mass, (int, float, np.floating, np.integer)) and not isinstance(
      mass, bool
  ):
    m = float(mass)
    if not math.isfinite(m) or m <= 0.0:
      raise ValueError(f'mass must be finite and positive, got {mass}.')
    return np.full((n_tot,), m, dtype=np.float64)
  m_arr = np.asarray(mass, dtype=np.float64)
  if m_arr.ndim != 1 or len(m_arr) != len(counts):
    raise ValueError(
        f'mass sequence length must match len(nspins)={len(counts)}, got {m_arr.shape}.'
    )
  if not np.all(np.isfinite(m_arr)) or np.any(m_arr <= 0.0):
    raise ValueError(f'All masses must be finite and positive, got {m_arr}.')
  return np.concatenate(
      [np.full((n,), float(m), dtype=np.float64) for n, m in zip(counts, m_arr)]
  )


def _resolve_particle_inv_sqrt_mass_matrices(
    nspins: Sequence[int],
    mass: Union[float, Sequence[float]],
    mass_tensor: Optional[Any] = None,
) -> np.ndarray:
  """Returns per-particle symmetric SPD ``L_i = M_i^{-1/2}`` of shape ``(N_tot, 2, 2)``.

  Supports scalar/per-channel isotropic ``mass`` (when ``mass_tensor is None``)
  or a shared ``(2, 2)`` SPD tensor / per-channel sequence of ``len(nspins)``
  ``(2, 2)`` SPD tensors (for anisotropic valleys such as TMD Q-valleys).
  """
  counts = _resolve_channel_counts(nspins)
  if mass_tensor is None:
    masses_np = _resolve_particle_masses(counts, mass)
    inv_sqrt_m = 1.0 / np.sqrt(masses_np)
    return inv_sqrt_m[:, None, None] * np.eye(2, dtype=np.float64)[None, :, :]

  # Check whether mass_tensor is a single (2, 2) matrix or per-channel sequence.
  is_single_2x2 = False
  try:
    mt_arr = np.asarray(mass_tensor)
    if mt_arr.shape == (2, 2) and mt_arr.dtype != object:
      is_single_2x2 = True
  except Exception:  # pylint: disable=broad-except
    is_single_2x2 = False

  if is_single_2x2:
    l_single = _inv_sqrt_spd_2x2(mass_tensor, name='mass_tensor')
    return np.broadcast_to(l_single[None, :, :], (sum(counts), 2, 2)).copy()

  mt_seq = list(mass_tensor)
  if len(mt_seq) != len(counts):
    raise ValueError(
        f'mass_tensor must be a single (2, 2) SPD matrix or a sequence of '
        f'len(nspins)={len(counts)} (2, 2) SPD matrices, got length {len(mt_seq)}.'
    )
  blocks = []
  for ch_idx, (n_ch, ch_mt) in enumerate(zip(counts, mt_seq)):
    if n_ch == 0:
      continue
    if ch_mt is None:
      raise ValueError(
          f'mass_tensor[{ch_idx}] is None for occupied channel with '
          f'nspins[{ch_idx}]={n_ch}.'
      )
    l_ch = _inv_sqrt_spd_2x2(ch_mt, name=f'mass_tensor[{ch_idx}]')
    blocks.append(np.broadcast_to(l_ch[None, :, :], (n_ch, 2, 2)).copy())
  return np.concatenate(blocks, axis=0)


def _resolve_spin_up_mask(nspins: Sequence[int]) -> np.ndarray:
  """Returns boolean mask ``(N_tot,)`` marking even-indexed (``+``) channels.

  For standard 2-channel ``(N_up, N_dn)`` (or 1-channel ``(N_up,)``), spin-up
  particles are ``True`` and spin-down particles are ``False``. For multi-valley
  Kramers-paired ``nspins = (N_{Q1,+}, N_{Q1,-}, N_{Q2,+}, N_{Q2,-}, ...)``,
  even channels (``+Q_alpha``) are ``True`` and odd channels (``-Q_alpha``
  time-reversal partners) are ``False``.
  """
  counts = _resolve_channel_counts(nspins)
  parts = []
  for ch_idx, n_ch in enumerate(counts):
    if n_ch > 0:
      parts.append(np.full((n_ch,), (ch_idx % 2 == 0), dtype=bool))
  return np.concatenate(parts, axis=0)


def _resolve_particle_k_shifts(
    nspins: Sequence[int],
    k_plus: Any,
    k_minus: Any,
    twist_momentum: Sequence[float] | np.ndarray,
    time_reversal_spin_down: bool,
) -> Tuple[np.ndarray, np.ndarray]:
  """Returns per-particle ``(k_bar, dk)`` of shape ``(N_tot, 2)`` in ``Bohr^-1``."""
  counts = _resolve_channel_counts(nspins)
  n_tot = sum(counts)
  spin_up_mask = _resolve_spin_up_mask(counts)

  ks_np = np.asarray(twist_momentum, dtype=np.float64)
  if ks_np.shape != (2,) or not np.all(np.isfinite(ks_np)):
    raise ValueError(
        f'twist_momentum must be a finite shape-(2,) vector, got {twist_momentum!r}.'
    )

  def _expand_k(k_in: Any, name: str) -> Tuple[np.ndarray, bool]:
    arr = np.asarray(k_in, dtype=np.float64)
    if arr.shape == (2,):
      if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must be finite, got {k_in!r}.')
      return np.broadcast_to(arr[None, :], (n_tot, 2)).copy(), False
    if arr.shape == (len(counts), 2):
      if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must be finite, got {k_in!r}.')
      blocks = [
          np.broadcast_to(arr[i : i + 1, :], (n_ch, 2)).copy()
          for i, n_ch in enumerate(counts)
          if n_ch > 0
      ]
      return np.concatenate(blocks, axis=0), True
    raise ValueError(
        f'{name} must have shape (2,) or ({len(counts)}, 2), got {arr.shape}.'
    )

  kp_per_p, kp_explicit = _expand_k(k_plus, 'k_plus')
  km_per_p, km_explicit = _expand_k(k_minus, 'k_minus')

  sign_k = (
      np.where(spin_up_mask, 1.0, -1.0)[:, None]
      if time_reversal_spin_down
      else np.ones((n_tot, 1), dtype=np.float64)
  )
  k_b_np = (kp_per_p if kp_explicit else sign_k * kp_per_p) - ks_np[None, :]
  k_t_np = (km_per_p if km_explicit else sign_k * km_per_p) - ks_np[None, :]
  k_bar_np = 0.5 * (k_b_np + k_t_np)
  dk_np = 0.5 * (k_b_np - k_t_np)
  return k_bar_np, dk_np


def continuous_spin_logpsi_grad(
    f: networks.FermiNetLike,
    params: networks.ParamTree,
    pos: jnp.ndarray,
    spins: jnp.ndarray,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
) -> jnp.ndarray:
  """Computes ``g_s = d(log Psi) / d s`` of shape ``(N,)`` in one VJP pass.

  Since ``f`` returns ``(phase, logabs)`` with ``log Psi = logabs + i * phase``,
  a single ``jax.vjp`` with respect to ``spins`` executes one forward pass and
  two scalar reverse passes (which only traverse the final continuous-spin
  projection and determinant because the neural spatial orbitals do not depend
  on ``spins``).
  """
  def _f_spins(s: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    return f(params, pos, s, atoms, charges)

  primal, vjp_fn = jax.vjp(_f_spins, spins)
  one_th = jnp.ones_like(primal[0])
  zero_th = jnp.zeros_like(primal[0])
  one_u = jnp.ones_like(primal[1])
  zero_u = jnp.zeros_like(primal[1])
  g_th = vjp_fn((one_th, zero_u))[0]
  g_u = vjp_fn((zero_th, one_u))[0]
  return g_u + 1.0j * g_th


def _pauli_ratios_from_grad_s(
    g_s: jnp.ndarray, spins: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Converts ``g_s = d(log Psi) / ds`` into ``(p_b, p_t, s_plus, s_minus)``."""
  p_b = 0.5 * (1.0 - 1.0j * g_s)
  p_t = 0.5 * (1.0 + 1.0j * g_s)
  e2p = jnp.cos(2.0 * spins) + 1.0j * jnp.sin(2.0 * spins)
  s_plus = e2p * p_t
  s_minus = jnp.conj(e2p) * p_b
  return p_b, p_t, s_plus, s_minus


def continuous_spin_pauli_ratios(
    f: networks.FermiNetLike,
    params: networks.ParamTree,
    pos: jnp.ndarray,
    spins: jnp.ndarray,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Returns exact local spinor operator ratios ``(p_b, p_t, s_plus, s_minus)``.

  For each particle ``i``:
    - ``p_b[i]     = (P_{b,i} Psi) / Psi = (1 - i g_{s,i}) / 2``
    - ``p_t[i]     = (P_{t,i} Psi) / Psi = (1 + i g_{s,i}) / 2``
    - ``s_plus[i]  = (sigma_i^+ Psi) / Psi = exp(+2 i s_i) * p_t[i]``
    - ``s_minus[i] = (sigma_i^- Psi) / Psi = exp(-2 i s_i) * p_b[i]``

  All four arrays have shape ``(N,)`` and complex dtype matching ``pos.dtype``.
  """
  g_s = continuous_spin_logpsi_grad(f, params, pos, spins, atoms, charges)
  return _pauli_ratios_from_grad_s(g_s, spins)


def local_spinor_kinetic_energy(
    f: networks.FermiNetLike,
    nspins: Sequence[int],
    *,
    mass: Union[float, Sequence[float]] = 0.62,
    mass_tensor: Optional[Any] = None,
    k_plus: Any = (0.0, 0.0),
    k_minus: Any = (0.0, 0.0),
    twist_momentum: Sequence[float] | np.ndarray = (0.0, 0.0),
    time_reversal_spin_down: bool = True,
    laplacian_method: str = 'folx',
    use_scan: bool = False,
) -> Callable[
    [networks.ParamTree, networks.FermiNetData], jnp.ndarray
]:
  """Creates the exact continuous-spin 2x2 kinetic energy evaluator.

  Computes the local kinetic energy of:
    ``sum_i (1 / 2) (-i grad_{r_i} - K_{l_i, alpha_i} + k_s)^T M_i^{-1}
                    (-i grad_{r_i} - K_{l_i, alpha_i} + k_s)``
  for isotropic ``mass`` or general anisotropic 2x2 SPD ``mass_tensor`` in a
  SINGLE ``folx.forward_laplacian`` (or ``jax.linearize``) pass over 2N
  directional coordinates ``z``, exploiting ``d_{s_i}^2 Psi = -Psi`` along
  ``r_i(z) = r_i + L_i z_i``, ``s_i(z) = s_i - (L_i^T dK_i) . z_i`` where
  ``L_i = M_i^{-1/2}``.
  """
  if laplacian_method not in ('default', 'folx'):
    raise ValueError(
        f"Unsupported laplacian_method={laplacian_method!r}; expected "
        "'default' or 'folx'."
    )

  counts = _resolve_channel_counts(nspins)
  n_tot = sum(counts)
  l_mats_np = _resolve_particle_inv_sqrt_mass_matrices(counts, mass, mass_tensor)
  k_bar_np, dk_np = _resolve_particle_k_shifts(
      counts, k_plus, k_minus, twist_momentum, time_reversal_spin_down
  )
  # Since L_i = M_i^{-1/2} is symmetric, (L_i^T v)_b = sum_a L_{i, ab} v_a.
  dk_l_np = np.einsum('nab,na->nb', l_mats_np, dk_np)          # (N, 2)
  k_bar_l_np = np.einsum('nab,na->nb', l_mats_np, k_bar_np)    # (N, 2)
  k_bar_scaled_np = k_bar_l_np.reshape(-1)
  t_const_val = float(0.5 * np.sum(k_bar_l_np ** 2))

  def _combine_kinetic(
      grad_u: jnp.ndarray,
      lap_u: jnp.ndarray,
      grad_th: jnp.ndarray,
      lap_th: jnp.ndarray,
      r_dtype: jnp.dtype,
  ) -> jnp.ndarray:
    t_lap = -0.5 * (
        lap_u
        + jnp.sum(grad_u ** 2)
        - jnp.sum(grad_th ** 2)
        + 1.0j * (lap_th + 2.0 * jnp.sum(grad_u * grad_th))
    )
    k_bar_scaled = jnp.asarray(k_bar_scaled_np, dtype=r_dtype)
    grad_logpsi = grad_u + 1.0j * grad_th
    t_lin = 1.0j * jnp.dot(k_bar_scaled, grad_logpsi)
    t_const = jnp.asarray(t_const_val, dtype=r_dtype)
    return t_lap + t_lin + t_const

  if laplacian_method == 'folx':

    def _lapl_folx(
        params: networks.ParamTree, data: networks.FermiNetData
    ) -> jnp.ndarray:
      pos = data.positions
      spins = data.spins
      r_dtype = pos.dtype
      l_mats = jnp.asarray(l_mats_np, dtype=r_dtype)
      dk_l = jnp.asarray(dk_l_np, dtype=r_dtype)

      def _f_z(z: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        z_2d = jnp.reshape(z, (n_tot, 2))
        pos_z = pos + jnp.reshape(
            jnp.einsum('nab,nb->na', l_mats, z_2d), pos.shape
        )
        spins_z = spins - jnp.sum(dk_l * z_2d, axis=-1)
        return f(params, pos_z, spins_z, data.atoms, data.charges)

      # folx==0.2.31 under jax.jit(jax.vmap(...)) leaves FwdJacobian.x0_idx as a
      # traced array when total coordinate count <= sparsity_threshold and no op
      # forces densification (e.g. all-1x1 determinants for n_tot <= 3), causing
      # `.dense_array` to raise ConcretizationTypeError. Disable sparsity when
      # 2 * n_tot <= 6 (dense is already <= 6 coordinates).
      sparsity_threshold = 6 if 2 * n_tot > 6 else 0
      out = folx.forward_laplacian(_f_z, sparsity_threshold=sparsity_threshold)(
          jnp.zeros_like(pos)
      )
      phase_out, logabs_out = out[0], out[1]
      return _combine_kinetic(
          grad_u=logabs_out.jacobian.dense_array,
          lap_u=logabs_out.laplacian,
          grad_th=phase_out.jacobian.dense_array,
          lap_th=phase_out.laplacian,
          r_dtype=r_dtype,
      )

    return _lapl_folx

  # Standard JAX linearize + loop/scan reference implementation.
  def _lapl_default(
      params: networks.ParamTree, data: networks.FermiNetData
  ) -> jnp.ndarray:
    pos = data.positions
    spins = data.spins
    r_dtype = pos.dtype
    l_mats = jnp.asarray(l_mats_np, dtype=r_dtype)
    dk_l = jnp.asarray(dk_l_np, dtype=r_dtype)

    def _f_z(z: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
      z_2d = jnp.reshape(z, (n_tot, 2))
      pos_z = pos + jnp.reshape(
          jnp.einsum('nab,nb->na', l_mats, z_2d), pos.shape
      )
      spins_z = spins - jnp.sum(dk_l * z_2d, axis=-1)
      return f(params, pos_z, spins_z, data.atoms, data.charges)

    grad_th_fn = jax.grad(lambda z: _f_z(z)[0])
    grad_u_fn = jax.grad(lambda z: _f_z(z)[1])

    z0 = jnp.zeros_like(pos)
    grad_u, dgrad_u = jax.linearize(grad_u_fn, z0)
    grad_th, dgrad_th = jax.linearize(grad_th_fn, z0)
    n_coords = pos.shape[0]
    eye = jnp.eye(n_coords, dtype=r_dtype)

    if use_scan:
      def _scan_body(carry, e_i):
        lap_u_acc, lap_th_acc = carry
        lap_u_acc = lap_u_acc + jnp.dot(e_i, dgrad_u(e_i))
        lap_th_acc = lap_th_acc + jnp.dot(e_i, dgrad_th(e_i))
        return (lap_u_acc, lap_th_acc), None

      (lap_u, lap_th), _ = lax.scan(
          _scan_body,
          (jnp.zeros((), dtype=r_dtype), jnp.zeros((), dtype=r_dtype)),
          eye,
      )
    else:
      def _loop_body(i, carry):
        lap_u_acc, lap_th_acc = carry
        e_i = eye[i]
        lap_u_acc = lap_u_acc + dgrad_u(e_i)[i]
        lap_th_acc = lap_th_acc + dgrad_th(e_i)[i]
        return (lap_u_acc, lap_th_acc)

      lap_u, lap_th = lax.fori_loop(
          0,
          n_coords,
          _loop_body,
          (jnp.zeros((), dtype=r_dtype), jnp.zeros((), dtype=r_dtype)),
      )

    return _combine_kinetic(
        grad_u=grad_u,
        lap_u=lap_u,
        grad_th=grad_th,
        lap_th=lap_th,
        r_dtype=r_dtype,
    )

  return _lapl_default


def _make_layer_resolved_coulomb_diff_fn(
    lattice: np.ndarray,
    interlayer_distance: float,
    dielectric_constant: float,
    ewald_gmax: int,
    nlatvec: int,
    ewald_alpha: Optional[float],
) -> Callable[[jnp.ndarray], jnp.ndarray]:
  """Returns pair-matrix ``Delta_v[i, j] = v_inter(r_ij; d) - v_intra(r_ij)``.

  Used only when ``interlayer_distance > 0`` to evaluate the exact
  layer-resolved Coulomb interaction:
    ``U = U_coplanar + (1/2) sum_{i != j} ((1 - sigma_i^z sigma_j^z) / 2)
          * (v_inter(r_ij; d) - v_intra(r_ij))``.
  """
  # Reuse BilayerEwaldSum's precomputed lattice, alpha, half-space G-vectors,
  # and reciprocal weights W_0(G) and W_d(G).
  # IMPORTANT: include_capacitor=True is required so the exact q -> 0 limit
  # of (2 pi / (eps q)) * (exp(-q d) - 1) = -2 pi d / eps is retained in
  # Delta_v(r; d) = sum_L (1 / sqrt(|r + L|^2 + d^2) - 1 / |r + L|) < 0.
  # For dynamical layer pseudospin, summing over interlayer pairs produces the
  # physical parallel-plate Hartree depolarization penalty
  # +pi d / (2 eps A) * (N_b - N_t)^2 (up to a constant -pi d N^2 / (2 eps A)).
  ew = ewald.BilayerEwaldSum(
      lattice=lattice,
      nspins=(1, 1),
      interlayer_distance=interlayer_distance,
      dielectric_constant=dielectric_constant,
      ewald_gmax=ewald_gmax,
      nlatvec=nlatvec,
      alpha=ewald_alpha,
      include_capacitor=True,
      allow_charged_capacitor=True,
      same_charge_valleys=True,
  )
  d_val = float(interlayer_distance)
  inv_eps = 1.0 / float(dielectric_constant)
  alpha = float(ew.alpha)
  # Both gweight_coplanar and gweight_interlayer in BilayerEwaldSum share the
  # same half-space convention (gweight_interlayer == gweight_coplanar at d=0).
  # For a distinct pair (i != j), the reciprocal interaction summed over all
  # G != 0 is 2 * sum_{G in half} W(G) cos(G . r_ij).
  dw_recip_np = 2.0 * (
      np.asarray(ew.gweight_interlayer, dtype=np.float64)
      - np.asarray(ew.gweight_coplanar, dtype=np.float64)
  )
  gvecs_np = np.asarray(ew.gpoints, dtype=np.float64)
  lat_shifts_np = np.asarray(ew.lattice_displacements, dtype=np.float64)
  # Exact G = 0 difference per interlayer pair (with capacitor included):
  #   coplanar per-pair G=0:  -2 sqrt(pi) / (A alpha) = g0_coplanar_factor
  #   repulsive interlayer:   -g0_interlayer_factor
  #                         = -(2 sqrt(pi) / A) * (exp(-alpha^2 d^2)/alpha
  #                             + sqrt(pi) d erf(alpha d))
  # So dg0_pair -> 0 as d -> 0, and -> -2 pi d / A as alpha * d -> inf.
  dg0_pair_val = float(-ew.g0_interlayer_factor - ew.g0_coplanar_factor)

  def _pair_delta_v(coords: jnp.ndarray) -> jnp.ndarray:
    r_dtype = coords.dtype
    n_parts = coords.shape[0]
    diff_mic, _ = ew.dist_fn(coords, coords)  # (N, N, 2)
    shifts = jnp.asarray(lat_shifts_np, dtype=r_dtype)
    r_vec = diff_mic[None, :, :, :] + shifts[:, None, None, :]  # (M, N, N, 2)
    r_sq = jnp.sum(r_vec ** 2, axis=-1)
    r_safe = jnp.sqrt(jnp.maximum(r_sq, jnp.asarray(1e-24, dtype=r_dtype)))
    d_sq = jnp.asarray(d_val * d_val, dtype=r_dtype)
    r_d = jnp.sqrt(r_sq + d_sq)

    diag = jnp.eye(n_parts, dtype=r_dtype)
    off_diag = 1.0 - diag

    alpha_j = jnp.asarray(alpha, dtype=r_dtype)
    real_diff = jnp.sum(
        lax.erfc(alpha_j * r_d) / r_d
        - lax.erfc(alpha_j * r_safe) / r_safe,
        axis=0,
    )

    gvecs = jnp.asarray(gvecs_np, dtype=r_dtype)
    dw_recip = jnp.asarray(dw_recip_np, dtype=r_dtype)
    gr = jnp.einsum('gd,ijd->ijg', gvecs, diff_mic)
    recip_diff = jnp.einsum('ijg,g->ij', jnp.cos(gr), dw_recip)

    total = (
        real_diff
        + recip_diff
        + jnp.asarray(dg0_pair_val, dtype=r_dtype)
    ) * off_diag
    return jnp.asarray(inv_eps, dtype=r_dtype) * total

  return _pair_delta_v


def extract_fourier_2x2_potential_from_grid(
    h_bb_grid_ha: np.ndarray,
    h_tt_grid_ha: np.ndarray,
    t_bt_grid_ha: np.ndarray,
    primitive_lattice_bohr: geometry.Array,
    *,
    fourier_cutoff: int = 12,
    amp_tol_ha: float = 0.0,
) -> dict[str, Any]:
  """Extracts a compact half-space 2D Fourier table for a general 2x2 potential.

  Converts periodic 2D real-space grids ``(H_bb(r), H_tt(r), T_bt(r))`` (in the
  ``(bottom, top)`` spinor basis, Hartree units, evaluated on the uniform
  fractional grid ``r_{ij} = (i/N_1) a_1 + (j/N_2) a_2``) into a shared
  half-space ``(cos, sin)`` Fourier dictionary directly consumable by
  ``local_energy(..., fourier_2x2_potentials=...)``.

  Note: Ferreira & Fal'ko (arXiv:2103.06320v3, Eqs. S10-S21) write 2x2
  Hamiltonians in the ``(top, bottom)`` basis; map those to ``(bottom, top)``
  via ``H_bb = H_11``, ``H_tt = H_00``, ``T_bt = T_tb* = H_10``.
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice_bohr, name='primitive_lattice_bohr'
  )
  h_bb = np.asarray(h_bb_grid_ha, dtype=np.float64)
  h_tt = np.asarray(h_tt_grid_ha, dtype=np.float64)
  t_bt = np.asarray(t_bt_grid_ha, dtype=np.complex128)
  if h_bb.ndim != 2 or h_tt.shape != h_bb.shape or t_bt.shape != h_bb.shape:
    raise ValueError(
        'h_bb_grid_ha, h_tt_grid_ha, and t_bt_grid_ha must share the same 2D '
        f'grid shape, got {h_bb.shape}, {h_tt.shape}, {t_bt.shape}.'
    )
  n1, n2 = h_bb.shape
  cut = tmd_homobilayer.require_strict_int(
      fourier_cutoff, 'fourier_cutoff', min_value=1
  )
  if cut >= min(n1, n2) // 2:
    raise ValueError(
        f'fourier_cutoff={cut} must be < min(grid_shape)//2 ({min(n1, n2)//2}).'
    )
  if not (
      np.all(np.isfinite(h_bb))
      and np.all(np.isfinite(h_tt))
      and np.all(np.isfinite(t_bt))
  ):
    raise ValueError('Input 2x2 potential grids must be finite.')

  amp_tol_val = float(amp_tol_ha)
  if not math.isfinite(amp_tol_val) or amp_tol_val < 0.0:
    raise ValueError(
        f'amp_tol_ha must be finite and >= 0, got {amp_tol_ha!r}.'
    )

  n_pts = float(n1 * n2)
  b_prim = 2.0 * np.pi * np.linalg.inv(prim)  # rows are b_1, b_2 in Bohr^-1
  fft_bb = np.fft.fft2(h_bb) / n_pts
  fft_tt = np.fft.fft2(h_tt) / n_pts
  fft_t = np.fft.fft2(t_bt) / n_pts

  h_bb_const = float(np.real(fft_bb[0, 0]))
  h_tt_const = float(np.real(fft_tt[0, 0]))
  t_bt_const_re = float(np.real(fft_t[0, 0]))
  t_bt_const_im = float(np.imag(fft_t[0, 0]))

  g_list = []
  m_pairs = []
  bb_cos, bb_sin = [], []
  tt_cos, tt_sin = [], []
  t_cos_re, t_cos_im = [], []
  t_sin_re, t_sin_im = [], []
  mask_kept = np.zeros((n1, n2), dtype=bool)
  mask_kept[0, 0] = True

  for m1 in range(-cut, cut + 1):
    for m2 in range(-cut, cut + 1):
      if not ((m1 > 0) or (m1 == 0 and m2 > 0)):
        continue
      c_bb = fft_bb[m1 % n1, m2 % n2]
      c_tt = fft_tt[m1 % n1, m2 % n2]
      c_tp = fft_t[m1 % n1, m2 % n2]
      c_tm = fft_t[(-m1) % n1, (-m2) % n2]
      max_amp = max(2.0 * abs(c_bb), 2.0 * abs(c_tt), abs(c_tp) + abs(c_tm))
      if amp_tol_val > 0.0 and max_amp < amp_tol_val:
        continue
      mask_kept[m1 % n1, m2 % n2] = True
      mask_kept[(-m1) % n1, (-m2) % n2] = True
      g_list.append(m1 * b_prim[0] + m2 * b_prim[1])
      m_pairs.append((m1, m2))
      bb_cos.append(2.0 * float(np.real(c_bb)))
      bb_sin.append(-2.0 * float(np.imag(c_bb)))
      tt_cos.append(2.0 * float(np.real(c_tt)))
      tt_sin.append(-2.0 * float(np.imag(c_tt)))
      tc = c_tp + c_tm
      ts = 1.0j * (c_tp - c_tm)
      t_cos_re.append(float(np.real(tc)))
      t_cos_im.append(float(np.imag(tc)))
      t_sin_re.append(float(np.real(ts)))
      t_sin_im.append(float(np.imag(ts)))

  # Compute exact reconstruction accuracy on the input grid using the exact
  # retained Fourier modes (incorporating both fourier_cutoff and amp_tol_ha).
  rec_bb = np.real(np.fft.ifft2(np.where(mask_kept, fft_bb, 0.0) * n_pts))
  rec_tt = np.real(np.fft.ifft2(np.where(mask_kept, fft_tt, 0.0) * n_pts))
  rec_t = np.fft.ifft2(np.where(mask_kept, fft_t, 0.0) * n_pts)
  rms_err = float(
      max(
          np.sqrt(np.mean((h_bb - rec_bb) ** 2)),
          np.sqrt(np.mean((h_tt - rec_tt) ** 2)),
          np.sqrt(np.mean(np.abs(t_bt - rec_t) ** 2)),
      )
  )
  max_err = float(
      max(
          np.max(np.abs(h_bb - rec_bb)),
          np.max(np.abs(h_tt - rec_tt)),
          np.max(np.abs(t_bt - rec_t)),
      )
  )

  return {
      'gvecs': (
          np.asarray(g_list, dtype=np.float64)
          if g_list
          else np.zeros((0, 2), dtype=np.float64)
      ),
      'm_indices': (
          np.asarray(m_pairs, dtype=np.int64)
          if m_pairs
          else np.zeros((0, 2), dtype=np.int64)
      ),
      'h_bb_const': h_bb_const,
      'h_tt_const': h_tt_const,
      't_bt_const_re': t_bt_const_re,
      't_bt_const_im': t_bt_const_im,
      'h_bb_cos': np.asarray(bb_cos, dtype=np.float64),
      'h_bb_sin': np.asarray(bb_sin, dtype=np.float64),
      'h_tt_cos': np.asarray(tt_cos, dtype=np.float64),
      'h_tt_sin': np.asarray(tt_sin, dtype=np.float64),
      't_bt_cos_re': np.asarray(t_cos_re, dtype=np.float64),
      't_bt_cos_im': np.asarray(t_cos_im, dtype=np.float64),
      't_bt_sin_re': np.asarray(t_sin_re, dtype=np.float64),
      't_bt_sin_im': np.asarray(t_sin_im, dtype=np.float64),
      'fourier_rms_error_ha': rms_err,
      'fourier_max_error_ha': max_err,
  }


def _validate_fourier_gvecs_commensurate(
    gvecs: np.ndarray,
    lattice_bohr: np.ndarray,
    *,
    name: str = 'fourier_2x2_potentials',
    atol: float = 1e-6,
) -> np.ndarray:
  """Verifies every reciprocal vector ``G`` satisfies ``G . a_j in 2 pi Z``."""
  if gvecs.shape[0] == 0:
    return np.zeros((0, 2), dtype=int)
  frac = (gvecs @ lattice_bohr) / (2.0 * np.pi)
  m_int = np.rint(frac)
  if not np.allclose(frac, m_int, rtol=0.0, atol=atol):
    max_dev = float(np.max(np.abs(frac - m_int)))
    raise ValueError(
        f'{name} contains reciprocal vectors that are not commensurate with '
        f'the moire/simulation lattice (max fractional deviation '
        f'{max_dev:.3e} > {atol:g}); potential would violate periodic '
        'boundary conditions.'
    )
  return m_int.astype(int)


def _normalize_fourier_2x2_potential_dict(
    pot: Mapping[str, Any],
    *,
    name: str = 'fourier_2x2_potentials',
    conjugate_tunneling: bool = False,
) -> dict[str, Any]:
  """Validates and normalizes a Fourier 2x2 potential table to NumPy arrays."""
  if not isinstance(pot, Mapping):
    raise ValueError(f'{name} must be a mapping/dict, got {type(pot).__name__}.')
  gvecs = np.asarray(pot.get('gvecs', np.zeros((0, 2))), dtype=np.float64)
  if gvecs.ndim != 2 or gvecs.shape[1] != 2 or not np.all(np.isfinite(gvecs)):
    raise ValueError(
        f'{name}.gvecs must be a finite (M, 2) array, got shape {gvecs.shape}.'
    )
  m_len = gvecs.shape[0]

  def _real_vec(key: str) -> np.ndarray:
    if key not in pot or pot[key] is None:
      return np.zeros((m_len,), dtype=np.float64)
    arr = np.asarray(pot[key], dtype=np.float64)
    if arr.shape != (m_len,) or not np.all(np.isfinite(arr)):
      raise ValueError(
          f'{name}.{key} must be a finite ({m_len},) array, got {arr.shape}.'
      )
    return arr

  def _complex_vec(key_c: str, key_re: str, key_im: str) -> Tuple[np.ndarray, np.ndarray]:
    if key_c in pot and pot[key_c] is not None:
      arr = np.asarray(pot[key_c], dtype=np.complex128)
      if arr.shape != (m_len,) or not np.all(np.isfinite(arr)):
        raise ValueError(
            f'{name}.{key_c} must be a finite ({m_len},) complex array, '
            f'got {arr.shape}.'
        )
      return np.real(arr).copy(), np.imag(arr).copy()
    return _real_vec(key_re), _real_vec(key_im)

  h_bb_const = float(pot.get('h_bb_const', 0.0))
  h_tt_const = float(pot.get('h_tt_const', 0.0))
  if 't_bt_const' in pot and pot['t_bt_const'] is not None:
    tc0 = complex(pot['t_bt_const'])
    t_bt_const_re, t_bt_const_im = float(tc0.real), float(tc0.imag)
  else:
    t_bt_const_re = float(pot.get('t_bt_const_re', 0.0))
    t_bt_const_im = float(pot.get('t_bt_const_im', 0.0))
  for val, vname in (
      (h_bb_const, 'h_bb_const'),
      (h_tt_const, 'h_tt_const'),
      (t_bt_const_re, 't_bt_const_re'),
      (t_bt_const_im, 't_bt_const_im'),
  ):
    if not math.isfinite(val):
      raise ValueError(f'{name}.{vname} must be finite, got {val}.')

  h_bb_cos = _real_vec('h_bb_cos')
  h_bb_sin = _real_vec('h_bb_sin')
  h_tt_cos = _real_vec('h_tt_cos')
  h_tt_sin = _real_vec('h_tt_sin')
  t_cos_re, t_cos_im = _complex_vec('t_bt_cos', 't_bt_cos_re', 't_bt_cos_im')
  t_sin_re, t_sin_im = _complex_vec('t_bt_sin', 't_bt_sin_re', 't_bt_sin_im')

  do_conj = bool(pot.get('conjugate_tunneling', False)) ^ bool(conjugate_tunneling)
  if do_conj:
    t_bt_const_im = -t_bt_const_im
    t_cos_im = -t_cos_im
    t_sin_im = -t_sin_im

  return {
      'gvecs': gvecs,
      'h_bb_const': h_bb_const,
      'h_tt_const': h_tt_const,
      't_bt_const_re': t_bt_const_re,
      't_bt_const_im': t_bt_const_im,
      'h_bb_cos': h_bb_cos,
      'h_bb_sin': h_bb_sin,
      'h_tt_cos': h_tt_cos,
      'h_tt_sin': h_tt_sin,
      't_bt_cos_re': t_cos_re,
      't_bt_cos_im': t_cos_im,
      't_bt_sin_re': t_sin_re,
      't_bt_sin_im': t_sin_im,
  }


def _resolve_channel_fourier_2x2_potentials(
    counts: Tuple[int, ...],
    fourier_2x2_potentials: Any,
    time_reversal_spin_down: bool,
) -> list[Tuple[int, int, dict[str, Any]]]:
  """Resolves ``(start, end, normalized_pot)`` slices for each occupied channel."""
  if isinstance(fourier_2x2_potentials, Mapping):
    per_ch = [
        (
            _normalize_fourier_2x2_potential_dict(
                fourier_2x2_potentials,
                name='fourier_2x2_potentials',
                conjugate_tunneling=(
                    bool(time_reversal_spin_down) and (ch_idx % 2 == 1)
                ),
            )
            if n_ch > 0
            else None
        )
        for ch_idx, n_ch in enumerate(counts)
    ]
  else:
    seq = list(fourier_2x2_potentials)
    if len(seq) != len(counts):
      raise ValueError(
          'fourier_2x2_potentials must be a single dict or a sequence of '
          f'len(nspins)={len(counts)} dicts, got length {len(seq)}.'
      )
    per_ch = []
    for ch_idx, (n_ch, item) in enumerate(zip(counts, seq)):
      if n_ch == 0:
        per_ch.append(None)
        continue
      if item is None:
        raise ValueError(
            f'fourier_2x2_potentials[{ch_idx}] is None for occupied channel '
            f'with nspins[{ch_idx}]={n_ch}.'
        )
      per_ch.append(
          _normalize_fourier_2x2_potential_dict(
              item,
              name=f'fourier_2x2_potentials[{ch_idx}]',
              conjugate_tunneling=False,
          )
      )

  slices = []
  offset = 0
  for n_ch, pot in zip(counts, per_ch):
    if n_ch > 0:
      assert pot is not None
      slices.append((offset, offset + n_ch, pot))
      offset += n_ch
  return slices


def evaluate_fourier_2x2_potential(
    coords: jnp.ndarray,
    pot: Mapping[str, Any],
    vz_val: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Evaluates ``(H_bb(r), H_tt(r), T_bt(r))`` from a normalized Fourier table."""
  r_dtype = coords.dtype
  c_dtype = jnp.result_type(r_dtype, jnp.complex64)
  n_pts = coords.shape[0]
  half_vz = jnp.asarray(0.5 * vz_val, dtype=r_dtype)
  h_bb = jnp.full(
      (n_pts,),
      jnp.asarray(pot['h_bb_const'], dtype=r_dtype) + half_vz,
      dtype=r_dtype,
  )
  h_tt = jnp.full(
      (n_pts,),
      jnp.asarray(pot['h_tt_const'], dtype=r_dtype) - half_vz,
      dtype=r_dtype,
  )
  t_bt = jnp.full(
      (n_pts,),
      jnp.asarray(pot['t_bt_const_re'], dtype=r_dtype)
      + 1.0j * jnp.asarray(pot['t_bt_const_im'], dtype=r_dtype),
      dtype=c_dtype,
  )
  gvecs_np = pot['gvecs']
  if gvecs_np.shape[0] > 0:
    gvecs = jnp.asarray(gvecs_np, dtype=r_dtype)
    phases = coords @ gvecs.T  # (n_pts, M)
    cos_p = jnp.cos(phases)
    sin_p = jnp.sin(phases)
    h_bb = (
        h_bb
        + cos_p @ jnp.asarray(pot['h_bb_cos'], dtype=r_dtype)
        + sin_p @ jnp.asarray(pot['h_bb_sin'], dtype=r_dtype)
    )
    h_tt = (
        h_tt
        + cos_p @ jnp.asarray(pot['h_tt_cos'], dtype=r_dtype)
        + sin_p @ jnp.asarray(pot['h_tt_sin'], dtype=r_dtype)
    )
    t_re = (
        cos_p @ jnp.asarray(pot['t_bt_cos_re'], dtype=r_dtype)
        + sin_p @ jnp.asarray(pot['t_bt_sin_re'], dtype=r_dtype)
    )
    t_im = (
        cos_p @ jnp.asarray(pot['t_bt_cos_im'], dtype=r_dtype)
        + sin_p @ jnp.asarray(pot['t_bt_sin_im'], dtype=r_dtype)
    )
    t_bt = t_bt + t_re + 1.0j * t_im
  return h_bb, h_tt, t_bt


def solve_fourier_2x2_single_particle_bands(
    primitive_lattice_bohr: geometry.Array,
    kpoints_bohr_inv: np.ndarray,
    fourier_2x2_potential: Mapping[str, Any],
    *,
    mass: float = 1.0,
    mass_tensor: Optional[Any] = None,
    k_plus: Sequence[float] | np.ndarray = (0.0, 0.0),
    k_minus: Sequence[float] | np.ndarray = (0.0, 0.0),
    twist_momentum: Sequence[float] | np.ndarray = (0.0, 0.0),
    displacement_field: float = 0.0,
    conjugate_tunneling: bool = False,
    pw_cutoff: int = 6,
    num_bands: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Diagonalizes a general anisotropic 2x2 Fourier continuum Hamiltonian.

  Supports arbitrary 2D primitive lattices (including strained moire cells),
  2x2 SPD effective mass tensors, arbitrary ``K_+/-`` / ``k_s`` shifts, and
  multi-harmonic complex 2x2 potentials (such as Ferreira & Fal'ko Eqs. S10-S21).

  Returns:
    ``(energies_hartree, eigvecs, g_list)`` with shapes ``(n_k, num_bands)``,
    ``(n_k, 2, n_pw, num_bands)`` (axis 1: 0=bottom, 1=top), and ``(n_pw, 2)``.
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice_bohr, name='primitive_lattice_bohr'
  )
  pw_cutoff = tmd_homobilayer.require_strict_int(
      pw_cutoff, 'pw_cutoff', min_value=0
  )
  num_bands = tmd_homobilayer.require_strict_int(
      num_bands, 'num_bands', min_value=1
  )
  pot = _normalize_fourier_2x2_potential_dict(
      fourier_2x2_potential, conjugate_tunneling=conjugate_tunneling
  )
  if mass_tensor is not None:
    m_mat = geometry.validate_mass_tensor_2d(mass_tensor, name='mass_tensor')
    m_inv = np.linalg.inv(m_mat)
  else:
    m_val = float(mass)
    if not math.isfinite(m_val) or m_val <= 0.0:
      raise ValueError(f'mass must be finite and positive, got {mass}.')
    m_inv = (1.0 / m_val) * np.eye(2, dtype=np.float64)

  kp = np.asarray(k_plus, dtype=np.float64)
  km = np.asarray(k_minus, dtype=np.float64)
  ks = np.asarray(twist_momentum, dtype=np.float64)
  vz = float(displacement_field)
  b_prim = 2.0 * np.pi * np.linalg.inv(prim)  # rows b_1, b_2
  b_prim_inv = np.linalg.inv(b_prim)

  # Map Fourier modes to integer Miller indices (dm1, dm2) on b_prim.
  c_bb_map: dict[Tuple[int, int], complex] = {(0, 0): complex(pot['h_bb_const'] + 0.5 * vz)}
  c_tt_map: dict[Tuple[int, int], complex] = {(0, 0): complex(pot['h_tt_const'] - 0.5 * vz)}
  c_bt_map: dict[Tuple[int, int], complex] = {
      (0, 0): complex(pot['t_bt_const_re'], pot['t_bt_const_im'])
  }
  gvecs = pot['gvecs']
  if gvecs.shape[0] > 0:
    m_int = _validate_fourier_gvecs_commensurate(
        gvecs, prim, name='fourier_2x2_potential'
    )
    for idx in range(gvecs.shape[0]):
      dm = (int(m_int[idx, 0]), int(m_int[idx, 1]))
      dm_neg = (-dm[0], -dm[1])
      cbb_p = 0.5 * (pot['h_bb_cos'][idx] - 1.0j * pot['h_bb_sin'][idx])
      ctt_p = 0.5 * (pot['h_tt_cos'][idx] - 1.0j * pot['h_tt_sin'][idx])
      t_c = complex(pot['t_bt_cos_re'][idx], pot['t_bt_cos_im'][idx])
      t_s = complex(pot['t_bt_sin_re'][idx], pot['t_bt_sin_im'][idx])
      cbt_p = 0.5 * (t_c - 1.0j * t_s)
      cbt_m = 0.5 * (t_c + 1.0j * t_s)
      c_bb_map[dm] = c_bb_map.get(dm, 0.0j) + cbb_p
      c_bb_map[dm_neg] = c_bb_map.get(dm_neg, 0.0j) + np.conj(cbb_p)
      c_tt_map[dm] = c_tt_map.get(dm, 0.0j) + ctt_p
      c_tt_map[dm_neg] = c_tt_map.get(dm_neg, 0.0j) + np.conj(ctt_p)
      c_bt_map[dm] = c_bt_map.get(dm, 0.0j) + cbt_p
      c_bt_map[dm_neg] = c_bt_map.get(dm_neg, 0.0j) + cbt_m

  ns_list = [
      (n1, n2)
      for n1 in range(-pw_cutoff, pw_cutoff + 1)
      for n2 in range(-pw_cutoff, pw_cutoff + 1)
  ]
  n_pw = len(ns_list)
  g_list = np.asarray(
      [n1 * b_prim[0] + n2 * b_prim[1] for n1, n2 in ns_list], dtype=np.float64
  )

  # Prebuild k-independent potential matrix blocks in the plane-wave basis.
  v_bb = np.zeros((n_pw, n_pw), dtype=np.complex128)
  v_tt = np.zeros((n_pw, n_pw), dtype=np.complex128)
  v_bt = np.zeros((n_pw, n_pw), dtype=np.complex128)
  for p_idx, (p1, p2) in enumerate(ns_list):
    for q_idx, (q1, q2) in enumerate(ns_list):
      dm = (p1 - q1, p2 - q2)
      if dm in c_bb_map:
        v_bb[p_idx, q_idx] = c_bb_map[dm]
      if dm in c_tt_map:
        v_tt[p_idx, q_idx] = c_tt_map[dm]
      if dm in c_bt_map:
        v_bt[p_idx, q_idx] = c_bt_map[dm]

  kpts = np.asarray(kpoints_bohr_inv, dtype=np.float64)
  if kpts.ndim == 1:
    kpts = kpts[None, :]
  evals = np.zeros((kpts.shape[0], num_bands), dtype=np.float64)
  evecs = np.zeros((kpts.shape[0], 2, n_pw, num_bands), dtype=np.complex128)

  for idx, k in enumerate(kpts):
    h_mat = np.zeros((2 * n_pw, 2 * n_pw), dtype=np.complex128)
    h_mat[:n_pw, :n_pw] = v_bb
    h_mat[n_pw:, n_pw:] = v_tt
    h_mat[:n_pw, n_pw:] = v_bt
    h_mat[n_pw:, :n_pw] = v_bt.conj().T

    kb_vec = k[None, :] + g_list - kp[None, :] + ks[None, :]
    kt_vec = k[None, :] + g_list - km[None, :] + ks[None, :]
    ke_b = 0.5 * np.einsum('ni,ij,nj->n', kb_vec, m_inv, kb_vec)
    ke_t = 0.5 * np.einsum('ni,ij,nj->n', kt_vec, m_inv, kt_vec)
    diag_idx = np.arange(n_pw)
    h_mat[diag_idx, diag_idx] += ke_b
    h_mat[n_pw + diag_idx, n_pw + diag_idx] += ke_t
    h_mat = 0.5 * (h_mat + h_mat.conj().T)

    w, v = np.linalg.eigh(h_mat)
    evals[idx] = w[:num_bands]
    evecs[idx, 0] = v[:n_pw, :num_bands]
    evecs[idx, 1] = v[n_pw:, :num_bands]
  return evals, evecs, g_list


def make_exact_noninteracting_fourier_2x2_slater_fn(
    primitive_lattice_bohr: geometry.Array,
    sim_lattice_bohr: geometry.Array,
    nspins: Sequence[int],
    fourier_2x2_potentials: Any,
    *,
    mass: Union[float, Sequence[float]] = 1.0,
    mass_tensor: Optional[Any] = None,
    k_plus: Any = (0.0, 0.0),
    k_minus: Any = (0.0, 0.0),
    twist_momentum: Sequence[float] | np.ndarray = (0.0, 0.0),
    displacement_field: float = 0.0,
    time_reversal_spin_down: bool = True,
    pw_cutoff: int = 5,
) -> Tuple[Callable, float]:
  """Builds an exact continuous-spin Slater eigenstate for a general 2x2 Fourier H.

  Supports multi-valley ``nspins`` (arbitrary length >= 1), per-channel
  anisotropic 2x2 mass tensors, per-channel momentum shifts, and per-channel
  general 2D Fourier 2x2 potentials. Satisfies exact zero variance
  ``E_loc(R, S) == exact_energy_hartree`` when Coulomb interactions are off.
  """
  counts = _resolve_channel_counts(nspins)
  n_tot = sum(counts)
  pw_cutoff = tmd_homobilayer.require_strict_int(
      pw_cutoff, 'pw_cutoff', min_value=0
  )
  ch_slices = _resolve_channel_fourier_2x2_potentials(
      counts, fourier_2x2_potentials, time_reversal_spin_down
  )
  l_mats_np = _resolve_particle_inv_sqrt_mass_matrices(counts, mass, mass_tensor)
  k_bar_np, dk_np = _resolve_particle_k_shifts(
      counts, k_plus, k_minus, twist_momentum, time_reversal_spin_down
  )
  mbz_kpts = tmd_homobilayer.make_supercell_mbz_kpoints(
      primitive_lattice_bohr, sim_lattice_bohr
  )

  blocks_data = []
  total_energy = 0.0
  for start, end, pot in ch_slices:
    count = end - start
    # Recover channel mass tensor M = (L L^T)^{-1} and per-layer K shifts + k_s.
    l_ch = l_mats_np[start]
    m_ch = np.linalg.inv(l_ch @ l_ch.T)
    ks_np = np.asarray(twist_momentum, dtype=np.float64)
    kp_ch = k_bar_np[start] + dk_np[start] + ks_np
    km_ch = k_bar_np[start] - dk_np[start] + ks_np
    k_sel = np.asarray(
        [mbz_kpts[i % len(mbz_kpts)] for i in range(count)], dtype=np.float64
    )
    b_sel = [i // len(mbz_kpts) for i in range(count)]
    max_b = max(b_sel) + 1
    evals, evecs, g_list = solve_fourier_2x2_single_particle_bands(
        primitive_lattice_bohr,
        k_sel,
        pot,
        mass_tensor=m_ch,
        k_plus=kp_ch,
        k_minus=km_ch,
        twist_momentum=ks_np,
        displacement_field=displacement_field,
        conjugate_tunneling=False,  # already applied by _resolve_channel_fourier_2x2_potentials
        pw_cutoff=pw_cutoff,
        num_bands=max_b,
    )
    kg_all = k_sel[:, None, :] + g_list[None, :, :]
    c_b = np.stack([evecs[j, 0, :, b_sel[j]] for j in range(count)], axis=0)
    c_t = np.stack([evecs[j, 1, :, b_sel[j]] for j in range(count)], axis=0)
    total_energy += float(sum(evals[j, b_sel[j]] for j in range(count)))
    blocks_data.append((count, kg_all, c_b, c_t))

  def signed_network(params, pos, spins, atoms, charges):
    del params, atoms, charges
    coords = jnp.reshape(pos, (n_tot, 2))
    r_dtype = coords.dtype
    c_dtype = jnp.result_type(r_dtype, jnp.complex64)
    orbitals = []
    offset = 0
    for count, kg_np, cb_np, ct_np in blocks_data:
      r_ch = coords[offset : offset + count]
      s_ch = spins[offset : offset + count]
      offset += count
      kg = jnp.asarray(kg_np, dtype=r_dtype)
      cb = jnp.asarray(cb_np, dtype=c_dtype)
      ct = jnp.asarray(ct_np, dtype=c_dtype)
      phase = jnp.einsum('id,jpd->ijp', r_ch, kg)
      pw = jnp.cos(phase) + 1.0j * jnp.sin(phase)
      phi_b = jnp.einsum('ijp,jp->ij', pw, cb)
      phi_t = jnp.einsum('ijp,jp->ij', pw, ct)
      eb = jnp.cos(s_ch) + 1.0j * jnp.sin(s_ch)
      et = jnp.cos(s_ch) - 1.0j * jnp.sin(s_ch)
      mat = phi_b * eb[:, None] + phi_t * et[:, None]
      orbitals.append(mat[None, :, :])
    return network_blocks.logdet_matmul(orbitals)

  return signed_network, total_energy


def local_energy(
    f: networks.FermiNetLike,
    charges: jnp.ndarray,
    nspins: Sequence[int],
    use_scan: bool = False,
    ndim: int = 2,
    complex_output: bool = True,
    laplacian_method: str = 'folx',
    states: int = 0,
    state_specific: bool = False,
    pp_type: str = 'ccecp',
    pp_symbols: Sequence[str] | None = None,
    # 2x2 moire continuum parameters below.
    lattice: Optional[geometry.Array] = None,
    moire_lattice: Optional[geometry.Array] = None,
    mass: Union[float, Sequence[float]] = 0.62,
    mass_tensor: Optional[Any] = None,
    k_plus: Optional[Any] = None,
    k_minus: Optional[Any] = None,
    twist_momentum: Sequence[float] | np.ndarray = (0.0, 0.0),
    v_moire: ScalarOrSequence = 0.0,
    delta: ScalarOrSequence = 0.0,
    w_tunnel: ScalarOrSequence = 0.0,
    fourier_2x2_potentials: Optional[Any] = None,
    displacement_field: float = 0.0,
    dielectric_constant: float = 10.0,
    interlayer_distance: float = 0.0,
    ewald_gmax: int = 100,
    nlatvec: int = 1,
    ewald_alpha: Optional[float] = None,
    include_coulomb: bool = True,
    include_madelung: bool = True,
    time_reversal_spin_down: bool = True,
) -> hamiltonian.LocalEnergy:
  """Creates the local energy callable for a 2x2 layer-pseudospin moire model.

  Conforms to ``ferminet.hamiltonian.MakeLocalEnergy`` and is invoked from
  ``ferminet.train`` when
  ``cfg.system.make_local_energy_fn = 'ferminet.moire.spinor_hamiltonian.local_energy'``.

  Args:
    f: Continuous-spin wavefunction ``(params, pos, spins, atoms, charges) ->
      (phase, logabs)``, where ``data.spins`` holds the continuous layer-spin
      angles ``s_i in [0, 2 pi)``.
    charges: Nuclear charges (unused; continuum model).
    nspins: Physical spin/valley particle counts ``(N_up, N_dn)`` (or
      ``(N_up,)``).
    use_scan: Use ``lax.scan`` instead of ``lax.fori_loop`` when
      ``laplacian_method='default'``.
    ndim: Spatial dimension (must be 2).
    complex_output: Must be True (2x2 spinor continuum model is complex).
    laplacian_method: ``'folx'`` (default; single forward-Laplacian pass) or
      ``'default'``.
    states: Excited state count (currently must be 0).
    state_specific: Excited state penalty flag (must be False).
    pp_type: Unused.
    pp_symbols: Must be None.
    lattice: ``(2, 2)`` simulation supercell matrix (columns are ``L_1, L_2``)
      in Bohr.
    moire_lattice: ``(2, 2)`` primitive triangular moire lattice matrix
      (columns are ``l_1, l_2``) in Bohr. Defaults to ``lattice``.
    mass: Effective carrier mass in units of ``m_0`` (scalar or per-channel
      length-``len(nspins)`` sequence).
    k_plus: Optional ``(2,)`` bottom-layer momentum shift ``K_+`` in
      ``Bohr^-1``. Defaults to ``(g_1 + g_2) / 3`` from ``moire_lattice``.
    k_minus: Optional ``(2,)`` top-layer momentum shift ``K_-`` in ``Bohr^-1``.
      Defaults to ``(g_1 + g_6) / 3`` from ``moire_lattice``.
    twist_momentum: Optional ``(2,)`` supercell twist momentum ``k_s`` in
      ``Bohr^-1`` for twisted boundary conditions / flux insertion.
    v_moire: Intralayer moire potential amplitude ``V`` in Hartree (scalar for
      1st shell, or length-2 tuple ``(V_1, V_2)`` for 1st + 2nd C3 shells).
    delta: Intralayer moire potential phase ``delta`` in radians (scalar or
      matching tuple ``(delta_1, delta_2)``).
    w_tunnel: Interlayer tunneling amplitude ``w`` in Hartree (scalar for 1st
      harmonic, or length-2 tuple ``(w_1, w_2)`` for 1st + 2nd harmonics).
    displacement_field: Vertical displacement field ``V_z`` in Hartree, adding
      ``+V_z / 2`` on bottom layer and ``-V_z / 2`` on top layer.
    dielectric_constant: Relative dielectric constant ``epsilon > 0``.
    interlayer_distance: Optional interlayer separation ``d >= 0`` in Bohr.
      ``0.0`` (default) uses coplanar 2D Coulomb as in Li et al. (2025);
      ``d > 0`` evaluates exact layer-resolved intra-/inter-layer Coulomb using
      ``sigma_i^z sigma_j^z``.
    ewald_gmax: Reciprocal-space cutoff for 2D Parry Ewald summation.
    nlatvec: Real-space shell cutoff for 2D Parry Ewald summation.
    ewald_alpha: Optional Ewald splitting parameter in ``Bohr^-1``.
    include_coulomb: If False, omits two-body Coulomb interaction (useful for
      exact non-interacting band/eigenstate benchmarks).
    include_madelung: If True (default, matching Li et al. 2025 QMC), includes
      the ``(N / 2) v_M`` image self-interaction constant in Ewald energy. If
      False, subtracts ``(N / 2) v_M`` to match raw ED convention.
    time_reversal_spin_down: If True (default), spin-down particles obey
      ``H_dn(r) = H_up*(r)`` (Eq. (1) of Li et al. 2025 SI).

  Returns:
    ``LocalEnergy`` callable ``(params, key, data) -> (e_loc, None)``.
  """
  del charges, pp_type
  if ndim != 2:
    raise ValueError(f'2x2 moire Hamiltonian requires ndim=2, got ndim={ndim}.')
  if not complex_output:
    raise ValueError(
        '2x2 layer-pseudospin moire Hamiltonian requires complex_output=True.'
    )
  if states != 0 or state_specific:
    raise NotImplementedError(
        'Excited-state mode is not yet implemented for spinor_hamiltonian.'
    )
  if pp_symbols:
    raise ValueError(
        'Pseudopotentials are not supported in the continuum moire model.'
    )
  if lattice is None:
    raise ValueError('Simulation supercell `lattice` must be provided.')

  sim_lat = geometry.validate_lattice_2d(lattice, name='lattice')
  prim_lat = (
      sim_lat
      if moire_lattice is None
      else geometry.validate_lattice_2d(moire_lattice, name='moire_lattice')
  )
  geometry.validate_commensurate(prim_lat, sim_lat)

  counts = _resolve_channel_counts(nspins)
  spin_up_mask_np = _resolve_spin_up_mask(counts)
  n_tot = sum(counts)

  vz_val = float(displacement_field)
  if not math.isfinite(vz_val):
    raise ValueError(
        f'displacement_field must be finite, got {displacement_field}.'
    )
  d_val = float(interlayer_distance)
  if not math.isfinite(d_val) or d_val < 0.0:
    raise ValueError(
        f'interlayer_distance must be finite and >= 0, got {interlayer_distance}.'
    )

  if fourier_2x2_potentials is not None:
    fourier_channel_slices = _resolve_channel_fourier_2x2_potentials(
        counts, fourier_2x2_potentials, time_reversal_spin_down
    )
    for slice_idx, (_, _, pot_dict) in enumerate(fourier_channel_slices):
      _validate_fourier_gvecs_commensurate(
          pot_dict['gvecs'],
          prim_lat,
          name=f'fourier_2x2_potentials[slice {slice_idx}]',
      )
    kp_resolved = (
        np.zeros(2, dtype=np.float64)
        if k_plus is None
        else np.asarray(k_plus, dtype=np.float64)
    )
    km_resolved = (
        np.zeros(2, dtype=np.float64)
        if k_minus is None
        else np.asarray(k_minus, dtype=np.float64)
    )
    v_shells = ()
    delta_shells = ()
    w_shells = ()
    g_intra_shells_np = []
    g_tunnel_shells_np = []
  else:
    fourier_channel_slices = None
    g_all_np, default_kp, default_km = (
        tmd_homobilayer.moire_reciprocal_vectors_and_kpoints(prim_lat)
    )
    g_intra_2_np, g_tunnel_2_np = tmd_homobilayer.moire_second_shell_gvectors(
        g_all_np
    )
    kp_resolved = (
        default_kp if k_plus is None else np.asarray(k_plus, dtype=np.float64)
    )
    km_resolved = (
        default_km if k_minus is None else np.asarray(k_minus, dtype=np.float64)
    )
    v_shells = _normalize_shell_tuple(v_moire, 'v_moire', max_shells=2)
    delta_shells = _normalize_shell_tuple(delta, 'delta', max_shells=2)
    if len(delta_shells) == 1 and len(v_shells) > 1:
      delta_shells = delta_shells * len(v_shells)
    if len(delta_shells) != len(v_shells):
      raise ValueError(
          f'Length mismatch between v_moire ({len(v_shells)}) and '
          f'delta ({len(delta_shells)}).'
      )
    w_shells = _normalize_shell_tuple(w_tunnel, 'w_tunnel', max_shells=2)
    g_intra_shells_np = [
        g_all_np[[0, 2, 4]],  # g_1, g_3, g_5
        g_intra_2_np,
    ][: len(v_shells)]
    g_tunnel_1_np = np.stack(
        [np.zeros(2, dtype=np.float64), g_all_np[1], g_all_np[2]], axis=0
    )
    g_tunnel_shells_np = [g_tunnel_1_np, g_tunnel_2_np][: len(w_shells)]

  ke_fn = local_spinor_kinetic_energy(
      f=f,
      nspins=counts,
      mass=mass,
      mass_tensor=mass_tensor,
      k_plus=kp_resolved,
      k_minus=km_resolved,
      twist_momentum=twist_momentum,
      time_reversal_spin_down=time_reversal_spin_down,
      laplacian_method=laplacian_method,
      use_scan=use_scan,
  )

  ewald_gmax = tmd_homobilayer.require_strict_int(
      ewald_gmax, 'ewald_gmax', min_value=1
  )
  nlatvec = tmd_homobilayer.require_strict_int(
      nlatvec, 'nlatvec', min_value=0
  )
  # Ewald Coulomb setup.
  if include_coulomb:
    ewald_coplanar = ewald.BilayerEwaldSum(
        lattice=sim_lat,
        nspins=(n_tot, 0),
        interlayer_distance=0.0,
        dielectric_constant=float(dielectric_constant),
        ewald_gmax=ewald_gmax,
        nlatvec=nlatvec,
        alpha=ewald_alpha,
        include_capacitor=False,
        allow_charged_capacitor=True,
        same_charge_valleys=True,
    )
    if not include_madelung:
      ewald_single = ewald.BilayerEwaldSum(
          lattice=sim_lat,
          nspins=(1, 0),
          interlayer_distance=0.0,
          dielectric_constant=float(dielectric_constant),
          ewald_gmax=ewald_gmax,
          nlatvec=nlatvec,
          alpha=ewald_alpha,
          include_capacitor=False,
          allow_charged_capacitor=True,
          same_charge_valleys=True,
      )
      # ewald_single.energy(0) == 0.5 * v_M / eps, so total Madelung is
      # N * ewald_single.energy(0) = (N / 2) * v_M / eps.
      madelung_shift_val = float(
          n_tot * float(ewald_single.energy(np.zeros(2, dtype=np.float64)))
      )
    else:
      madelung_shift_val = 0.0
    pair_dv_fn = (
        _make_layer_resolved_coulomb_diff_fn(
            lattice=sim_lat,
            interlayer_distance=d_val,
            dielectric_constant=float(dielectric_constant),
            ewald_gmax=ewald_gmax,
            nlatvec=nlatvec,
            ewald_alpha=ewald_alpha,
        )
        if d_val > 0.0 and n_tot > 1
        else None
    )
  else:
    ewald_coplanar = None
    madelung_shift_val = 0.0
    pair_dv_fn = None

  def _e_l(
      params: networks.ParamTree,
      key: jax.Array,
      data: networks.FermiNetData,
  ) -> Tuple[jnp.ndarray, None]:
    del key
    pos = data.positions
    spins = data.spins
    r_dtype = pos.dtype
    c_dtype = jnp.result_type(r_dtype, jnp.complex64)
    coords = jnp.reshape(pos, (n_tot, 2))

    # 1. Exact one-pass kinetic energy (with K_+, K_-, k_s, spin-orbit coupling).
    t_loc = ke_fn(params, data)

    # 2. Exact 2x2 intralayer moire potential + interlayer tunneling via VJP.
    g_s = continuous_spin_logpsi_grad(
        f, params, pos, spins, data.atoms, data.charges
    )
    p_b, p_t, s_plus, s_minus = _pauli_ratios_from_grad_s(g_s, spins)

    if fourier_channel_slices is not None:
      db_parts = []
      dt_parts = []
      off_parts = []
      for start, end, pot in fourier_channel_slices:
        db_ch, dt_ch, off_ch = evaluate_fourier_2x2_potential(
            coords[start:end], pot, vz_val=vz_val
        )
        db_parts.append(db_ch)
        dt_parts.append(dt_ch)
        off_parts.append(off_ch)
      delta_b = jnp.concatenate(db_parts, axis=0)
      delta_t = jnp.concatenate(dt_parts, axis=0)
      delta_t_off = jnp.concatenate(off_parts, axis=0)
    else:
      half_vz = jnp.asarray(0.5 * vz_val, dtype=r_dtype)
      delta_b = jnp.full((n_tot,), half_vz, dtype=r_dtype)
      delta_t = jnp.full((n_tot,), -half_vz, dtype=r_dtype)
      for v_amp, d_ph, g_np in zip(v_shells, delta_shells, g_intra_shells_np):
        if v_amp == 0.0:
          continue
        g_arr = jnp.asarray(g_np, dtype=r_dtype)
        gr = coords @ g_arr.T  # (N, 3)
        v_j = jnp.asarray(-2.0 * v_amp, dtype=r_dtype)
        d_j = jnp.asarray(d_ph, dtype=r_dtype)
        delta_b = delta_b + v_j * jnp.sum(jnp.cos(gr + d_j), axis=-1)
        delta_t = delta_t + v_j * jnp.sum(jnp.cos(gr - d_j), axis=-1)

      delta_t_off = jnp.zeros((n_tot,), dtype=c_dtype)
      for w_amp, g_np in zip(w_shells, g_tunnel_shells_np):
        if w_amp == 0.0:
          continue
        g_arr = jnp.asarray(g_np, dtype=r_dtype)
        gr = coords @ g_arr.T  # (N, 3)
        phase_sum = jnp.sum(jnp.cos(gr) + 1.0j * jnp.sin(gr), axis=-1)
        delta_t_off = delta_t_off + jnp.asarray(w_amp, dtype=r_dtype) * phase_sum

      if time_reversal_spin_down and not np.all(spin_up_mask_np):
        spin_up_mask = jnp.asarray(spin_up_mask_np)
        delta_t_off = jnp.where(spin_up_mask, delta_t_off, jnp.conj(delta_t_off))

    v_2x2 = jnp.sum(
        delta_b * p_b
        + delta_t * p_t
        + delta_t_off * s_plus
        + jnp.conj(delta_t_off) * s_minus
    )

    # 3. Two-body Coulomb interaction.
    if ewald_coplanar is not None:
      v_coul = ewald_coplanar.energy(pos) - jnp.asarray(
          madelung_shift_val, dtype=r_dtype
      )
      if pair_dv_fn is not None:
        # Exact sigma_i^z sigma_j^z Psi / Psi = -(d^2 log Psi / ds_i ds_j + g_i g_j).
        # Compute real and imaginary Jacobian blocks in a single jacfwd pass.
        def _grad_s_parts(s):
          gs_val = continuous_spin_logpsi_grad(
              f, params, pos, s, data.atoms, data.charges
          )
          return jnp.real(gs_val), jnp.imag(gs_val)

        h_s_re, h_s_im = jax.jacfwd(_grad_s_parts)(spins)
        h_s = h_s_re + 1.0j * h_s_im
        sz_sz = -(h_s + g_s[:, None] * g_s[None, :])
        dv_mat = pair_dv_fn(coords)
        v_coul = v_coul + 0.5 * jnp.sum(0.5 * (1.0 - sz_sz) * dv_mat)
    else:
      v_coul = jnp.asarray(0.0, dtype=r_dtype)

    return t_loc + v_2x2 + v_coul, None

  return _e_l
