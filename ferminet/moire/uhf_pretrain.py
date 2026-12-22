"""2D periodic plane-wave Unrestricted Hartree-Fock (UHF) solver and pretraining.

Provides a real-orbital collinear 2D plane-wave Unrestricted Hartree-Fock (UHF)
solver on the simulation supercell and a pure-JAX ``pmap``-compatible orbital
pretraining routine for periodic 2D moire / bilayer / two-valley continuum
Hamiltonians (as well as homogeneous 2D periodic electron gases).

Key design guarantees:
  1. **Exact Continuum/Grid Equivalence (Nyquist-Excluded Plane-Wave Basis):**
     Variational optimization and Fourier orbital export share the exact same
     open-interior plane-wave basis ``|m_1| < N_1 / 2, |m_2| < N_2 / 2`` on an
     even ``(N_1, N_2)`` supercell grid. Excluding Nyquist lines eliminates
     ``+-N/2`` sign ambiguity on oblique lattices and anisotropic mass tensors
     and ensures discrete grid overlaps and kinetic energies match continuous
     supercell integrals to machine precision.
  2. **Harmonic-Aware Rectangular Grid Selection:** When ``pretrain.grid_n`` is
     ``None``, ``(N_1, N_2)`` is chosen directly from the integer winding
     indices of all active external moire reciprocal vectors in the simulation
     reciprocal basis plus directional supercell extents so every supplied moire
     harmonic lies strictly below Nyquist along both axes.
  3. **Supercell Representability Guard:** Verifies that single-particle network
     features can distinguish supercell translations when ``N_cells > 1``
     (requiring either ``primitive_lattice=None`` so ``ae`` uses ``sim_lattice``
     or ``include_supercell_ae=True`` alongside ``primitive_lattice``).
  4. **Explicit Convergence Diagnostics:** Records L-BFGS-B convergence status,
     iteration count, termination message, and ``L_inf`` projected gradient
     residual on ``MoirePlaneWaveUHF``, emitting a warning if optimization stops
     before full convergence. Note that the solver optimizes real collinear UHF
     orbitals; when ``network.complex=True``, complex network orbitals are
     pretrained toward real UHF targets with zero imaginary part.
"""

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

from absl import logging
import chex
from ferminet import constants
from ferminet import mcmc
from ferminet import networks
from ferminet.moire import ewald as moire_ewald
from ferminet.moire import geometry
from ferminet.moire import hamiltonian as moire_hamiltonian
import jax
from jax import numpy as jnp
from jax.experimental import multihost_utils
import kfac_jax
import numpy as np
import optax
from scipy import optimize as scipy_optimize


UHF_PRETRAIN_METHODS = ('uhf', 'moire_uhf', 'plane_wave_uhf')


def is_uhf_pretrain_method(method: Any) -> bool:
  """Returns True if ``cfg.pretrain.method`` selects 2D plane-wave UHF."""
  return (
      isinstance(method, str)
      and method.strip().lower() in UHF_PRETRAIN_METHODS
  )


def _active_channel_specs(nspins: Sequence[int]) -> List[Tuple[int, int, int]]:
  """Returns ``[(channel_idx, count, start_offset), ...]`` for non-empty channels."""
  specs: List[Tuple[int, int, int]] = []
  offset = 0
  for idx, count_raw in enumerate(nspins):
    count = int(count_raw)
    if count < 0:
      raise ValueError(f'Negative particle count in nspins={nspins}.')
    if count > 0:
      specs.append((idx, count, offset))
      offset += count
  if not specs:
    raise ValueError(
        f'At least one fermion channel must be non-empty, got {nspins}.'
    )
  return specs


def _channel_block_ids(nspins: Sequence[int], is_moire: bool) -> Tuple[int, ...]:
  """Maps each entry of ``nspins`` to its carrier block index ``0, 1, 2, ...``."""
  if len(nspins) == 2:
    return (0, 1) if is_moire else (0, 0)
  if len(nspins) >= 4 and len(nspins) % 2 == 0:
    return tuple(i // 2 for i in range(len(nspins)))
  raise ValueError(
      f'2D UHF pretraining expects 2 or an even >= 4 number of spin channels, '
      f'got {nspins}.'
  )


def _lowdin_orthonormalize_and_pullback(
    raw: np.ndarray,
    d_area: float,
) -> Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
  """Orthonormalizes ``(n_orb, N1, N2)`` real grid orbitals via Lowdin ``S^{-1/2}``."""
  n_orb = raw.shape[0]
  if n_orb == 1:
    nrm = float(np.sqrt(max(float(np.sum(raw[0] ** 2) * d_area), 1e-30)))
    psi = raw / nrm

    def pb_single(g_psi: np.ndarray) -> np.ndarray:
      proj = float(np.sum(psi[0] * g_psi[0]) * d_area)
      return (g_psi - proj * psi) / nrm

    return psi, pb_single

  flat = raw.reshape(n_orb, -1)
  overlap = (flat @ flat.T) * d_area
  overlap = 0.5 * (overlap + overlap.T)
  evals, evecs = np.linalg.eigh(overlap)
  evals_safe = np.maximum(evals, 1e-14)
  inv_sqrt = 1.0 / np.sqrt(evals_safe)
  s_mhalf = (evecs * inv_sqrt[None, :]) @ evecs.T
  psi = np.einsum('ab,bij->aij', s_mhalf, raw)

  def pb_multi(g_psi: np.ndarray) -> np.ndarray:
    g_flat = g_psi.reshape(n_orb, -1)
    x_u = evecs.T @ flat
    g_u = evecs.T @ g_flat
    gx_t = g_u @ x_u.T
    sq = np.sqrt(evals_safe)
    denom = sq[:, None] * sq[None, :] * (sq[:, None] + sq[None, :])
    a_sym = 0.5 * (gx_t + gx_t.T)
    c_mat = -a_sym / denom
    grad_x_u = inv_sqrt[:, None] * g_u + 2.0 * d_area * (c_mat @ x_u)
    return (evecs @ grad_x_u).reshape(raw.shape)

  return psi, pb_multi


def _min_image_displacements_np(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    sim_lat: np.ndarray,
) -> np.ndarray:
  """Returns minimum-image ``pts_a[:, None] - pts_b[None, :]`` in Bohr."""
  reduced = geometry.lll_reduced_basis(sim_lat)
  inv_red = np.linalg.inv(reduced)
  sh1 = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
  m1, m2 = np.meshgrid(sh1, sh1, indexing='ij')
  shifts = np.stack([m1.ravel(), m2.ravel()], axis=-1) @ reduced.T
  diff = pts_a[:, None, :] - pts_b[None, :, :]
  wrapped = diff - np.round(diff @ inv_red.T) @ reduced.T
  cand = wrapped[:, :, None, :] + shifts[None, None, :, :]
  best = np.argmin(np.sum(cand**2, axis=-1), axis=-1)
  return np.take_along_axis(cand, best[:, :, None, None], axis=2)[:, :, 0, :]


def _greedy_classical_centers_and_spins(
    n_up: int,
    n_dn: int,
    v_ext_grid: np.ndarray,
    v_bias_grid: np.ndarray,
    w_pair_real_grid: np.ndarray,
    r_grid: np.ndarray,
    sim_lat: np.ndarray,
    rng: np.random.Generator,
    jitter_scale_ha: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
  """Finds classical Wigner/moire centers on ``(N1, N2)`` grid and assigns spins."""
  n_tot = int(n_up + n_dn)
  if n_tot == 0:
    return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)

  n1, n2 = v_ext_grid.shape
  w_self_guarded = w_pair_real_grid.copy()
  w_self_guarded[0, 0] = max(float(np.max(w_self_guarded)), 1.0) + 1.0e6

  def _pair_pot_from_idx(idx_ij: Tuple[int, int]) -> np.ndarray:
    i0, j0 = idx_ij
    return np.roll(w_self_guarded, shift=(i0, j0), axis=(0, 1))

  base_pot = v_ext_grid + v_bias_grid
  init_pot = base_pot + rng.normal(
      scale=max(jitter_scale_ha, 1e-12), size=base_pot.shape
  )

  chosen: List[Tuple[int, int]] = []
  accum_pair = np.zeros_like(base_pot)
  for m in range(n_tot):
    tot = (init_pot if m == 0 else base_pot) + accum_pair
    ij = tuple(int(x) for x in np.unravel_index(int(np.argmin(tot)), tot.shape))
    chosen.append(ij)  # type: ignore[arg-type]
    accum_pair = accum_pair + _pair_pot_from_idx(ij)  # type: ignore[arg-type]

  if n_tot > 1:
    for _ in range(8):
      changed = False
      for m in range(n_tot):
        old_ij = chosen[m]
        accum_without_m = accum_pair - _pair_pot_from_idx(old_ij)
        tot_m = base_pot + accum_without_m
        new_ij = tuple(
            int(x) for x in np.unravel_index(int(np.argmin(tot_m)), tot_m.shape)
        )
        if new_ij != old_ij:
          chosen[m] = new_ij  # type: ignore[assignment]
          accum_pair = accum_without_m + _pair_pot_from_idx(new_ij)  # type: ignore[arg-type]
          changed = True
      if not changed:
        break

  pts = np.stack([r_grid[i % n1, j % n2] for (i, j) in chosen], axis=0)
  if n_up == 0:
    return np.zeros((0, 2), dtype=np.float64), pts
  if n_dn == 0:
    return pts, np.zeros((0, 2), dtype=np.float64)

  disp = _min_image_displacements_np(pts, pts, sim_lat)
  dists = np.sqrt(np.sum(disp**2, axis=-1))
  up_mask = np.zeros(n_tot, dtype=bool)
  first_up = int(rng.integers(0, n_tot)) if jitter_scale_ha > 0.0 else 0
  up_mask[first_up] = True
  while int(np.sum(up_mask)) < n_up:
    min_dist_to_up = np.min(dists[:, up_mask], axis=1)
    min_dist_to_up[up_mask] = -1.0
    if jitter_scale_ha > 0.0:
      min_dist_to_up = min_dist_to_up + rng.uniform(0.0, 1e-6, size=n_tot)
      min_dist_to_up[up_mask] = -1.0
    next_idx = int(np.argmax(min_dist_to_up))
    up_mask[next_idx] = True

  return pts[up_mask], pts[~up_mask]


@dataclass(frozen=True)
class MoirePlaneWaveUHF:
  """Container holding 2D plane-wave UHF orbitals and convergence diagnostics."""

  nspins: Tuple[int, ...]
  sim_lattice_bohr: np.ndarray
  gvecs_bohr_inv: jnp.ndarray
  const_coeffs_scaled: Tuple[jnp.ndarray, ...]
  cos_coeffs_scaled: Tuple[jnp.ndarray, ...]
  sin_coeffs_scaled: Tuple[jnp.ndarray, ...]
  log_scale_sum: float
  grid_probs: Tuple[np.ndarray, ...]
  grid_shape: Tuple[int, int]
  uhf_energy_hartree: float
  kinetic_energy_hartree: float
  moire_energy_hartree: float
  coulomb_energy_hartree: float
  exchange_energy_hartree: float
  recommended_mcmc_width_bohr: float
  selected_seed_label: str
  converged: bool = True
  grad_norm_inf: float = 0.0
  nit: int = 0
  termination_message: str = ''

  @property
  def grid_n(self) -> int:
    """First-axis grid size (backward-compatible alias when square)."""
    return int(self.grid_shape[0])

  def broadcast_multihost(self) -> 'MoirePlaneWaveUHF':
    """Broadcasts host-0 UHF arrays and diagnostics across all JAX processes."""
    if jax.process_count() <= 1:
      return self
    gvecs_b = multihost_utils.broadcast_one_to_all(self.gvecs_bohr_inv)
    c0_b = tuple(
        multihost_utils.broadcast_one_to_all(arr)
        for arr in self.const_coeffs_scaled
    )
    cc_b = tuple(
        multihost_utils.broadcast_one_to_all(arr)
        for arr in self.cos_coeffs_scaled
    )
    cs_b = tuple(
        multihost_utils.broadcast_one_to_all(arr)
        for arr in self.sin_coeffs_scaled
    )
    gp_b = tuple(
        np.asarray(multihost_utils.broadcast_one_to_all(jnp.asarray(arr)))
        for arr in self.grid_probs
    )
    scalars = np.array(
        [
            self.log_scale_sum,
            self.uhf_energy_hartree,
            self.kinetic_energy_hartree,
            self.moire_energy_hartree,
            self.coulomb_energy_hartree,
            self.exchange_energy_hartree,
            self.recommended_mcmc_width_bohr,
            1.0 if self.converged else 0.0,
            self.grad_norm_inf,
            float(self.nit),
        ],
        dtype=np.float64,
    )
    scalars_b = np.asarray(
        multihost_utils.broadcast_one_to_all(jnp.asarray(scalars))
    )
    return MoirePlaneWaveUHF(
        nspins=self.nspins,
        sim_lattice_bohr=self.sim_lattice_bohr,
        gvecs_bohr_inv=gvecs_b,
        const_coeffs_scaled=c0_b,
        cos_coeffs_scaled=cc_b,
        sin_coeffs_scaled=cs_b,
        log_scale_sum=float(scalars_b[0]),
        grid_probs=gp_b,
        grid_shape=self.grid_shape,
        uhf_energy_hartree=float(scalars_b[1]),
        kinetic_energy_hartree=float(scalars_b[2]),
        moire_energy_hartree=float(scalars_b[3]),
        coulomb_energy_hartree=float(scalars_b[4]),
        exchange_energy_hartree=float(scalars_b[5]),
        recommended_mcmc_width_bohr=float(scalars_b[6]),
        selected_seed_label=self.selected_seed_label,
        converged=bool(scalars_b[7] > 0.5),
        grad_norm_inf=float(scalars_b[8]),
        nit=int(round(float(scalars_b[9]))),
        termination_message=self.termination_message,
    )

  def eval_orbitals(
      self,
      pos: jnp.ndarray,
      nspins: Optional[Sequence[int]] = None,
  ) -> Tuple[jnp.ndarray, ...]:
    """Evaluates unit-RMS-scaled UHF orbital matrices in pure JAX."""
    del nspins
    specs = _active_channel_specs(self.nspins)
    n_tot = sum(int(x) for x in self.nspins)
    leading_shape = pos.shape[:-1]
    coords = jnp.reshape(pos, (-1, n_tot, 2))
    dtype = coords.dtype
    gvecs = self.gvecs_bohr_inv.astype(dtype)

    out: List[jnp.ndarray] = []
    for m_idx, (_, count, start) in enumerate(specs):
      r_ch = coords[:, start : start + count, :]
      c0 = self.const_coeffs_scaled[m_idx].astype(dtype)[None, None, :]
      if gvecs.shape[0] > 0:
        phases = jnp.einsum('bnd,kd->bnk', r_ch, gvecs)
        cc = self.cos_coeffs_scaled[m_idx].astype(dtype)
        cs = self.sin_coeffs_scaled[m_idx].astype(dtype)
        mat = (
            c0
            + jnp.einsum('bnk,ka->bna', jnp.cos(phases), cc)
            + jnp.einsum('bnk,ka->bna', jnp.sin(phases), cs)
        )
      else:
        mat = jnp.broadcast_to(c0, (coords.shape[0], count, count))
      out.append(jnp.reshape(mat, leading_shape + (count, count)))
    return tuple(out)

  def eval_slater(
      self,
      pos: jnp.ndarray,
      nspins: Optional[Sequence[int]] = None,
  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluates ``(sign, log|Phi_UHF(pos)|)`` of the normalized UHF determinant."""
    orb_blocks = self.eval_orbitals(pos, nspins)
    total_sign = jnp.ones(pos.shape[:-1], dtype=pos.dtype)
    total_logabs = jnp.full(
        pos.shape[:-1], -float(self.log_scale_sum), dtype=pos.dtype
    )
    for block in orb_blocks:
      sign_b, logabs_b = jnp.linalg.slogdet(block)
      total_sign = total_sign * sign_b
      total_logabs = total_logabs + logabs_b
    return total_sign, total_logabs

  def sample_initial_positions(
      self,
      key: chex.PRNGKey,
      batch_size: int,
      burn_in_steps: int = 50,
  ) -> jnp.ndarray:
    """Approximately samples ``(batch_size, 2 * N_tot)`` walkers from ``|Phi_UHF|^2``.

    Initializes one particle per UHF orbital from its discrete grid density
    ``|psi_{m, alpha}|^2`` (with sub-pixel jitter and random intra-channel
    permutation) followed by ``burn_in_steps`` periodic 2D Metropolis-Hastings
    sweeps against ``|Phi_UHF|^2``. (Note: finite-burn-in MCMC is approximate
    rather than exact determinantal point-process sampling.)
    """
    specs = _active_channel_specs(self.nspins)
    n_tot = sum(int(x) for x in self.nspins)
    seed_int = int(jax.random.randint(key, (), 0, 2**30 - 1))
    rng = np.random.default_rng(seed_int)

    n1, n2 = self.grid_shape
    n_pts = n1 * n2
    lat = np.asarray(self.sim_lattice_bohr, dtype=np.float64)
    coords_np = np.zeros((batch_size, n_tot, 2), dtype=np.float64)

    for m_idx, (_, count, start) in enumerate(specs):
      probs_m = self.grid_probs[m_idx]
      ch_pts = np.zeros((batch_size, count, 2), dtype=np.float64)
      for alpha in range(count):
        p = np.maximum(probs_m[alpha], 0.0)
        p = p / float(np.sum(p))
        flat_idx = rng.choice(n_pts, size=batch_size, replace=True, p=p)
        ig = flat_idx // n2
        jg = flat_idx % n2
        u1 = ((ig + rng.uniform(-0.5, 0.5, size=batch_size)) / float(n1)) % 1.0
        u2 = ((jg + rng.uniform(-0.5, 0.5, size=batch_size)) / float(n2)) % 1.0
        ch_pts[:, alpha, :] = np.stack([u1, u2], axis=-1) @ lat.T
      if count > 1:
        perms = np.argsort(rng.random((batch_size, count)), axis=-1)
        ch_pts = np.take_along_axis(ch_pts, perms[:, :, None], axis=1)
      coords_np[:, start : start + count, :] = ch_pts

    default_dtype = jnp.ones(()).dtype
    pos = jnp.asarray(
        coords_np.reshape(batch_size, 2 * n_tot), dtype=default_dtype
    )
    lat_jnp = jnp.asarray(lat, dtype=default_dtype)
    rec_jnp = 2.0 * jnp.pi * jnp.linalg.inv(lat_jnp)
    pos = mcmc.map_to_simulation_cell(pos, lat_jnp, rec_jnp, 2)

    if burn_in_steps > 0:
      width = float(max(self.recommended_mcmc_width_bohr, 1.0e-2))

      def _mh_body(i, carry):
        del i
        cur_pos, cur_lp, cur_key = carry
        cur_key, k_prop, k_acc = jax.random.split(cur_key, 3)
        prop = cur_pos + width * jax.random.normal(
            k_prop, shape=cur_pos.shape, dtype=cur_pos.dtype
        )
        prop = mcmc.map_to_simulation_cell(prop, lat_jnp, rec_jnp, 2)
        prop_lp = 2.0 * self.eval_slater(prop)[1]
        accept = (prop_lp - cur_lp) > jnp.log(
            jax.random.uniform(k_acc, shape=cur_lp.shape, dtype=cur_pos.dtype)
        )
        next_pos = jnp.where(accept[:, None], prop, cur_pos)
        next_lp = jnp.where(accept, prop_lp, cur_lp)
        return (next_pos, next_lp, cur_key)

      init_lp = 2.0 * self.eval_slater(pos)[1]
      pos, _, _ = jax.lax.fori_loop(
          0, int(burn_in_steps), _mh_body, (pos, init_lp, key)
      )
    return pos


def _check_network_supercell_representability(
    cfg: Any,
    sim_lat: np.ndarray,
    allow_subcell_override: Optional[bool] = None,
) -> None:
  """Verifies network 1-e features can distinguish supercell translations."""
  net_cfg = cfg.get('network') if 'network' in cfg else None
  if net_cfg is None:
    return
  fl_fn = str(net_cfg.get('make_feature_layer_fn', ''))
  if fl_fn and fl_fn != 'ferminet.pbc.feature_layer.make_pbc_feature_layer':
    return
  fl_kwargs = (
      dict(net_cfg.get('make_feature_layer_kwargs'))
      if net_cfg.get('make_feature_layer_kwargs') is not None
      else {}
  )
  fl_prim = fl_kwargs.get('primitive_lattice')
  if fl_prim is None:
    return

  fl_prim_arr = geometry.validate_lattice_2d(
      fl_prim, name='feature_layer.primitive_lattice'
  )
  try:
    ratio = geometry.validate_commensurate(fl_prim_arr, sim_lat)
    n_subcells = abs(round(float(np.linalg.det(ratio))))
  except ValueError:
    n_subcells = 2

  if n_subcells <= 1:
    return

  pt_cfg = cfg.get('pretrain') if 'pretrain' in cfg else None
  allow_subcell = (
      bool(allow_subcell_override)
      if allow_subcell_override is not None
      else bool(
          pt_cfg.get('allow_subcell_ae_features', False)
          if pt_cfg is not None
          else False
      )
  )
  msg = (
      f'make_feature_layer_kwargs["primitive_lattice"] spans 1/{n_subcells} '
      'of cfg.system.lattice: single-particle and pair features are invariant '
      'under primitive-cell translations of all particles, so the network '
      'cannot match supercell-localized 2D UHF orbital targets without '
      'irreducible mismatch. Set '
      'make_feature_layer_kwargs["primitive_lattice"]=None for UHF pretraining.'
  )
  if allow_subcell:
    logging.warning('%s Proceeding because allow_subcell_ae_features=True.', msg)
  else:
    raise ValueError(msg)


_BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
_BOHR_PER_NM = 10.0 * _BOHR_PER_ANGSTROM


def _convert_gvectors_to_bohr_inv(
    gvectors: Any, gvector_units: str = 'bohr^-1'
) -> np.ndarray:
  if hasattr(geometry, 'convert_gvectors_to_bohr_inv'):
    return np.asarray(
        geometry.convert_gvectors_to_bohr_inv(gvectors, gvector_units),
        dtype=np.float64,
    )
  arr = np.asarray(gvectors, dtype=np.float64)
  u = gvector_units.strip().lower().replace(' ', '')
  if u in ('bohr^-1', 'bohr**-1', '1/bohr', 'bohr_inv', 'au', 'a.u.'):
    return arr
  if u in ('nm^-1', 'nm**-1', '1/nm', 'nm_inv'):
    return arr / _BOHR_PER_NM
  if u in ('angstrom^-1', 'ang**-1', '1/angstrom', 'a^-1', '1/a'):
    return arr / _BOHR_PER_ANGSTROM
  raise ValueError(f'Unsupported gvector_units: {gvector_units!r}.')


def _average_lattice_period(prim_lat: Any) -> float:
  if hasattr(geometry, 'average_lattice_period'):
    return float(geometry.average_lattice_period(prim_lat))
  prim = geometry.validate_lattice_2d(prim_lat, name='primitive_lattice')
  return 0.5 * (
      float(np.linalg.norm(prim[:, 0])) + float(np.linalg.norm(prim[:, 1]))
  )


def _validate_fourier_gvectors(
    gvectors: Any, gvector_units: str = 'bohr^-1', name: str = 'fourier_gvectors'
) -> np.ndarray:
  if hasattr(geometry, 'validate_fourier_gvectors'):
    return geometry.validate_fourier_gvectors(
        gvectors, gvector_units=gvector_units, name=name
    )
  g_bohr = _convert_gvectors_to_bohr_inv(gvectors, gvector_units)
  if g_bohr.ndim != 2 or g_bohr.shape[1] != 2 or g_bohr.shape[0] < 1:
    raise ValueError(
        f'{name} must have shape (M >= 1, 2), got shape {g_bohr.shape}.'
    )
  return g_bohr


def _validate_anisotropic_gvectors(
    gvectors: Any, gvector_units: str = 'bohr^-1'
) -> np.ndarray:
  if hasattr(geometry, 'validate_anisotropic_gvectors'):
    return geometry.validate_anisotropic_gvectors(
        gvectors, gvector_units=gvector_units
    )
  g_bohr = _convert_gvectors_to_bohr_inv(gvectors, gvector_units)
  if g_bohr.shape != (3, 2):
    raise ValueError(
        f'moire_gvectors must have shape (3, 2), got {g_bohr.shape}.'
    )
  closed = g_bohr.copy()
  closed[2] = -(closed[0] + closed[1])
  return closed


def _anisotropic_first_shell_gvectors(prim_lat: Any) -> np.ndarray:
  if hasattr(geometry, 'anisotropic_first_shell_gvectors'):
    return np.asarray(
        geometry.anisotropic_first_shell_gvectors(prim_lat), dtype=np.float64
    )
  prim = geometry.validate_lattice_2d(prim_lat, name='primitive_lattice')
  rec_rows = geometry.lll_reduced_basis((2.0 * np.pi * np.linalg.inv(prim)).T).T
  b1, b2 = rec_rows[0], rec_rows[1]
  if float(np.dot(b1, b2)) > 0.0:
    return np.stack([b1, b2 - b1, -b2], axis=0)
  return np.stack([b1, b2, -(b1 + b2)], axis=0)


def _validate_mass_tensor_2d(mt: Any, name: str = 'mass_tensor') -> np.ndarray:
  if hasattr(geometry, 'validate_mass_tensor_2d'):
    return geometry.validate_mass_tensor_2d(mt, name=name)
  arr = np.asarray(mt, dtype=np.float64)
  if arr.shape != (2, 2) or not np.all(np.isfinite(arr)):
    raise ValueError(f'{name} must be finite shape (2, 2), got {arr!r}.')
  if not np.allclose(arr, arr.T, rtol=1e-12, atol=1e-12):
    raise ValueError(f'{name} must be symmetric, got {arr.tolist()}.')
  sym = 0.5 * (arr + arr.T)
  if float(np.min(np.linalg.eigvalsh(sym))) <= 0.0:
    raise ValueError(f'{name} must be positive definite, got {sym.tolist()}.')
  return sym


def _resolve_block_inverse_masses(
    anisotropic: bool,
    le_kwargs: dict[str, Any],
    mass_e: float,
    mass_h: float,
    mass_q3: Optional[float] = None,
    n_blocks: int = 2,
) -> Tuple[np.ndarray, ...]:
  if n_blocks not in (2, 3):
    raise ValueError(
        f'2D UHF pretraining supports 2 or 3 carrier blocks, got {n_blocks}.'
    )
  eff_mq3 = float(mass_e if mass_q3 is None else mass_q3)

  if hasattr(moire_hamiltonian, '_resolve_local_energy_mass_tensors') and hasattr(
      moire_hamiltonian, '_inverse_and_inv_sqrt_mass_2d'
  ):
    resolve_kw = dict(
        anisotropic=anisotropic,
        v_e=le_kwargs.get('v_e', 0.0),
        v_h=le_kwargs.get('v_h', 0.0),
        moire_gvectors_e=le_kwargs.get('moire_gvectors_e'),
        moire_gvectors_h=le_kwargs.get('moire_gvectors_h'),
        mass_tensor=le_kwargs.get('mass_tensor'),
        mass_tensor_e=le_kwargs.get('mass_tensor_e'),
        mass_tensor_h=le_kwargs.get('mass_tensor_h'),
        fourier_amps_e=le_kwargs.get('fourier_amps_e'),
        fourier_amps_h=le_kwargs.get('fourier_amps_h'),
        mass_tensor_q2=le_kwargs.get('mass_tensor_q2'),
        fourier_amps_q2=le_kwargs.get('fourier_amps_q2'),
    )
    has_q3_validator = hasattr(moire_hamiltonian, '_validate_q3_mass_tensor')
    if has_q3_validator:
      resolve_kw['mass_tensor_q3'] = le_kwargs.get('mass_tensor_q3')
      resolve_kw['fourier_amps_q3'] = le_kwargs.get('fourier_amps_q3')
      resolve_kw['fourier_const_q3'] = float(
          le_kwargs.get('fourier_const_q3', 0.0)
      )
    mt_e, mt_h = moire_hamiltonian._resolve_local_energy_mass_tensors(
        **resolve_kw
    )
    w_e, _ = moire_hamiltonian._inverse_and_inv_sqrt_mass_2d(
        mt_e, mass_e, 'mass_tensor_e'
    )
    w_h, _ = moire_hamiltonian._inverse_and_inv_sqrt_mass_2d(
        mt_h, mass_h, 'mass_tensor_h'
    )
    if n_blocks == 2:
      if le_kwargs.get('mass_tensor_q3') is not None:
        raise ValueError(
            'mass_tensor_q3 requires a 3-valley (6-channel) nspins tuple.'
        )
      return w_e, w_h
    if has_q3_validator:
      mt_q3 = moire_hamiltonian._validate_q3_mass_tensor(
          anisotropic, le_kwargs.get('mass_tensor_q3')
      )
    else:
      mt_q3_raw = le_kwargs.get('mass_tensor_q3')
      if not anisotropic and mt_q3_raw is not None:
        raise ValueError('mass_tensor_q3 requires anisotropic=True.')
      mt_q3 = (
          _validate_mass_tensor_2d(mt_q3_raw, name='mass_tensor_q3')
          if mt_q3_raw is not None
          else None
      )
    w_q3, _ = moire_hamiltonian._inverse_and_inv_sqrt_mass_2d(
        mt_q3, eff_mq3, 'mass_tensor_q3'
    )
    return w_e, w_h, w_q3

  if not anisotropic:
    if le_kwargs.get('mass_tensor_q3') is not None:
      raise ValueError('mass_tensor_q3 requires anisotropic=True.')
    w_e = (1.0 / float(mass_e)) * np.eye(2, dtype=np.float64)
    w_h = (1.0 / float(mass_h)) * np.eye(2, dtype=np.float64)
    if n_blocks == 2:
      return w_e, w_h
    return w_e, w_h, (1.0 / eff_mq3) * np.eye(2, dtype=np.float64)

  mt_e_raw = le_kwargs.get('mass_tensor_e')
  mt_h_raw = le_kwargs.get('mass_tensor_q2')
  if mt_h_raw is None:
    mt_h_raw = le_kwargs.get('mass_tensor_h')
  mt_gen = le_kwargs.get('mass_tensor')
  if mt_gen is not None and mt_e_raw is None and mt_h_raw is None:
    mt_e_raw = mt_gen

  def _inv_2d(mt_raw: Any, m_scal: float, nm: str) -> np.ndarray:
    if mt_raw is not None:
      mat = _validate_mass_tensor_2d(mt_raw, name=nm)
      evals, evecs = np.linalg.eigh(mat)
      inv_m = (evecs / evals) @ evecs.T
      return 0.5 * (inv_m + inv_m.T)
    return (1.0 / float(m_scal)) * np.eye(2, dtype=np.float64)

  w_e = _inv_2d(mt_e_raw, mass_e, 'mass_tensor_e')
  w_h = _inv_2d(mt_h_raw, mass_h, 'mass_tensor_h')
  if n_blocks == 2:
    if le_kwargs.get('mass_tensor_q3') is not None:
      raise ValueError(
          'mass_tensor_q3 requires a 3-valley (6-channel) nspins tuple.'
      )
    return w_e, w_h
  w_q3 = _inv_2d(le_kwargs.get('mass_tensor_q3'), eff_mq3, 'mass_tensor_q3')
  return w_e, w_h, w_q3


def _extract_hamiltonian_spec_from_cfg(cfg: Any) -> dict[str, Any]:
  """Extracts lattice, mass tensors, moire potentials, and Ewald params from ``cfg``."""
  if int(cfg.system.ndim) != 2:
    raise ValueError(
        f'2D plane-wave UHF pretraining requires cfg.system.ndim == 2, '
        f'got {cfg.system.ndim}.'
    )
  if cfg.system.lattice is None:
    raise ValueError(
        '2D plane-wave UHF pretraining requires periodic cfg.system.lattice.'
    )
  if int(cfg.system.get('states', 0)) != 0:
    raise NotImplementedError(
        'Excited states (cfg.system.states > 0) are not yet supported by 2D '
        'plane-wave UHF pretraining.'
    )

  sim_lat = geometry.validate_lattice_2d(
      cfg.system.lattice, name='system.lattice'
  )
  nspins = tuple(int(x) for x in cfg.system.electrons)
  le_kwargs = dict(cfg.system.get('make_local_energy_kwargs', {}))
  mcfg = cfg.system.get('moire') if 'moire' in cfg.system else None
  le_fn_name = str(cfg.system.get('make_local_energy_fn', ''))
  is_moire = (
      mcfg is not None
      or le_fn_name == 'ferminet.moire.hamiltonian.local_energy'
      or 'moire_lattice' in le_kwargs
  )

  block_ids = _channel_block_ids(nspins, is_moire)
  n_blocks = max(2, max(block_ids) + 1)

  if not is_moire:
    return {
        'is_moire': False,
        'sim_lat': sim_lat,
        'prim_lat': sim_lat,
        'nspins': nspins,
        'n_blocks': n_blocks,
        'w_inv_mass': tuple(
            np.eye(2, dtype=np.float64) for _ in range(n_blocks)
        ),
        'dielectric_constant': 1.0,
        'interlayer_distance': 0.0,
        'same_charge_valleys': True,
        'include_capacitor': False,
        'allow_charged_capacitor': True,
        'ewald_gmax': int(le_kwargs.get('ewald_gmax', 100)),
        'nlatvec': int(le_kwargs.get('nlatvec', 1)),
        'ewald_alpha': le_kwargs.get('ewald_alpha', None),
        'include_gates': False,
        'gate_distance': None,
        'gate_distance_bottom': None,
        'gate_distance_top': None,
        'dielectric_constant_parallel': None,
        'dielectric_constant_perp': None,
        'le_kwargs': le_kwargs,
    }

  interlayer_distance = float(le_kwargs.get('interlayer_distance', 0.0))
  same_charge_valleys = bool(le_kwargs.get('same_charge_valleys', False))
  if n_blocks > 2 and (not same_charge_valleys or interlayer_distance != 0.0):
    raise ValueError(
        f'{n_blocks}-valley 2D UHF pretraining requires coplanar same-charge '
        'valleys (same_charge_valleys=True and interlayer_distance == 0.0), '
        f'got same_charge_valleys={same_charge_valleys}, '
        f'interlayer_distance={interlayer_distance}.'
    )

  anisotropic = bool(
      le_kwargs.get(
          'anisotropic',
          cfg.system.get('anisotropic', False)
          or (mcfg is not None and mcfg.get('anisotropic', False)),
      )
  )
  masses_raw = le_kwargs.get('masses', None)
  mass_e = float(
      le_kwargs.get(
          'mass_e', mcfg.get('mass_e', 1.0) if mcfg is not None else 1.0
      )
  )
  mass_h = float(
      le_kwargs.get(
          'mass_h', mcfg.get('mass_h', 1.0) if mcfg is not None else 1.0
      )
  )
  mass_q3_raw = le_kwargs.get('mass_q3')
  if mass_q3_raw is None and mcfg is not None:
    mass_q3_raw = mcfg.get('mass_q3')
  mass_q3 = None if mass_q3_raw is None else float(mass_q3_raw)
  if masses_raw is not None:
    m_seq = [float(x) for x in masses_raw]
    if n_blocks == 2:
      if len(m_seq) == 2:
        mass_e, mass_h = m_seq[0], m_seq[1]
      elif len(m_seq) == 4 and len(nspins) == 4:
        mass_e, mass_h = m_seq[0], m_seq[2]
      else:
        raise ValueError(
            f'Length of nspins ({nspins}) must match masses ({m_seq}) or be '
            '4 channels with 2 layer masses (mass_e, mass_h).'
        )
    elif n_blocks == 3:
      if len(m_seq) == 3:
        mass_e, mass_h, mass_q3 = m_seq[0], m_seq[1], m_seq[2]
      elif len(m_seq) == 6:
        # UHF uses one dispersion per valley pair; reject unequal partner
        # scalar masses when no 2x2 mass tensor overrides that pair.
        for i, keys in enumerate((
            ('mass_tensor_e',),
            ('mass_tensor_h', 'mass_tensor_q2'),
            ('mass_tensor_q3',),
        )):
          if any(le_kwargs.get(key) is not None for key in keys):
            continue
          if not np.isclose(
              m_seq[2 * i], m_seq[2 * i + 1], rtol=1e-12, atol=0.0
          ):
            raise ValueError(
                'UHF requires equal scalar masses within each valley pair, '
                f'got {m_seq} for nspins={nspins}.'
            )
        mass_e, mass_h, mass_q3 = m_seq[0], m_seq[2], m_seq[4]
      else:
        raise ValueError(
            f'For 6-channel nspins ({nspins}), masses must have length 3 '
            f'(mass_e, mass_h, mass_q3) or 6, got {m_seq}.'
        )
  if mass_q3 is None:
    mass_q3 = float(mass_e)

  w_blocks = _resolve_block_inverse_masses(
      anisotropic=anisotropic,
      le_kwargs=le_kwargs,
      mass_e=mass_e,
      mass_h=mass_h,
      mass_q3=mass_q3,
      n_blocks=n_blocks,
  )

  prim_raw = le_kwargs.get(
      'moire_lattice',
      mcfg.get('primitive_lattice') if mcfg is not None else None,
  )
  prim_lat = (
      geometry.validate_lattice_2d(prim_raw, name='moire_lattice')
      if prim_raw is not None
      else sim_lat
  )
  include_gates = bool(
      le_kwargs.get(
          'include_gates',
          mcfg.get('include_gates', False) if mcfg is not None else False,
      )
  )
  gate_distance = le_kwargs.get('gate_distance', None)
  gate_distance_bottom = le_kwargs.get('gate_distance_bottom', None)
  gate_distance_top = le_kwargs.get('gate_distance_top', None)
  if (
      include_gates
      and mcfg is not None
      and gate_distance is None
      and gate_distance_bottom is None
      and gate_distance_top is None
  ):
    gate_distance = mcfg.get('gate_distance', None)
    gate_distance_bottom = mcfg.get('gate_distance_bottom', None)
    gate_distance_top = mcfg.get('gate_distance_top', None)
  eps_par = le_kwargs.get('dielectric_constant_parallel', None)
  eps_perp = le_kwargs.get('dielectric_constant_perp', None)
  if eps_par is None and eps_perp is None and mcfg is not None:
    eps_par = mcfg.get('dielectric_constant_parallel', None)
    eps_perp = mcfg.get('dielectric_constant_perp', None)

  return {
      'is_moire': True,
      'anisotropic': anisotropic,
      'sim_lat': sim_lat,
      'prim_lat': prim_lat,
      'nspins': nspins,
      'n_blocks': n_blocks,
      'w_inv_mass': w_blocks,
      'dielectric_constant': float(le_kwargs.get('dielectric_constant', 1.0)),
      'interlayer_distance': interlayer_distance,
      'same_charge_valleys': same_charge_valleys,
      'include_capacitor': bool(le_kwargs.get('include_capacitor', True)),
      'allow_charged_capacitor': bool(
          le_kwargs.get('allow_charged_capacitor', False)
      ),
      'ewald_gmax': int(le_kwargs.get('ewald_gmax', 100)),
      'nlatvec': int(le_kwargs.get('nlatvec', 1)),
      'ewald_alpha': le_kwargs.get('ewald_alpha', None),
      'include_gates': include_gates,
      'gate_distance': gate_distance,
      'gate_distance_bottom': gate_distance_bottom,
      'gate_distance_top': gate_distance_top,
      'dielectric_constant_parallel': eps_par,
      'dielectric_constant_perp': eps_perp,
      'le_kwargs': le_kwargs,
  }


def _max_active_moire_windings(spec: dict[str, Any]) -> Tuple[int, int]:
  """Returns ``(max_|w_1|, max_|w_2|)`` of all active moire G-vectors in ``L_sim``."""
  if not spec['is_moire']:
    return (0, 0)
  sim_lat = spec['sim_lat']
  le_kw = spec['le_kwargs']
  units_str = str(le_kw.get('gvector_units', 'bohr^-1'))
  g_blocks: List[np.ndarray] = []

  for gk, ak in (
      ('fourier_gvectors_e', 'fourier_amps_e'),
      ('fourier_gvectors_h', 'fourier_amps_h'),
      ('fourier_gvectors_q2', 'fourier_amps_q2'),
      ('fourier_gvectors_q3', 'fourier_amps_q3'),
  ):
    raw_g = le_kw.get(gk)
    raw_a = le_kw.get(ak)
    if raw_g is not None and raw_a is not None:
      amps = np.atleast_1d(np.asarray(raw_a, dtype=np.float64))
      g_bohr = _validate_fourier_gvectors(
          raw_g, gvector_units=units_str, name=gk
      )
      nz = np.abs(amps) > 0.0
      if np.any(nz):
        g_blocks.append(g_bohr[nz])

  for vk, gk, lat_k in (
      ('v_e', 'moire_gvectors_e', 'moire_lattice_e'),
      ('v_h', 'moire_gvectors_h', 'moire_lattice_h'),
  ):
    v_arr = np.atleast_1d(np.asarray(le_kw.get(vk, 0.0), dtype=np.float64))
    if np.any(v_arr != 0.0):
      raw_g = le_kw.get(gk, le_kw.get('moire_gvectors'))
      if raw_g is not None:
        g_blocks.append(
            _validate_anisotropic_gvectors(raw_g, gvector_units=units_str)
        )
      else:
        lat_layer = geometry.validate_lattice_2d(
            le_kw.get(lat_k, spec['prim_lat']), name=lat_k
        )
        if bool(spec.get('anisotropic', False)):
          g_blocks.append(_anisotropic_first_shell_gvectors(lat_layer))
        else:
          shells = np.asarray(
              geometry.moire_harmonic_shells(
                  lat_layer, num_shells=int(v_arr.size)
              ),
              dtype=np.float64,
          )
          g_blocks.append(shells.reshape(-1, 2))

  if not g_blocks:
    return (0, 0)
  all_g = np.concatenate(g_blocks, axis=0)
  windings = np.abs(np.round((all_g @ sim_lat) / (2.0 * np.pi))).astype(int)
  return int(np.max(windings[:, 0])), int(np.max(windings[:, 1]))


def _normalize_or_select_grid_shape(
    spec: dict[str, Any],
    grid_n: Optional[Union[int, Sequence[int]]] = None,
) -> Tuple[int, int]:
  """Resolves even ``(N_1, N_2)`` supercell FFT grid resolving moire harmonics."""
  max_w1, max_w2 = _max_active_moire_windings(spec)
  if grid_n is not None:
    if isinstance(grid_n, (int, np.integer)):
      n1 = n2 = int(grid_n)
    else:
      seq = list(grid_n)
      if len(seq) != 2:
        raise ValueError(
            f'pretrain.grid_n must be an even int or length-2 tuple, got {grid_n!r}.'
        )
      n1, n2 = int(seq[0]), int(seq[1])
    if n1 < 8 or n2 < 8 or (n1 % 2 != 0) or (n2 % 2 != 0):
      raise ValueError(
          f'pretrain.grid_n entries must be even integers >= 8, got {(n1, n2)}.'
      )
    if max_w1 >= (n1 // 2) or max_w2 >= (n2 // 2):
      logging.warning(
          'Explicit pretrain.grid_n=%s does not strictly exceed 2x max active '
          'moire harmonic winding (%d, %d); high-order external potential '
          'harmonics at or above Nyquist (%d, %d) will alias on this grid.',
          (n1, n2),
          max_w1,
          max_w2,
          n1 // 2,
          n2 // 2,
      )
    return (n1, n2)

  try:
    ratio = geometry.validate_commensurate(spec['prim_lat'], spec['sim_lat'])
    s1 = max(1, int(np.ceil(np.sum(np.abs(ratio[:, 0])))))
    s2 = max(1, int(np.ceil(np.sum(np.abs(ratio[:, 1])))))
  except ValueError:
    s1 = s2 = 1

  # Guarantee every active moire harmonic lies strictly inside the open interior
  # |w_d| < N_d / 2 with >= 8 modes of orbital-product headroom per axis:
  n1 = max(48, 24 * s1, 2 * max_w1 + 16)
  n2 = max(48, 24 * s2, 2 * max_w2 + 16)
  if n1 % 2 == 1:
    n1 += 1
  if n2 % 2 == 1:
    n2 += 1
  return (int(n1), int(n2))


def _evaluate_block_moire_potentials_on_grid(
    spec: dict[str, Any],
    r_grid: np.ndarray,
) -> Tuple[np.ndarray, ...]:
  """Evaluates exact carrier-block external potentials on ``r_grid``."""
  n1, n2 = r_grid.shape[:2]
  n_blocks = int(spec.get('n_blocks', len(spec['w_inv_mass'])))
  if not spec['is_moire']:
    return tuple(
        np.zeros((n1, n2), dtype=np.float64) for _ in range(n_blocks)
    )

  le_kw = spec['le_kwargs']
  if hasattr(moire_hamiltonian, 'fourier_single_species_moire_potential'):
    pot_kw = dict(
        simulation_lattice=spec['sim_lat'],
        moire_lattice=le_kw.get('moire_lattice', spec['prim_lat']),
        moire_lattice_e=le_kw.get('moire_lattice_e', spec['prim_lat']),
        moire_lattice_h=le_kw.get('moire_lattice_h', spec['prim_lat']),
        v_e=le_kw.get('v_e', 0.0),
        v_h=le_kw.get('v_h', 0.0),
        phi_e=le_kw.get('phi_e', 0.0),
        phi_h=le_kw.get('phi_h', 0.0),
        offset_e=le_kw.get('offset_e', (0.0, 0.0)),
        offset_h=le_kw.get('offset_h', (0.0, 0.0)),
        anisotropic=bool(spec['anisotropic']),
        moire_gvectors=le_kw.get('moire_gvectors'),
        moire_gvectors_e=le_kw.get('moire_gvectors_e'),
        moire_gvectors_h=le_kw.get('moire_gvectors_h'),
        gvector_units=le_kw.get('gvector_units', 'bohr^-1'),
        fourier_gvectors_e=le_kw.get('fourier_gvectors_e'),
        fourier_amps_e=le_kw.get('fourier_amps_e'),
        fourier_phases_e=le_kw.get('fourier_phases_e'),
        fourier_const_e=float(le_kw.get('fourier_const_e', 0.0)),
        fourier_gvectors_h=le_kw.get('fourier_gvectors_h'),
        fourier_amps_h=le_kw.get('fourier_amps_h'),
        fourier_phases_h=le_kw.get('fourier_phases_h'),
        fourier_const_h=float(le_kw.get('fourier_const_h', 0.0)),
        fourier_gvectors_q2=le_kw.get('fourier_gvectors_q2'),
        fourier_amps_q2=le_kw.get('fourier_amps_q2'),
        fourier_phases_q2=le_kw.get('fourier_phases_q2'),
        fourier_const_q2=float(le_kw.get('fourier_const_q2', 0.0)),
    )
    if n_blocks == 3:
      pot_kw.update(
          offset_q3=le_kw.get('offset_q3', (0.0, 0.0)),
          fourier_gvectors_q3=le_kw.get('fourier_gvectors_q3'),
          fourier_amps_q3=le_kw.get('fourier_amps_q3'),
          fourier_phases_q3=le_kw.get('fourier_phases_q3'),
          fourier_const_q3=float(le_kw.get('fourier_const_q3', 0.0)),
      )
    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      pts_jnp = jnp.asarray(r_grid.reshape(-1, 2), dtype=jnp.float64)
      if n_blocks == 2:
        fn_0 = moire_hamiltonian.make_moire_potential(nspins=(1, 0), **pot_kw)
        fn_1 = moire_hamiltonian.make_moire_potential(nspins=(0, 1), **pot_kw)
        v0 = np.asarray(jax.vmap(fn_0)(pts_jnp), dtype=np.float64).reshape(
            n1, n2
        )
        v1 = np.asarray(jax.vmap(fn_1)(pts_jnp), dtype=np.float64).reshape(
            n1, n2
        )
        return v0, v1
      fn_0 = moire_hamiltonian.make_moire_potential(
          nspins=(1, 0, 0, 0, 0, 0), **pot_kw
      )
      fn_1 = moire_hamiltonian.make_moire_potential(
          nspins=(0, 0, 1, 0, 0, 0), **pot_kw
      )
      fn_2 = moire_hamiltonian.make_moire_potential(
          nspins=(0, 0, 0, 0, 1, 0), **pot_kw
      )
      v0 = np.asarray(jax.vmap(fn_0)(pts_jnp), dtype=np.float64).reshape(
          n1, n2
      )
      v1 = np.asarray(jax.vmap(fn_1)(pts_jnp), dtype=np.float64).reshape(
          n1, n2
      )
      v2 = np.asarray(jax.vmap(fn_2)(pts_jnp), dtype=np.float64).reshape(
          n1, n2
      )
    finally:
      jax.config.update('jax_enable_x64', x64_prev)
    return v0, v1, v2

  if not bool(spec['anisotropic']):
    pot_kw_iso = dict(
        simulation_lattice=spec['sim_lat'],
        moire_lattice=le_kw.get('moire_lattice', spec['prim_lat']),
        moire_lattice_e=le_kw.get('moire_lattice_e', spec['prim_lat']),
        moire_lattice_h=le_kw.get('moire_lattice_h', spec['prim_lat']),
        v_e=le_kw.get('v_e', 0.0),
        v_h=le_kw.get('v_h', 0.0),
        phi_e=le_kw.get('phi_e', 0.0),
        phi_h=le_kw.get('phi_h', 0.0),
        offset_e=le_kw.get('offset_e', (0.0, 0.0)),
        offset_h=le_kw.get('offset_h', (0.0, 0.0)),
    )
    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      pts_jnp = jnp.asarray(r_grid.reshape(-1, 2), dtype=jnp.float64)
      fn_0 = moire_hamiltonian.make_moire_potential(nspins=(1, 0), **pot_kw_iso)
      fn_1 = moire_hamiltonian.make_moire_potential(nspins=(0, 1), **pot_kw_iso)
      v0 = np.asarray(jax.vmap(fn_0)(pts_jnp), dtype=np.float64).reshape(n1, n2)
      v1 = np.asarray(jax.vmap(fn_1)(pts_jnp), dtype=np.float64).reshape(n1, n2)
    finally:
      jax.config.update('jax_enable_x64', x64_prev)
    if n_blocks == 3:
      return v0, v1, np.zeros((n1, n2), dtype=np.float64)
    return v0, v1

  # Standalone anisotropic / multi-harmonic Fourier evaluation (for 3a34a4f):
  units_str = str(le_kw.get('gvector_units', 'bohr^-1'))
  pts = r_grid.reshape(-1, 2)

  def _eval_aniso_layer(
      v_amp: Any,
      phi_p: Any,
      off: Any,
      lat_l: Any,
      g1_raw: Any,
      fg_raw: Any,
      fa_raw: Any,
      fp_raw: Any,
      fc_val: float,
  ) -> np.ndarray:
    r0 = np.asarray(off, dtype=np.float64)
    shifted = pts - r0[None, :]
    out = np.full((pts.shape[0],), float(fc_val), dtype=np.float64)
    v_arr = np.broadcast_to(np.atleast_1d(np.asarray(v_amp, dtype=np.float64)), (3,))
    if np.any(v_arr != 0.0):
      p_arr = np.broadcast_to(np.atleast_1d(np.asarray(phi_p, dtype=np.float64)), (3,))
      g3 = (
          _validate_anisotropic_gvectors(g1_raw, units_str)
          if g1_raw is not None
          else _anisotropic_first_shell_gvectors(lat_l)
      )
      out += 2.0 * np.cos(shifted @ g3.T + p_arr[None, :]) @ v_arr
    if fg_raw is not None and fa_raw is not None:
      amps = np.atleast_1d(np.asarray(fa_raw, dtype=np.float64))
      if np.any(amps != 0.0):
        fg = _validate_fourier_gvectors(fg_raw, units_str)
        fp = (
            np.zeros_like(amps)
            if fp_raw is None
            else np.broadcast_to(
                np.atleast_1d(np.asarray(fp_raw, dtype=np.float64)), amps.shape
            )
        )
        out += np.cos(shifted @ fg.T + fp[None, :]) @ amps
    return out.reshape(n1, n2)

  has_q2 = (
      le_kw.get('fourier_gvectors_q2') is not None
      or le_kw.get('fourier_amps_q2') is not None
      or float(le_kw.get('fourier_const_q2', 0.0)) != 0.0
  )
  v0 = _eval_aniso_layer(
      le_kw.get('v_e', 0.0),
      le_kw.get('phi_e', 0.0),
      le_kw.get('offset_e', (0.0, 0.0)),
      le_kw.get('moire_lattice_e', spec['prim_lat']),
      le_kw.get('moire_gvectors_e', le_kw.get('moire_gvectors')),
      le_kw.get('fourier_gvectors_e'),
      le_kw.get('fourier_amps_e'),
      le_kw.get('fourier_phases_e'),
      float(le_kw.get('fourier_const_e', 0.0)),
  )
  v1 = _eval_aniso_layer(
      le_kw.get('v_h', 0.0),
      le_kw.get('phi_h', 0.0),
      le_kw.get('offset_h', (0.0, 0.0)),
      le_kw.get('moire_lattice_h', spec['prim_lat']),
      le_kw.get('moire_gvectors_h'),
      le_kw.get('fourier_gvectors_q2' if has_q2 else 'fourier_gvectors_h'),
      le_kw.get('fourier_amps_q2' if has_q2 else 'fourier_amps_h'),
      le_kw.get('fourier_phases_q2' if has_q2 else 'fourier_phases_h'),
      float(le_kw.get('fourier_const_q2' if has_q2 else 'fourier_const_h', 0.0)),
  )
  if n_blocks == 2:
    return v0, v1
  v2 = _eval_aniso_layer(
      0.0,
      0.0,
      le_kw.get('offset_q3', (0.0, 0.0)),
      spec['prim_lat'],
      None,
      le_kw.get('fourier_gvectors_q3'),
      le_kw.get('fourier_amps_q3'),
      le_kw.get('fourier_phases_q3'),
      float(le_kw.get('fourier_const_q3', 0.0)),
  )
  return v0, v1, v2


def _compute_ewald_self_and_g0_constant_hartree(spec: dict[str, Any]) -> float:
  """Computes exact 1-body Ewald self-image + G=0 capacitor constant in Hartree."""
  nspins = spec['nspins']
  block_ids = _channel_block_ids(nspins, spec['is_moire'])
  n0 = sum(int(n) for n, b in zip(nspins, block_ids) if b == 0)
  n1 = sum(int(n) for n, b in zip(nspins, block_ids) if b == 1)
  n_tot = sum(int(n) for n in nspins)
  if n_tot == 0:
    return 0.0
  d_bohr = float(spec['interlayer_distance'])
  if d_bohr > 0.0 and len(set(block_ids)) > 2:
    raise ValueError(
        'Interlayer distance d > 0 is not supported for >2 carrier blocks.'
    )

  include_gates = bool(spec.get('include_gates', False))
  gate_kwargs = dict(
      include_gates=include_gates,
      gate_distance=spec.get('gate_distance', None),
      gate_distance_bottom=spec.get('gate_distance_bottom', None),
      gate_distance_top=spec.get('gate_distance_top', None),
      dielectric_constant_parallel=spec.get(
          'dielectric_constant_parallel', None
      ),
      dielectric_constant_perp=spec.get('dielectric_constant_perp', None),
  )

  x64_prev = jax.config.jax_enable_x64
  jax.config.update('jax_enable_x64', True)
  try:
    ew_1e = moire_ewald.BilayerEwaldSum(
        lattice=spec['sim_lat'],
        nspins=(1, 0),
        interlayer_distance=d_bohr if include_gates else 0.0,
        dielectric_constant=spec['dielectric_constant'],
        ewald_gmax=spec['ewald_gmax'],
        nlatvec=spec['nlatvec'],
        alpha=spec['ewald_alpha'],
        include_capacitor=False,
        allow_charged_capacitor=True,
        **gate_kwargs,
    )
    e_self_1e = float(ew_1e.energy(jnp.zeros((2,), dtype=jnp.float64)))
    if include_gates and d_bohr > 0.0 and n1 > 0 and len(set(block_ids)) <= 2:
      ew_1h = moire_ewald.BilayerEwaldSum(
          lattice=spec['sim_lat'],
          nspins=(0, 1),
          interlayer_distance=d_bohr,
          dielectric_constant=spec['dielectric_constant'],
          ewald_gmax=spec['ewald_gmax'],
          nlatvec=spec['nlatvec'],
          alpha=spec['ewald_alpha'],
          include_capacitor=False,
          allow_charged_capacitor=True,
          **gate_kwargs,
      )
      e_self_1h = float(ew_1h.energy(jnp.zeros((2,), dtype=jnp.float64)))
      const_ha = float(n0) * e_self_1e + float(n1) * e_self_1h
    else:
      const_ha = float(n_tot) * e_self_1e
  finally:
    jax.config.update('jax_enable_x64', x64_prev)

  if bool(spec['include_capacitor']):
    if include_gates:
      if len(set(block_ids)) > 2:
        const_ha += (
            (0.5 / ew_1e.eps_eff)
            * ew_1e.g0_cap_ee_factor
            * float(n_tot**2)
        )
      else:
        inter_charge_sign = 1.0 if bool(spec['same_charge_valleys']) else -1.0
        const_ha += (1.0 / ew_1e.eps_eff) * (
            0.5 * ew_1e.g0_cap_ee_factor * float(n0**2)
            + 0.5 * ew_1e.g0_cap_hh_factor * float(n1**2)
            + inter_charge_sign * ew_1e.g0_cap_eh_factor * float(n0 * n1)
        )
    elif d_bohr > 0.0 and n0 > 0 and n1 > 0:
      area = abs(float(np.linalg.det(spec['sim_lat'])))
      inter_sign = -1.0 if bool(spec['same_charge_valleys']) else 1.0
      d_eff = float(ew_1e.anisotropy_eta * d_bohr)
      const_ha += (
          inter_sign
          * (2.0 * np.pi * d_eff / (ew_1e.eps_eff * area))
          * float(n0 * n1)
      )
  return const_ha


def _localize_channel_orbitals_wannier(
    psi_c: np.ndarray,
    r_grid: np.ndarray,
    sim_lat: np.ndarray,
    d_area: float,
    max_sweeps: int = 50,
) -> np.ndarray:
  """Applies an SO(N_c) Resta/Foster-Boys Wannier rotation within one channel.

  Maximizes ``sum_m sum_a (|<psi_a|cos(G_m.r)|psi_a>|^2 + |<psi_a|sin(G_m.r)|psi_a>|^2)``
  over ``rot in SO(N_c)`` using exact 2x2 Jacobi rotations across the four
  fundamental supercell reciprocal vectors ``B_1, B_2, B_1+B_2, B_1-B_2``.
  Because ``rot`` is orthogonal with ``det(rot) == +1``, the Slater determinant
  ``det[Psi(R)]``, total UHF energy, and Nyquist-free subspace are preserved to
  machine precision while delocalized canonical combinations are rotated into
  maximally localized orbitals.
  """
  nc = int(psi_c.shape[0])
  if nc <= 1:
    return psi_c
  rec = 2.0 * np.pi * np.linalg.inv(sim_lat)
  g_shell = (rec[0], rec[1], rec[0] + rec[1], rec[0] - rec[1])
  flat = psi_c.reshape(nc, -1)
  r_flat = r_grid.reshape(-1, 2)
  mats = []
  for g_vec in g_shell:
    ph = r_flat @ g_vec
    c_w = np.cos(ph) * d_area
    s_w = np.sin(ph) * d_area
    mats.append((flat * c_w[None, :]) @ flat.T)
    mats.append((flat * s_w[None, :]) @ flat.T)

  rot = np.eye(nc, dtype=np.float64)
  for _ in range(int(max_sweeps)):
    max_sin = 0.0
    for p in range(nc):
      for q in range(p + 1, nc):
        a_val = 0.0
        b_val = 0.0
        for m in mats:
          d_pq = m[p, p] - m[q, q]
          m_pq = m[p, q]
          a_val += m_pq * m_pq - 0.25 * d_pq * d_pq
          b_val += m_pq * d_pq
        theta = 0.25 * float(np.arctan2(b_val, -a_val))
        if abs(theta) > 1.0e-12:
          c_t = float(np.cos(theta))
          s_t = float(np.sin(theta))
          max_sin = max(max_sin, abs(s_t))
          for m in mats:
            row_p = c_t * m[p, :] + s_t * m[q, :]
            row_q = -s_t * m[p, :] + c_t * m[q, :]
            m[p, :] = row_p
            m[q, :] = row_q
            col_p = c_t * m[:, p] + s_t * m[:, q]
            col_q = -s_t * m[:, p] + c_t * m[:, q]
            m[:, p] = col_p
            m[:, q] = col_q
          rot_p = c_t * rot[p, :] + s_t * rot[q, :]
          rot_q = -s_t * rot[p, :] + c_t * rot[q, :]
          rot[p, :] = rot_p
          rot[q, :] = rot_q
    if max_sin < 1.0e-11:
      break
  if float(np.linalg.det(rot)) < 0.0:
    rot[0, :] *= -1.0
  return np.einsum('ab,bxy->axy', rot, psi_c)


def solve_moire_plane_wave_uhf(
    cfg: Any,
    *,
    seed: int = 0,
    grid_n: Optional[Union[int, Sequence[int]]] = None,
    maxiter: Optional[int] = None,
    seed_mode: Optional[str] = None,
    fourier_norm_tol: float = 1.0e-7,
    max_pw_modes: int = 2048,
    check_network_representability: bool = False,
) -> MoirePlaneWaveUHF:
  """Solves 2D periodic plane-wave Unrestricted Hartree-Fock on ``cfg.system.lattice``."""
  spec = _extract_hamiltonian_spec_from_cfg(cfg)
  if check_network_representability:
    _check_network_supercell_representability(cfg, spec['sim_lat'])

  pt_cfg = cfg.get('pretrain') if 'pretrain' in cfg else None
  if grid_n is None and pt_cfg is not None:
    grid_n = pt_cfg.get('grid_n', None)
  n1, n2 = _normalize_or_select_grid_shape(spec, grid_n)

  if maxiter is None:
    maxiter = int(pt_cfg.get('uhf_maxiter', 400)) if pt_cfg is not None else 400
  if seed_mode is None:
    seed_mode = (
        str(pt_cfg.get('seed_mode', 'auto')).strip().lower()
        if pt_cfg is not None
        else 'auto'
    )
  else:
    seed_mode = str(seed_mode).strip().lower()
  if seed_mode not in ('auto', 'wigner', 'bloch'):
    raise ValueError(
        f"pretrain.seed_mode must be 'auto', 'wigner', or 'bloch', got {seed_mode!r}."
    )

  sim_lat = spec['sim_lat']
  inv_lat = np.linalg.inv(sim_lat)
  rec_rows = 2.0 * np.pi * inv_lat
  omega = abs(float(np.linalg.det(sim_lat)))
  d_area = omega / float(n1 * n2)

  u1_1d = np.arange(n1, dtype=np.float64) / float(n1)
  u2_1d = np.arange(n2, dtype=np.float64) / float(n2)
  u1, u2 = np.meshgrid(u1_1d, u2_1d, indexing='ij')
  r_grid = u1[..., None] * sim_lat[:, 0] + u2[..., None] * sim_lat[:, 1]

  k1_full = np.fft.fftfreq(n1) * float(n1)
  k2_full = np.fft.fftfreq(n2) * float(n2)
  k2_rfft = np.fft.rfftfreq(n2) * float(n2)

  m1_f, m2_f = np.meshgrid(k1_full, k2_full, indexing='ij')
  gx_f = m1_f * rec_rows[0, 0] + m2_f * rec_rows[1, 0]
  gy_f = m1_f * rec_rows[0, 1] + m2_f * rec_rows[1, 1]
  interior_f = (np.abs(np.round(m1_f)) < (n1 // 2)) & (
      np.abs(np.round(m2_f)) < (n2 // 2)
  )

  m1_r, m2_r = np.meshgrid(k1_full, k2_rfft, indexing='ij')
  gx_r = m1_r * rec_rows[0, 0] + m2_r * rec_rows[1, 0]
  gy_r = m1_r * rec_rows[0, 1] + m2_r * rec_rows[1, 1]
  gnorm_r = np.sqrt(gx_r**2 + gy_r**2)
  # Strictly exclude Nyquist lines m1 == -n1/2 and m2 == +n2/2 so every orbital
  # mode has a distinct +-G partner inside the discrete grid and continuous
  # overlaps & kinetic energies equal discrete grid sums identically:
  interior_r = (np.abs(np.round(m1_r)) < (n1 // 2)) & (
      np.round(m2_r) < (n2 // 2)
  )

  t_k_blocks = tuple(
      0.5
      * (
          wb[0, 0] * gx_r**2
          + 2.0 * wb[0, 1] * gx_r * gy_r
          + wb[1, 1] * gy_r**2
      )
      for wb in spec['w_inv_mass']
  )

  eps_r = float(spec['dielectric_constant'])
  d_bohr = float(spec['interlayer_distance'])
  inter_charge_sign = +1.0 if bool(spec['same_charge_valleys']) else -1.0

  w_intra0_r, w_intra1_r, w_inter_unsigned_r = (
      moire_ewald.dual_gate_fourier_kernels(
          gnorm_r,
          interlayer_distance=d_bohr,
          dielectric_constant=eps_r,
          include_gates=bool(spec.get('include_gates', False)),
          gate_distance=spec.get('gate_distance', None),
          gate_distance_bottom=spec.get('gate_distance_bottom', None),
          gate_distance_top=spec.get('gate_distance_top', None),
          dielectric_constant_parallel=spec.get(
              'dielectric_constant_parallel', None
          ),
          dielectric_constant_perp=spec.get('dielectric_constant_perp', None),
      )
  )
  w_intra_r = w_intra0_r
  w_inter_r = inter_charge_sign * w_inter_unsigned_r
  delta_00 = np.zeros((n1, n2), dtype=np.float64)
  delta_00[0, 0] = 1.0 / d_area
  w_intra_real = np.fft.irfft2(
      w_intra0_r * np.fft.rfft2(delta_00), s=(n1, n2)
  )
  w_intra1_real = (
      w_intra_real
      if np.array_equal(w_intra1_r, w_intra0_r)
      else np.fft.irfft2(w_intra1_r * np.fft.rfft2(delta_00), s=(n1, n2))
  )

  v_blocks = _evaluate_block_moire_potentials_on_grid(spec, r_grid)
  e_ewald_const = _compute_ewald_self_and_g0_constant_hartree(spec)

  nspins = spec['nspins']
  active_specs = _active_channel_specs(nspins)
  block_ids_all = _channel_block_ids(nspins, spec['is_moire'])

  orb_ch_idx: List[int] = []
  orb_blk_idx: List[int] = []
  for ch_i, count, _ in active_specs:
    b_id = block_ids_all[ch_i]
    for _ in range(count):
      orb_ch_idx.append(ch_i)
      orb_blk_idx.append(b_id)
  n_tot = len(orb_ch_idx)
  orb_ch_arr = np.array(orb_ch_idx, dtype=np.int32)
  orb_blk_arr = np.array(orb_blk_idx, dtype=np.int32)

  v_orb = np.stack([v_blocks[b] for b in orb_blk_idx], axis=0)
  t_k_orb = np.stack([t_k_blocks[b] for b in orb_blk_idx], axis=0)
  a_char = _average_lattice_period(spec['prim_lat'])
  t_precond_scale = max(float(5.0 / max(a_char**2, 1.0)), 1.0e-5)
  p_half_unmasked = 1.0 / np.sqrt(1.0 + t_k_orb / t_precond_scale)
  p_half_r = np.where(interior_r[None, :, :], p_half_unmasked, 0.0)

  ch_groups = [
      np.where(orb_ch_arr == ch_i)[0] for ch_i, _, _ in active_specs
  ]
  use_coplanar_single_hartree = len(v_blocks) > 2
  blk0_mask = orb_blk_arr == 0
  blk1_mask = orb_blk_arr == 1
  has_blk0 = bool(np.any(blk0_mask))
  has_blk1 = bool(np.any(blk1_mask))

  fock_pair_specs = []
  for grp in ch_groups:
    nc = grp.size
    ii, jj = np.triu_indices(nc)
    diag_wt = np.where(ii == jj, 0.5, 1.0)
    blk_id = int(orb_blk_arr[grp[0]])
    w_fock_r = (
        w_intra1_r
        if (not use_coplanar_single_hartree and blk_id == 1)
        else w_intra0_r
    )
    fock_pair_specs.append((grp, nc, ii, jj, diag_wt, w_fock_r))

  def eval_energy_and_grad(psi: np.ndarray):
    psi_r = np.fft.rfft2(psi, axes=(1, 2))
    t_psi = np.fft.irfft2(t_k_orb * psi_r, s=(n1, n2), axes=(1, 2))
    e_kin = float(np.sum(psi * t_psi) * d_area)
    e_moire = float(np.sum(v_orb * (psi**2)) * d_area)

    dens = psi**2
    if use_coplanar_single_hartree:
      n_tot_grid = np.sum(dens, axis=0)
      vh_common = np.fft.irfft2(
          w_intra_r * np.fft.rfft2(n_tot_grid), s=(n1, n2)
      )
      vh_orb = np.broadcast_to(vh_common[None, :, :], psi.shape)
    else:
      n0_grid = (
          np.sum(dens[blk0_mask], axis=0)
          if has_blk0
          else np.zeros((n1, n2), dtype=np.float64)
      )
      n1_grid = (
          np.sum(dens[blk1_mask], axis=0)
          if has_blk1
          else np.zeros((n1, n2), dtype=np.float64)
      )
      n0_k = np.fft.rfft2(n0_grid) if has_blk0 else None
      n1_k = np.fft.rfft2(n1_grid) if has_blk1 else None

      vh_orb = np.zeros_like(psi)
      if has_blk0:
        vh0_k = w_intra0_r * n0_k + (w_inter_r * n1_k if has_blk1 else 0.0)
        vh0 = np.fft.irfft2(vh0_k, s=(n1, n2))
        vh_orb[blk0_mask] = vh0[None, :, :]
      if has_blk1:
        vh1_k = w_intra1_r * n1_k + (w_inter_r * n0_k if has_blk0 else 0.0)
        vh1 = np.fft.irfft2(vh1_k, s=(n1, n2))
        vh_orb[blk1_mask] = vh1[None, :, :]

    e_hartree = 0.5 * float(np.sum(dens * vh_orb) * d_area)
    g_psi = 2.0 * d_area * (t_psi + (v_orb + vh_orb) * psi)

    e_fock_total = 0.0
    e_fock_offdiag = 0.0
    for grp, nc, ii, jj, diag_wt, w_fock_r in fock_pair_specs:
      psi_c = psi[grp]
      rij = psi_c[ii] * psi_c[jj]
      vij = np.fft.irfft2(
          w_fock_r[None, :, :] * np.fft.rfft2(rij, axes=(1, 2)),
          s=(n1, n2),
          axes=(1, 2),
      )
      pair_integrals = np.sum(rij * vij, axis=(1, 2)) * d_area
      e_fock_total -= float(np.sum(diag_wt * pair_integrals))
      if nc > 1:
        e_fock_offdiag -= float(np.sum(pair_integrals[ii != jj]))
      v_mat = np.zeros((nc, nc, n1, n2), dtype=np.float64)
      v_mat[ii, jj] = vij
      v_mat[jj, ii] = vij
      g_psi[grp] -= (2.0 * d_area) * np.einsum('abxy,bxy->axy', v_mat, psi_c)

    e_coul = e_ewald_const + e_hartree + e_fock_total
    e_tot = e_kin + e_moire + e_coul
    return e_tot, g_psi, (e_kin, e_moire, e_coul, e_fock_offdiag)

  def unpack_psi_and_pbs(z_flat: np.ndarray):
    z = z_flat.reshape(n_tot, n1, n2)
    raw = np.fft.irfft2(
        p_half_r * np.fft.rfft2(z, axes=(1, 2)),
        s=(n1, n2),
        axes=(1, 2),
    )
    psi = np.empty_like(raw)
    pbs = []
    for grp in ch_groups:
      psi_g, pb_g = _lowdin_orthonormalize_and_pullback(raw[grp], d_area)
      psi[grp] = psi_g
      pbs.append((grp, pb_g))
    return psi, pbs

  def build_gaussian_orbital_seed(
      jitter_idx: int, rng_loc: np.random.Generator
  ) -> np.ndarray:
    """Builds localized Gaussian seed orbitals around classical Wigner minima."""
    if len(nspins) in (2, 4):
      if len(nspins) == 4:
        b0_up, b0_dn, b1_up, b1_dn = (int(x) for x in nspins)
      elif spec['is_moire']:
        b0_up, b0_dn, b1_up, b1_dn = int(nspins[0]), 0, int(nspins[1]), 0
      else:
        b0_up, b0_dn, b1_up, b1_dn = int(nspins[0]), int(nspins[1]), 0, 0

      v0_grid, v1_grid = v_blocks[0], v_blocks[1]
      v0_span = float(np.max(v0_grid) - np.min(v0_grid))
      v1_span = float(np.max(v1_grid) - np.min(v1_grid))
      jit0 = (0.05 * max(v0_span, 1e-4)) if jitter_idx > 0 else 0.0
      jit1 = (0.05 * max(v1_span, 1e-4)) if jitter_idx > 0 else 0.0

      c0_up, c0_dn = _greedy_classical_centers_and_spins(
          b0_up,
          b0_dn,
          v0_grid,
          np.zeros_like(v0_grid),
          w_intra_real,
          r_grid,
          sim_lat,
          rng_loc,
          jitter_scale_ha=jit0,
      )
      bias_for_b1 = np.zeros_like(v1_grid)
      if (b1_up + b1_dn) > 0 and (b0_up + b0_dn) > 0:
        c0_all = np.concatenate([c0_up, c0_dn], axis=0)
        n0_seed = np.zeros_like(v0_grid)
        # Centers come from r_grid; inverting an oblique lattice can yield
        # values like 23.999999999999996 for grid node 24.
        indices0 = np.rint(
            (c0_all @ inv_lat.T) * np.array([n1, n2], dtype=np.float64)
        ).astype(int)
        for ii0, jj0 in indices0:
          n0_seed[ii0 % n1, jj0 % n2] += 1.0 / d_area
        bias_for_b1 = np.fft.irfft2(
            w_inter_r * np.fft.rfft2(n0_seed), s=(n1, n2)
        )
      c1_up, c1_dn = _greedy_classical_centers_and_spins(
          b1_up,
          b1_dn,
          v1_grid,
          bias_for_b1,
          w_intra1_real,
          r_grid,
          sim_lat,
          rng_loc,
          jitter_scale_ha=jit1,
      )

      if len(nspins) == 4:
        centers_by_ch = {0: c0_up, 1: c0_dn, 2: c1_up, 3: c1_dn}
      elif spec['is_moire']:
        centers_by_ch = {0: c0_up, 1: c1_up}
      else:
        centers_by_ch = {0: c0_up, 1: c0_dn}
    else:
      centers_by_ch = {}
      n_prev_seed = np.zeros((n1, n2), dtype=np.float64)
      n_prev_count = 0
      for b_id in range(len(v_blocks)):
        b_up = int(nspins[2 * b_id])
        b_dn = int(nspins[2 * b_id + 1])
        vb = v_blocks[b_id]
        vb_span = float(np.max(vb) - np.min(vb))
        jit_b = (0.05 * max(vb_span, 1e-4)) if jitter_idx > 0 else 0.0
        if (b_up + b_dn) > 0 and n_prev_count > 0:
          bias_b = np.fft.irfft2(
              w_intra_r * np.fft.rfft2(n_prev_seed), s=(n1, n2)
          )
        else:
          bias_b = np.zeros_like(vb)
        cb_up, cb_dn = _greedy_classical_centers_and_spins(
            b_up,
            b_dn,
            vb,
            bias_b,
            w_intra_real,
            r_grid,
            sim_lat,
            rng_loc,
            jitter_scale_ha=jit_b,
        )
        centers_by_ch[2 * b_id] = cb_up
        centers_by_ch[2 * b_id + 1] = cb_dn
        if (b_up + b_dn) > 0:
          cb_all = np.concatenate([cb_up, cb_dn], axis=0)
          # Centers come from r_grid; inverting an oblique lattice can yield
          # values like 23.999999999999996 for grid node 24.
          indices = np.rint(
              (cb_all @ inv_lat.T) * np.array([n1, n2], dtype=np.float64)
          ).astype(int)
          for ii_b, jj_b in indices:
            n_prev_seed[ii_b % n1, jj_b % n2] += 1.0 / d_area
          n_prev_count += b_up + b_dn

    d_nn = float(np.sqrt(omega / max(float(n_tot), 1.0)))
    sigma0 = float(np.clip(0.18 * d_nn, 0.05 * a_char, 0.35 * a_char))
    r_flat = r_grid.reshape(-1, 2)
    psi_list = []
    for ch_i, count, _ in active_specs:
      ctrs = centers_by_ch[ch_i]
      disp = _min_image_displacements_np(r_flat, ctrs, sim_lat)
      for alpha in range(count):
        dr2 = np.sum(disp[:, alpha, :] ** 2, axis=-1).reshape(n1, n2)
        g = np.exp(-dr2 / (4.0 * sigma0**2))
        g = g / float(np.sqrt(max(float(np.sum(g**2) * d_area), 1e-30)))
        psi_list.append(g)
    return np.stack(psi_list, axis=0)

  def build_bloch_eigenstate_seed(rng_loc: np.random.Generator) -> np.ndarray:
    """Builds lowest 1-body interior plane-wave eigenstates of ``T_b + V_b``."""
    gnorm_f = np.where(interior_f, np.sqrt(gx_f**2 + gy_f**2), np.inf)
    n_int_total = int(np.sum(interior_f))
    order_g = np.argsort(gnorm_f.ravel())
    n_basis = min(max(4 * n_tot + 25, 121), n_int_total)
    sel_flat = order_g[:n_basis]
    ig_b = sel_flat // n2
    jg_b = sel_flat % n2
    gx_b = gx_f[ig_b, jg_b]
    gy_b = gy_f[ig_b, jg_b]
    m1_b = np.round(m1_f[ig_b, jg_b]).astype(np.int64)
    m2_b = np.round(m2_f[ig_b, jg_b]).astype(np.int64)
    dm1 = (m1_b[:, None] - m1_b[None, :]) % n1
    dm2 = (m2_b[:, None] - m2_b[None, :]) % n2

    eig_grids = {}
    for b_id in range(len(v_blocks)):
      if not np.any(orb_blk_arr == b_id):
        continue
      wb = spec['w_inv_mass'][b_id]
      t_diag = 0.5 * (
          wb[0, 0] * gx_b**2 + 2.0 * wb[0, 1] * gx_b * gy_b + wb[1, 1] * gy_b**2
      )
      v_fft = np.fft.fft2(v_blocks[b_id]) / float(n1 * n2)
      h_mat = v_fft[dm1, dm2].astype(np.complex128)
      h_mat[np.arange(n_basis), np.arange(n_basis)] += t_diag
      h_mat = 0.5 * (h_mat + h_mat.conj().T)
      _, evecs = np.linalg.eigh(h_mat)
      eig_grids[b_id] = evecs

    psi_list = []
    for ch_i, count, _ in active_specs:
      b_id = block_ids_all[ch_i]
      evecs = eig_grids[b_id]
      raw_ch = np.zeros((count, n1, n2), dtype=np.float64)
      for alpha in range(count):
        c_full = np.zeros((n1, n2), dtype=np.complex128)
        c_full[ig_b, jg_b] = evecs[:, alpha]
        orb_c = np.fft.ifft2(c_full) * float(n1 * n2)
        re_norm = float(np.sum(np.real(orb_c) ** 2))
        im_norm = float(np.sum(np.imag(orb_c) ** 2))
        orb_r = np.real(orb_c) if re_norm >= im_norm else np.imag(orb_c)
        orb_r = orb_r + 0.02 * rng_loc.normal(size=(n1, n2)) * float(
            np.std(orb_r) + 1.0 / np.sqrt(omega)
        )
        raw_ch[alpha] = orb_r
      psi_ch, _ = _lowdin_orthonormalize_and_pullback(raw_ch, d_area)
      for alpha in range(count):
        psi_list.append(psi_ch[alpha])
    return np.stack(psi_list, axis=0)

  rng_master = np.random.default_rng(int(seed))
  candidate_seeds: List[Tuple[str, np.ndarray]] = []
  if seed_mode in ('auto', 'wigner'):
    candidate_seeds.append(
        ('wigner_0', build_gaussian_orbital_seed(0, rng_master))
    )
    if n_tot > 1:
      candidate_seeds.append(
          ('wigner_1', build_gaussian_orbital_seed(1, rng_master))
      )
  if seed_mode in ('auto', 'bloch'):
    candidate_seeds.append(('bloch', build_bloch_eigenstate_seed(rng_master)))

  gtol = 1.0e-8
  best_result = None
  for label, psi0 in candidate_seeds:
    # Project seed strictly onto the Nyquist-free interior subspace first:
    psi0_int = np.fft.irfft2(
        interior_r[None, :, :] * np.fft.rfft2(psi0, axes=(1, 2)),
        s=(n1, n2),
        axes=(1, 2),
    )
    psi0_ortho = np.empty_like(psi0_int)
    for grp in ch_groups:
      psi0_ortho[grp], _ = _lowdin_orthonormalize_and_pullback(
          psi0_int[grp], d_area
      )
    z0_k = np.where(
        interior_r[None, :, :],
        np.fft.rfft2(psi0_ortho, axes=(1, 2)) / p_half_unmasked,
        0.0,
    )
    z0 = np.fft.irfft2(z0_k, s=(n1, n2), axes=(1, 2)).ravel()

    def objective_and_grad(z_flat: np.ndarray):
      psi_cur, pbs_cur = unpack_psi_and_pbs(z_flat)
      etot, g_psi, _ = eval_energy_and_grad(psi_cur)
      g_raw = np.empty_like(psi_cur)
      for grp_idx, pb_fn in pbs_cur:
        g_raw[grp_idx] = pb_fn(g_psi[grp_idx])
      gz = np.fft.irfft2(
          p_half_r * np.fft.rfft2(g_raw, axes=(1, 2)),
          s=(n1, n2),
          axes=(1, 2),
      )
      return float(etot), gz.ravel()

    if int(maxiter) > 0:
      opt_res = scipy_optimize.minimize(
          objective_and_grad,
          z0,
          jac=True,
          method='L-BFGS-B',
          options={'gtol': gtol, 'ftol': 1.0e-13, 'maxiter': int(maxiter)},
      )
      x_final = opt_res.x
      psi_opt, _ = unpack_psi_and_pbs(x_final)
      _, gz_final = objective_and_grad(x_final)
      grad_inf = float(np.max(np.abs(gz_final)))
      nit_val = int(getattr(opt_res, 'nit', 0))
      msg_str = str(getattr(opt_res, 'message', ''))
      is_conv = bool(opt_res.success) or (grad_inf <= 10.0 * gtol)
    else:
      psi_opt = psi0_ortho
      _, gz_final = objective_and_grad(z0)
      grad_inf = float(np.max(np.abs(gz_final)))
      nit_val = 0
      msg_str = 'maxiter=0 (unoptimized initial seed)'
      is_conv = grad_inf <= 10.0 * gtol

    e_tot_opt, _, parts_opt = eval_energy_and_grad(psi_opt)
    take_candidate = False
    if best_result is None:
      take_candidate = True
    else:
      prev_e, prev_conv = best_result[0], best_result[4]
      if is_conv and not prev_conv and e_tot_opt <= prev_e + 1.0e-5:
        take_candidate = True
      elif is_conv == prev_conv and e_tot_opt < prev_e - 1.0e-7:
        take_candidate = True
      elif not is_conv and prev_conv and e_tot_opt < prev_e - 1.0e-5:
        take_candidate = True
    if take_candidate:
      best_result = (
          e_tot_opt,
          psi_opt,
          parts_opt,
          label,
          is_conv,
          grad_inf,
          nit_val,
          msg_str,
      )

  assert best_result is not None
  (
      uhf_energy_ha,
      psi_best,
      (e_kin_ha, e_moire_ha, e_coul_ha, e_ex_ha),
      win_label,
      win_converged,
      win_grad_inf,
      win_nit,
      win_msg,
  ) = best_result

  # Rotate each channel into maximally localized periodic Wannier orbitals
  # (SO(N_c), det=+1) so det[Psi(R)] and E_UHF are invariant while orbital
  # targets and initial walker probabilities are canonically localized:
  psi_best = psi_best.copy()
  for grp in ch_groups:
    if grp.size > 1:
      psi_best[grp] = _localize_channel_orbitals_wannier(
          psi_best[grp], r_grid, sim_lat, d_area
      )
  _, _, (_, _, _, e_ex_ha) = eval_energy_and_grad(psi_best)

  r_flat_grid = r_grid.reshape(-1, 2)
  orb_sigmas = []
  for idx_o in range(n_tot):
    ni = psi_best[idx_o] ** 2
    peak_ij = np.unravel_index(int(np.argmax(ni)), ni.shape)
    r_pk = r_grid[peak_ij][None, :]
    disp_pk = _min_image_displacements_np(r_flat_grid, r_pk, sim_lat)[:, 0, :]
    r_cm = r_pk + np.sum((ni.ravel()[:, None] * disp_pk), axis=0) * d_area
    disp_cm = _min_image_displacements_np(r_flat_grid, r_cm, sim_lat)[:, 0, :]
    var_2d = float(np.sum(ni.ravel() * np.sum(disp_cm**2, axis=-1)) * d_area)
    orb_sigmas.append(np.sqrt(max(0.5 * var_2d, 1.0)))
  rec_mcmc_width = float(np.clip(np.median(orb_sigmas), 0.5, 0.25 * a_char))
  if n_tot > 0:
    # Both UHF burn-in and pretraining propose all N positions simultaneously.
    # Keep their initial total RMS displacement on the single-orbital scale;
    # pretraining subsequently adapts this starting value via acceptance.
    rec_mcmc_width = float(rec_mcmc_width / np.sqrt(float(n_tot)))

  # Export strictly interior half-space Fourier modes:
  # m1 in [-(n1/2 - 1), +(n1/2 - 1)], m2 in [-(n2/2 - 1), +(n2/2 - 1)] with
  # (m1 > 0) or (m1 == 0 and m2 > 0). Because psi_best has zero Nyquist weight,
  # every non-zero mode has exact degeneracy 2 and matches the solver's kinetic
  # operator and continuous overlaps identically.
  c_fft = np.fft.fft2(psi_best, axes=(1, 2)) / float(n1 * n2)
  h1 = n1 // 2
  h2 = n2 // 2
  candidate_modes = []
  for m1 in range(-(h1 - 1), h1):
    for m2 in range(-(h2 - 1), h2):
      if not (m1 > 0 or (m1 == 0 and m2 > 0)):
        continue
      i1 = m1 % n1
      i2 = m2 % n2
      coeffs = c_fft[:, i1, i2]
      power = float(2.0 * np.max(np.abs(coeffs) ** 2) * omega)
      g_bohr = m1 * rec_rows[0] + m2 * rec_rows[1]
      candidate_modes.append(
          (
              power,
              g_bohr,
              2.0 * np.real(coeffs),
              -2.0 * np.imag(coeffs),
          )
      )

  candidate_modes.sort(key=lambda item: item[0], reverse=True)
  tot_ac_power = sum(item[0] for item in candidate_modes)
  kept_modes = []
  cum_power = 0.0
  for item in candidate_modes:
    if len(kept_modes) >= int(max_pw_modes):
      break
    kept_modes.append(item)
    cum_power += item[0]
    if tot_ac_power > 0.0 and (tot_ac_power - cum_power) <= fourier_norm_tol * max(
        tot_ac_power, 1.0
    ):
      break

  default_dtype = jnp.ones(()).dtype
  if kept_modes:
    gvecs_arr = np.stack([m[1] for m in kept_modes], axis=0)
    cos_all = np.stack([m[2] for m in kept_modes], axis=0)
    sin_all = np.stack([m[3] for m in kept_modes], axis=0)
  else:
    gvecs_arr = np.zeros((0, 2), dtype=np.float64)
    cos_all = np.zeros((0, n_tot), dtype=np.float64)
    sin_all = np.zeros((0, n_tot), dtype=np.float64)
  c0_all = np.real(c_fft[:, 0, 0])

  scales = np.zeros(n_tot, dtype=np.float64)
  for idx_o in range(n_tot):
    ipr = float(np.sum(psi_best[idx_o] ** 4) * d_area)
    scales[idx_o] = 1.0 / np.sqrt(max(ipr, 1.0e-30))
  log_scale_sum = float(np.sum(np.log(scales)))

  c0_tuples = []
  cc_tuples = []
  cs_tuples = []
  gp_tuples = []
  for grp in ch_groups:
    sc_g = scales[grp]
    c0_tuples.append(jnp.asarray(c0_all[grp] * sc_g, dtype=default_dtype))
    cc_tuples.append(
        jnp.asarray(cos_all[:, grp] * sc_g[None, :], dtype=default_dtype)
    )
    cs_tuples.append(
        jnp.asarray(sin_all[:, grp] * sc_g[None, :], dtype=default_dtype)
    )
    probs_g = (psi_best[grp] ** 2).reshape(grp.size, -1) * d_area
    probs_g = probs_g / np.sum(probs_g, axis=1, keepdims=True)
    gp_tuples.append(probs_g)

  if win_converged:
    logging.info(
        'Converged 2D plane-wave UHF (seed=%s, grid=%dx%d, M_pw=%d, nit=%d, '
        '||grad||_inf=%.2e): E_UHF = %.8f E_h (T=%.6f, V_moire=%.6f, '
        'V_coul=%.6f, E_x=%.6f E_h), mcmc_width=%.2f Bohr',
        win_label,
        n1,
        n2,
        gvecs_arr.shape[0],
        win_nit,
        win_grad_inf,
        uhf_energy_ha,
        e_kin_ha,
        e_moire_ha,
        e_coul_ha,
        e_ex_ha,
        rec_mcmc_width,
    )
  else:
    logging.warning(
        'Approximate/unfinished 2D plane-wave UHF pretraining state '
        '(converged=False, seed=%s, grid=%dx%d, nit=%d/%d, ||grad||_inf=%.2e, '
        'status=%r): E_UHF = %.8f E_h (T=%.6f, V_moire=%.6f, V_coul=%.6f, '
        'E_x=%.6f E_h), mcmc_width=%.2f Bohr. Increase pretrain.uhf_maxiter '
        'if exact HF stationarity is required.',
        win_label,
        n1,
        n2,
        win_nit,
        int(maxiter),
        win_grad_inf,
        win_msg,
        uhf_energy_ha,
        e_kin_ha,
        e_moire_ha,
        e_coul_ha,
        e_ex_ha,
        rec_mcmc_width,
    )

  return MoirePlaneWaveUHF(
      nspins=nspins,
      sim_lattice_bohr=sim_lat.copy(),
      gvecs_bohr_inv=jnp.asarray(gvecs_arr, dtype=default_dtype),
      const_coeffs_scaled=tuple(c0_tuples),
      cos_coeffs_scaled=tuple(cc_tuples),
      sin_coeffs_scaled=tuple(cs_tuples),
      log_scale_sum=log_scale_sum,
      grid_probs=tuple(gp_tuples),
      grid_shape=(n1, n2),
      uhf_energy_hartree=uhf_energy_ha,
      kinetic_energy_hartree=e_kin_ha,
      moire_energy_hartree=e_moire_ha,
      coulomb_energy_hartree=e_coul_ha,
      exchange_energy_hartree=e_ex_ha,
      recommended_mcmc_width_bohr=rec_mcmc_width,
      selected_seed_label=win_label,
      converged=win_converged,
      grad_norm_inf=win_grad_inf,
      nit=win_nit,
      termination_message=win_msg,
  )


def solve_and_broadcast_moire_uhf(
    cfg: Any,
    *,
    seed: int = 0,
) -> MoirePlaneWaveUHF:
  """Solves 2D plane-wave UHF on host 0 and broadcasts identically to all hosts."""
  spec = _extract_hamiltonian_spec_from_cfg(cfg)
  _check_network_supercell_representability(cfg, spec['sim_lat'])

  if jax.process_count() <= 1:
    return solve_moire_plane_wave_uhf(
        cfg, seed=seed, check_network_representability=False
    )

  nspins = spec['nspins']
  active_specs = _active_channel_specs(nspins)
  default_dtype = jnp.ones(()).dtype

  if jax.process_index() == 0:
    uhf_host0 = solve_moire_plane_wave_uhf(
        cfg, seed=seed, check_network_representability=False
    )
    meta = jnp.array(
        [
            uhf_host0.grid_shape[0],
            uhf_host0.grid_shape[1],
            uhf_host0.gvecs_bohr_inv.shape[0],
        ],
        dtype=jnp.int32,
    )
  else:
    uhf_host0 = None
    meta = jnp.zeros((3,), dtype=jnp.int32)

  meta = multihost_utils.broadcast_one_to_all(meta)
  n1 = int(meta[0])
  n2 = int(meta[1])
  m_pw = int(meta[2])

  if uhf_host0 is None:
    uhf_local = MoirePlaneWaveUHF(
        nspins=nspins,
        sim_lattice_bohr=spec['sim_lat'].copy(),
        gvecs_bohr_inv=jnp.zeros((m_pw, 2), dtype=default_dtype),
        const_coeffs_scaled=tuple(
            jnp.zeros((count,), dtype=default_dtype)
            for _, count, _ in active_specs
        ),
        cos_coeffs_scaled=tuple(
            jnp.zeros((m_pw, count), dtype=default_dtype)
            for _, count, _ in active_specs
        ),
        sin_coeffs_scaled=tuple(
            jnp.zeros((m_pw, count), dtype=default_dtype)
            for _, count, _ in active_specs
        ),
        log_scale_sum=0.0,
        grid_probs=tuple(
            np.full(
                (count, n1 * n2),
                1.0 / float(n1 * n2),
                dtype=np.float64,
            )
            for _, count, _ in active_specs
        ),
        grid_shape=(n1, n2),
        uhf_energy_hartree=0.0,
        kinetic_energy_hartree=0.0,
        moire_energy_hartree=0.0,
        coulomb_energy_hartree=0.0,
        exchange_energy_hartree=0.0,
        recommended_mcmc_width_bohr=1.0,
        selected_seed_label='broadcast',
        converged=True,
        grad_norm_inf=0.0,
        nit=0,
        termination_message='',
    )
  else:
    uhf_local = uhf_host0

  return uhf_local.broadcast_multihost()


def _assemble_block_diagonal_target(
    blocks: Sequence[jnp.ndarray],
) -> jnp.ndarray:
  """Combines ``[(B, n_0, n_0), ...]`` channel orbital blocks into ``(B, N, N)``."""
  if len(blocks) == 1:
    return blocks[0]
  return jax.vmap(lambda *mats: jax.scipy.linalg.block_diag(*mats))(*blocks)


def make_moire_uhf_pretrain_step(
    batch_orbitals: networks.OrbitalFnLike,
    batch_network: networks.LogFermiNetLike,
    optimizer_update: optax.TransformUpdateFn,
    uhf_scf: MoirePlaneWaveUHF,
    *,
    batch_size: int,
    full_det: bool = True,
    scf_fraction: float = 1.0,
    mcmc_steps: int = 10,
    ndim: int = 2,
    lattice: Optional[np.ndarray] = None,
):
  """Creates one ``pmap``-compatible 2D plane-wave UHF pretraining step."""
  if scf_fraction < 0.0 or scf_fraction > 1.0:
    raise ValueError(f'scf_fraction must be in [0, 1], got {scf_fraction}.')

  if scf_fraction < 1.0e-6:

    def mcmc_network(full_params, pos, spins, atoms, charges):
      return batch_network(full_params['ferminet'], pos, spins, atoms, charges)

  elif scf_fraction > 1.0 - 1.0e-6:

    def mcmc_network(full_params, pos, spins, atoms, charges):
      del full_params, spins, atoms, charges
      return uhf_scf.eval_slater(pos)[1]

  else:

    def mcmc_network(full_params, pos, spins, atoms, charges):
      log_fn = batch_network(
          full_params['ferminet'], pos, spins, atoms, charges
      )
      log_uhf = uhf_scf.eval_slater(pos)[1]
      return (1.0 - scf_fraction) * log_fn + scf_fraction * log_uhf

  sim_lat = uhf_scf.sim_lattice_bohr if lattice is None else lattice
  mcmc_step = mcmc.make_mcmc_step(
      mcmc_network,
      batch_per_device=batch_size,
      steps=max(1, int(mcmc_steps)),
      ndim=ndim,
      lattice=sim_lat,
  )

  def loss_fn(params: networks.ParamTree, data: networks.FermiNetData):
    target_blocks = uhf_scf.eval_orbitals(data.positions)
    orbitals = batch_orbitals(
        params, data.positions, data.spins, data.atoms, data.charges
    )
    cnorm = lambda x, y: jnp.real((x - y) * jnp.conj(x - y))
    if full_det:
      target_full = _assemble_block_diagonal_target(target_blocks)
      mse = jnp.mean(cnorm(target_full[:, None, ...], orbitals[0]))
    else:
      mse = sum(
          jnp.mean(cnorm(t_blk[:, None, ...], o_blk))
          for t_blk, o_blk in zip(target_blocks, orbitals, strict=True)
      )
    return constants.pmean(mse)

  def pretrain_step(data, params, state, key, mcmc_width):
    val_and_grad = jax.value_and_grad(loss_fn, argnums=0)
    loss_val, grad = val_and_grad(params, data)
    grad = constants.pmean(grad)
    updates, state = optimizer_update(grad, state, params)
    params = optax.apply_updates(params, updates)
    full_params = {'ferminet': params}
    data, pmove = mcmc_step(full_params, data, key, width=mcmc_width)
    return data, params, state, loss_val, pmove

  return pretrain_step


def pretrain_moire_uhf(
    *,
    params: networks.ParamTree,
    positions: jnp.ndarray,
    spins: jnp.ndarray,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
    batch_network: Any,
    batch_orbitals: networks.OrbitalFnLike,
    network_options: networks.BaseNetworkOptions,
    sharded_key: chex.PRNGKey,
    uhf_scf: MoirePlaneWaveUHF,
    iterations: int = 1000,
    batch_size: int = 0,
    lr: float = 3.0e-4,
    scf_fraction: float = 1.0,
    mcmc_steps: int = 10,
    adapt_frequency: int = 25,
    logger: Optional[Callable[[int, float], None]] = None,
) -> Tuple[networks.ParamTree, jnp.ndarray]:
  """Pretrains FermiNet/Psiformer orbitals against 2D plane-wave UHF orbitals."""
  optimizer = optax.adam(float(lr))
  opt_state_pt = constants.pmap(optimizer.init)(params)

  step_fn = constants.pmap(
      make_moire_uhf_pretrain_step(
          batch_orbitals=batch_orbitals,
          batch_network=batch_network,
          optimizer_update=optimizer.update,
          uhf_scf=uhf_scf,
          batch_size=batch_size,
          full_det=bool(network_options.full_det),
          scf_fraction=float(scf_fraction),
          mcmc_steps=int(mcmc_steps),
          ndim=int(network_options.ndim),
          lattice=uhf_scf.sim_lattice_bohr,
      )
  )

  batch_spins = jnp.tile(spins[None], [positions.shape[1], 1])
  pmap_spins = kfac_jax.utils.replicate_all_local_devices(batch_spins)
  data = networks.FermiNetData(
      positions=positions, spins=pmap_spins, atoms=atoms, charges=charges
  )

  default_dtype = positions.dtype
  mcmc_width = kfac_jax.utils.replicate_all_local_devices(
      jnp.asarray(uhf_scf.recommended_mcmc_width_bohr, dtype=default_dtype)
  )
  adapt_freq = max(5, int(adapt_frequency))
  pmoves = np.zeros(adapt_freq, dtype=np.float64)

  for t in range(int(iterations)):
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    data, params, opt_state_pt, loss, pmove = step_fn(
        data, params, opt_state_pt, subkeys, mcmc_width
    )
    mcmc_width, pmoves = mcmc.update_mcmc_width(
        t, mcmc_width, adapt_freq, pmove, pmoves
    )
    logging.info(
        'UHF Pretrain iter %05d: loss=%g pmove=%.2f width=%.2f',
        t,
        float(loss[0]),
        float(pmove[0]),
        float(mcmc_width[0]),
    )
    if logger is not None:
      logger(t, float(loss[0]))

  return params, data.positions
