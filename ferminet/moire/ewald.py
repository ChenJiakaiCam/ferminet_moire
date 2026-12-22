"""2D-periodic Ewald summation for electron-hole bilayers and polarizable sheets.

Implements:
  - ``BilayerEwaldSum`` / ``make_bilayer_ewald_potential``: Parry's 2D-periodic
    Ewald summation for 3D Coulomb interactions on one or two planes with
    dielectric screening, supporting both legacy 2-block / multi-valley
    configurations and arbitrary per-block charges & sheet assignments
    (``block_charges``, ``block_layers``).
  - ``rytova_keldysh_potential_jax``: Pure-JAX isolated Rytova-Keldysh potential
    ``+(pi / (2 * kappa * r_0)) * [H_0(r / r_0) - Y_0(r / r_0)]`` in Hartree.
  - ``RytovaKeldyshEwaldSum`` / ``make_rytova_keldysh_ewald_potential`` /
    ``single_carrier_madelung_energy``: Exact 2D-periodic monolayer
    Rytova-Keldysh and two-sheet polarizable Ewald summation (plus isolated
    single-carrier periodic Madelung energy helper) using C^3-smooth
    Natoli-Ceperley optimal short/long-range breakup evaluated via pure-JAX
    Clenshaw Chebyshev polynomials.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

from ferminet.moire import geometry
import jax
import jax.numpy as jnp
import numpy as np
from scipy import special as scipy_special

# Reciprocal vectors whose coplanar Ewald weight falls below this threshold
# are dropped during setup.
_GWEIGHT_TOL = 1e-12


def _resolve_block_counts(nspins: Sequence[int]) -> Tuple[int, ...]:
  """Resolves carrier block counts, supporting 3-channel inputs cleanly."""
  counts = [geometry.validate_nonnegative_int(n, 'nspins entry') for n in nspins]
  if len(counts) == 3:
    return (counts[0], counts[1], counts[2])
  return geometry.carrier_block_counts(nspins)


def _validate_charge(value: object, name: str = 'block_charges entry') -> float:
  """Validates a finite non-zero real particle charge."""
  if isinstance(value, (bool, np.bool_)):
    raise ValueError(f'{name} must be a non-zero number, got {value!r}.')
  try:
    q = float(value)  # type: ignore[arg-type]
  except (TypeError, ValueError) as exc:
    raise ValueError(f'{name} must be a non-zero number, got {value!r}.') from exc
  if not np.isfinite(q) or q == 0.0:
    raise ValueError(f'{name} must be finite and non-zero, got {value!r}.')
  return q


def _validate_layer(value: object, name: str = 'block_layers entry') -> int:
  """Validates a sheet index in {0, 1}."""
  lyr = geometry.validate_nonnegative_int(value, name)
  if lyr not in (0, 1):
    raise ValueError(f'{name} must be 0 or 1, got {value!r}.')
  return lyr


def _resolve_block_charges_and_layers(
    block_counts: Tuple[int, ...],
    interlayer_distance: float,
    same_charge_valleys: bool,
    block_charges: Optional[Sequence[float]],
    block_layers: Optional[Sequence[int]],
) -> Tuple[Tuple[float, ...], Tuple[int, ...]]:
  """Resolves and validates per-block charges and sheet assignments."""
  n_blocks = len(block_counts)
  if block_charges is None:
    if same_charge_valleys:
      charges = (-1.0,) * n_blocks
    elif n_blocks == 2:
      charges = (-1.0, 1.0)
    else:
      raise ValueError(
          f'block_charges must be specified for {n_blocks} carrier blocks '
          'when same_charge_valleys=False.'
      )
  else:
    if len(block_charges) != n_blocks:
      raise ValueError(
          f'block_charges length ({len(block_charges)}) must match number of '
          f'carrier blocks ({n_blocks}).'
      )
    charges = tuple(_validate_charge(q) for q in block_charges)

  if same_charge_valleys:
    signs = {1 if q > 0.0 else -1 for q in charges}
    if len(signs) > 1:
      raise ValueError(
          'same_charge_valleys=True requires all block_charges to have the '
          f'same sign, got {charges}.'
      )

  if block_layers is None:
    if interlayer_distance == 0.0:
      layers = (0,) * n_blocks
    elif n_blocks == 2:
      layers = (0, 1)
    else:
      raise ValueError(
          f'block_layers must be specified for {n_blocks} carrier blocks '
          f'when interlayer_distance={interlayer_distance} > 0.'
      )
  else:
    if len(block_layers) != n_blocks:
      raise ValueError(
          f'block_layers length ({len(block_layers)}) must match number of '
          f'carrier blocks ({n_blocks}).'
      )
    layers = tuple(_validate_layer(l) for l in block_layers)

  return charges, layers


def _build_sheet_partition(
    block_counts: Tuple[int, ...],
    charges: Tuple[float, ...],
    layers: Tuple[int, ...],
    collapse_to_sheet0: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Builds static particle index and charge arrays for sheets 0 and 1."""
  idx0, q0 = [], []
  idx1, q1 = [], []
  offset = 0
  for cnt, q, lyr in zip(block_counts, charges, layers):
    eff_lyr = 0 if collapse_to_sheet0 else lyr
    for i in range(offset, offset + cnt):
      if eff_lyr == 0:
        idx0.append(i)
        q0.append(q)
      else:
        idx1.append(i)
        q1.append(q)
    offset += cnt
  return (
      np.asarray(idx0, dtype=np.int32),
      np.asarray(q0, dtype=np.float64),
      np.asarray(idx1, dtype=np.int32),
      np.asarray(q1, dtype=np.float64),
  )


def _halfspace_gpoint_indices_2d(ewald_gmax: int) -> np.ndarray:
  """Enumerates non-zero 2D integer indices covering half of reciprocal space.
  
  Gives the integer coefficients (half, other half by symmetry) of the reciprocal lattice vectors needed for k-space Ewald sum later.

  Returns all integer pairs ``(m_1, m_2)`` in ``[-ewald_gmax, ewald_gmax]^2``
  whose first non-zero entry is positive, avoiding double-counting of ``G`` and
  ``-G``.

  Args:
    ewald_gmax: Maximum integer index in each reciprocal lattice direction.

  Returns:
    NumPy integer array of shape ``(npoints, 2)``.
  """
  if ewald_gmax < 1:
    raise ValueError(f'ewald_gmax must be >= 1, got {ewald_gmax}.')
  full = np.arange(-ewald_gmax, ewald_gmax + 1, dtype=np.int32)
  positive = np.arange(1, ewald_gmax + 1, dtype=np.int32)
  zero = np.array([0], dtype=np.int32)

  # Block 0: m_1 > 0, m_2 in [-gmax, gmax]
  g0_1, g0_2 = np.meshgrid(positive, full, indexing='ij')
  block0 = np.stack([g0_1.ravel(), g0_2.ravel()], axis=-1)

  # Block 1: m_1 == 0, m_2 > 0
  g1_1, g1_2 = np.meshgrid(zero, positive, indexing='ij')
  block1 = np.stack([g1_1.ravel(), g1_2.ravel()], axis=-1)

  return np.concatenate([block0, block1], axis=0)



class BilayerEwaldSum:
  r"""2D-periodic Ewald summation for an electron-hole bilayer.

  Evaluates the 2D-periodic sums of the 3D Coulomb kernels screened by a
  constant relative dielectric permittivity ``epsilon_r``:

  .. math::
      v_{ee}(r) = v_{hh}(r) = \frac{1}{\epsilon_r r}, \qquad
      v_{eh}(r) = -\frac{1}{\epsilon_r \sqrt{r^2 + d^2}},

  where ``r`` is the in-plane distance and ``d >= 0`` is the fixed interlayer
  separation between the electron plane (``z_e = 0``) and the hole plane
  (``z_h = d``).

  Uses Parry's 2D Ewald summation formula so that the real-space,
  reciprocal-space (``G != 0``), self-interaction, and zero-wavevector
  (``G = 0``) contributions are mutually consistent and strictly independent of
  the Ewald splitting parameter ``alpha``.
  """
  
  def __init__(
      self,
      lattice: geometry.Array,
      nspins: Sequence[int],
      interlayer_distance: float = 0.0,
      dielectric_constant: float = 1.0,
      ewald_gmax: int = 100,
      nlatvec: int = 1,
      alpha: Optional[float] = None,
      include_capacitor: bool = True,
      allow_charged_capacitor: bool = False,
      same_charge_valleys: bool = False,
      block_charges: Optional[Sequence[float]] = None,
      block_layers: Optional[Sequence[int]] = None,
  ):
    """Initializes precomputed lattice and reciprocal-space Ewald tables.

    Args:
      lattice: Shape ``(2, 2)`` simulation supercell matrix (columns are direct
        lattice vectors).
      nspins: Sequence of particle counts per channel: ``(n_electrons, n_holes)``
        (2 channels), 3 spin-polarized blocks when ``block_charges`` or
        ``block_layers`` is provided, ``(n_e_up, n_e_down, n_h_up, n_h_down)``
        (4 channels / 2 carrier blocks), or an even-length ``>= 6`` multi-valley
        tuple.
      interlayer_distance: Out-of-plane distance ``d >= 0`` between sheet 0 and
        sheet 1 in Bohr.
      dielectric_constant: Relative dielectric constant ``epsilon_r > 0``.
      ewald_gmax: Reciprocal-space cutoff index in each direction.
      nlatvec: Real-space image shell cutoff around the minimum-image vector.
      alpha: Optional override for Ewald splitting parameter ``alpha``. Defaults
        to ``5.0 / h_min`` where ``h_min`` is the smallest perpendicular height
        of the simulation cell.
      include_capacitor: If True (default), include the physical ``G = 0``
        parallel-plate capacitor contribution for separated layers. If False,
        subtract this constant capacitor shift (per-layer neutralizing
        backgrounds).
      allow_charged_capacitor: If False (default), raises ``ValueError`` when
        the system is net-charged, ``interlayer_distance > 0``, and
        ``include_capacitor=True``.
      same_charge_valleys: If True, treats all carrier blocks as repulsive
        like-charge particles (required with ``interlayer_distance=0.0`` when
        ``nspins`` defines >2 blocks and neither ``block_charges`` nor
        ``block_layers`` is provided).
      block_charges: Optional sequence of non-zero per-block charges (length
        equal to the number of carrier blocks). When both ``block_charges`` and
        ``block_layers`` are ``None``, exact legacy bilayer behavior is
        preserved.
      block_layers: Optional sequence of per-block sheet indices in ``{0, 1}``
        (length equal to the number of carrier blocks).
    """
    if interlayer_distance < 0.0:
      raise ValueError(
          f'interlayer_distance must be >= 0, got {interlayer_distance}.'
      )
    if dielectric_constant <= 0.0:
      raise ValueError(
          f'dielectric_constant must be > 0, got {dielectric_constant}.'
      )
    if nlatvec < 0:
      raise ValueError(f'nlatvec must be >= 0, got {nlatvec}.')

    self.latvec_np = geometry.validate_lattice_2d(lattice)
    self.interlayer_distance = float(interlayer_distance)
    self.dielectric_constant = float(dielectric_constant)
    self.include_capacitor = bool(include_capacitor)
    self.allow_charged_capacitor = bool(allow_charged_capacitor)
    self.same_charge_valleys = bool(same_charge_valleys)

    self._use_block_mode = (
        block_charges is not None or block_layers is not None
    )
    if not self._use_block_mode:
      block_counts = geometry.carrier_block_counts(nspins)
      if len(block_counts) == 2:
        self.n_electrons, self.n_holes = block_counts
      else:
        if not bool(same_charge_valleys) or float(interlayer_distance) != 0.0:
          raise ValueError(
              f'BilayerEwaldSum with >2 carrier blocks (got {len(block_counts)} '
              f'blocks from nspins={nspins}) requires same_charge_valleys=True '
              f'and interlayer_distance=0.0, got '
              f'same_charge_valleys={bool(same_charge_valleys)}, '
              f'interlayer_distance={float(interlayer_distance)}.'
          )
        self.n_electrons = sum(block_counts)
        self.n_holes = 0
      self.n_particles = self.n_electrons + self.n_holes
      self.block_charges = None
      self.block_layers = None
      net_charge_imbalance = (
          (self.n_electrons + self.n_holes) != 0
          if self.same_charge_valleys
          else (self.n_electrons != self.n_holes)
      )
    else:
      block_counts = _resolve_block_counts(nspins)
      charges, layers = _resolve_block_charges_and_layers(
          block_counts=block_counts,
          interlayer_distance=self.interlayer_distance,
          same_charge_valleys=self.same_charge_valleys,
          block_charges=block_charges,
          block_layers=block_layers,
      )
      self.block_charges = charges
      self.block_layers = layers
      self.n_particles = sum(block_counts)
      self.n_electrons = sum(
          cnt for cnt, q in zip(block_counts, charges) if q < 0.0
      )
      self.n_holes = sum(
          cnt for cnt, q in zip(block_counts, charges) if q > 0.0
      )
      (
          self._sheet0_idx,
          sheet0_q_np,
          self._sheet1_idx,
          sheet1_q_np,
      ) = _build_sheet_partition(
          block_counts,
          charges,
          layers,
          collapse_to_sheet0=(self.interlayer_distance == 0.0),
      )
      self._sheet0_charges = jnp.asarray(sheet0_q_np)
      self._sheet1_charges = jnp.asarray(sheet1_q_np)
      total_charge = float(np.sum(sheet0_q_np) + np.sum(sheet1_q_np))
      net_charge_imbalance = not np.isclose(total_charge, 0.0, atol=1e-12)

    if (
        net_charge_imbalance
        and self.interlayer_distance > 0.0
        and self.include_capacitor
        and not self.allow_charged_capacitor
    ):
      raise ValueError(
          f'Charge-imbalanced bilayer (n_electrons={self.n_electrons}, '
          f'n_holes={self.n_holes}, same_charge_valleys='
          f'{self.same_charge_valleys}) with interlayer_distance='
          f'{self.interlayer_distance} > 0 has an ambiguous G=0 capacitor '
          'energy unless the neutralizing-background convention is specified. '
          'Set include_capacitor=False for per-layer neutralizing backgrounds, '
          'or set allow_charged_capacitor=True to explicitly evaluate the '
          'uncompensated interlayer G=0 term.'
      )
      
    self.area = float(abs(np.linalg.det(self.latvec_np)))
    self.dist_fn = geometry.make_minimum_image_distance_fn(self.latvec_np) # This is a function which returns tuple of the displacement vector and magnitude of pos_A and the nearest periodic image of pos_B 
    
    # Real-space lattice displacements L = n_1 a_1 + n_2 a_2. (images of the supercell, not the moire unit cell)
    grid = np.meshgrid(#Generates all combinations of values from the two input arrays. (grid[0][i,j], grid[1][i,j]) produces all pairings
        np.arange(-nlatvec, nlatvec + 1, dtype=np.int32),
        np.arange(-nlatvec, nlatvec + 1, dtype=np.int32),
        indexing='ij',
    ) # Contains two arrays, each being shaped (2*nlatvec+1)*(2*nlatvec+1)
    
    indices = np.stack([grid[0].ravel(), grid[1].ravel()], axis=-1) #Shape ((2*nlatvec+1)^2, 2) i.e. all supercell periodic image indices
    
    self.lattice_displacements = jnp.asarray( # displacements to the periodic images
        indices @ self.latvec_np.T
    )
    
    # From meshgrid the 0's of both grid[0] and grid[1] are in the center, so after np.stack it's at position (2*nlatvec+1)*nlatvec + nlatvec
    self.center_image_idx = 2 * nlatvec * (nlatvec + 1)
    
    
    # Here the alpha = 5.0/h_min is used in several recent QMCs 
    # like https://github.com/wagnergroup/pyqmc/blob/3c5f9178b30f7e8ae4ae89f4696b1aef2a733bd4/pyqmc/observables/ewald2d.py#L33
    # and also JaQMC/DeepSolid: https://jaqmc.readthedocs.io/latest/guide/estimators/ewald.html
    # Apparently Casino manual uses 2.4/sqrt(A), but should converge to the same values?
    
    inv_lat = np.linalg.inv(self.latvec_np)
    smallest_height = float(np.amin(1.0 / np.linalg.norm(inv_lat, axis=1)))
    self.alpha = float(5.0 / smallest_height if alpha is None else alpha)
    if self.alpha <= 0.0:
      raise ValueError(f'Ewald alpha must be > 0, got {self.alpha}.')
    
    # Here g's are reciprocal lattice vectors
    # The sum over the other halfspace is the same, so we just include them by doubling the w0 weights
    g_indices = _halfspace_gpoint_indices_2d(ewald_gmax) #Integer coefficients (half of them) of reciprocal lattice vectors needed later for k-space Ewald sum
    rec_rows = 2.0 * np.pi * inv_lat  # rows are b_1, b_2
    gpoints_np = g_indices @ rec_rows
    gnorm_np = np.linalg.norm(gpoints_np, axis=-1)
    
    # Calculating weight for k-space Ewald sum for each k
    # Later for each k it's sum of this weight times sum_j(exp(iGrj))
    w0_np = ( # Intralayer weight! 0 refers to interlayer separation
        2.0
        * np.pi
        * scipy_special.erfc(gnorm_np / (2.0 * self.alpha))
        / (self.area * gnorm_np)
    )
    keep = w0_np > _GWEIGHT_TOL
    gpoints_kept = gpoints_np[keep]
    gnorm_kept = gnorm_np[keep]
    w0_kept = w0_np[keep]
    
    self.gpoints = jnp.asarray(gpoints_kept)
    self.gweight_coplanar = jnp.asarray(w0_kept)
    
    # Interlayer reciprocal weight for half-space G-vectors:
    # Parry 2D Ewald summation formula (https://www.sciencedirect.com/science/article/pii/0039602875903623)
    # Also in Appendix of this paper: https://iopscience.iop.org/article/10.1088/0953-8984/16/6/017
    # W_d(G) = (pi / (A G)) * [exp(-G^2/(4 alpha^2) - alpha^2 d^2) *
    #          erfcx(G/(2 alpha) + alpha d) + exp(-G d) * erfc(G/(2 alpha) - alpha d)]
    d = self.interlayer_distance
    if d == 0.0:
      self.gweight_interlayer = self.gweight_coplanar
    else:
      u_plus = gnorm_kept / (2.0 * self.alpha) + self.alpha * d
      u_minus = gnorm_kept / (2.0 * self.alpha) - self.alpha * d
      term_plus = np.exp(
          -(gnorm_kept**2) / (4.0 * self.alpha**2) - (self.alpha * d) ** 2
      ) * scipy_special.erfcx(u_plus)
      term_minus = np.exp(-gnorm_kept * d) * scipy_special.erfc(u_minus)
      wd_kept = np.pi * (term_plus + term_minus) / (self.area * gnorm_kept)
      self.gweight_interlayer = jnp.asarray(wd_kept)
      
    # Self-interaction and G=0 constants.
    self.self_const_factor = -self.alpha / np.sqrt(np.pi) # The reciprocal Ewald sum includes each particle interacting with its own smooth Ewald charge distribution, which must be removed. lim(R->0)(erf(allpha R )/R) = 2*alpha/sqrt(pi). Then for the entire system it's (-alpha/sqrt(pi))*(N_e+N_h)/epsilon_r
    # G=0 has to be calculated separately with different formula from G!=0, so this is counterpart of self.gweight_coplanar 
    # Basically taking finite part of the gweight formula for G=0
    self.g0_coplanar_factor = -2.0 * np.sqrt(np.pi) / (self.area * self.alpha) 
    # Again taking finite part of G=0 interalyer weight formula
    if include_capacitor:
      self.g0_interlayer_factor = float(
          (2.0 * np.sqrt(np.pi) / self.area)
          * (
              np.exp(-((self.alpha * d) ** 2)) / self.alpha
              + np.sqrt(np.pi) * d * scipy_special.erf(self.alpha * d)
          )
      )
    else:
      # Difference is just the electrostatic energy of two uniformly charged sheets
      self.g0_interlayer_factor = float(
          (2.0 * np.sqrt(np.pi) / self.area)
          * (
              np.exp(-((self.alpha * d) ** 2)) / self.alpha
              - np.sqrt(np.pi) * d * scipy_special.erfc(self.alpha * d)
          )
      )
      
  def _coplanar_energy(self, coords: jnp.ndarray) -> jnp.ndarray:
    """
    Computes unscreened periodic energy for one coplanar species.
    U = U_real + U_k + U_self + U_G0
    
    coords is (N, 2) array of coordinates of particle in one layer
    
    """
    
    n_parts = coords.shape[0] # Number of particles in a layer
    if n_parts == 0:
      return jnp.asarray(0.0, dtype=coords.dtype)
    
    dtype = coords.dtype
    lat_disp = self.lattice_displacements.astype(dtype)
    gpoints = self.gpoints.astype(dtype)
    gweight = self.gweight_coplanar.astype(dtype)
    
    # Closest distance between a particle and a periodic image of another particle, shape (N, N, 2)
    displacements, _ = self.dist_fn(coords, coords) 
    # Displacement vectors from a particle to another particle's set of periodic images, starting from the shortest vector, shape (n_images, N, N, 2)
    rvec = displacements[None, ...] + lat_disp[:, None, None, :]
    # r = jnp.linalg.norm(rvec, axis=-1) # Shape (n_images, N, N, 2)
    r_sq = jnp.sum(rvec**2, axis=-1) # Shape (n_images, N, N, 2) #Avoided using lingalg.norm which evaluate sqrt(r^2) before mask, which can cause reverse AD NaNs
    
    n_imgs = lat_disp.shape[0]
    # Mask gives interactions between pairs of particles (including periodic images) to be included
    mask = jnp.ones((n_imgs, n_parts, n_parts), dtype=dtype)
    # Exclude interactions between a particle and itself. Other diagonals not set to 0 represents a particle's interactions with its own periodic images.
    mask = mask.at[self.center_image_idx].set(1.0 - jnp.eye(n_parts, dtype=dtype))

    # Same values as in r, but where r = 0 (mask = 0) we replace 0 with 1 (dummy) because later we need division by r. Doesn't matter because later multiplying by mask removes this entry. 
    # Also numerically cap the lowest distance between two particles, doens't matter because it's far below physical length scale. 
    # r_safe = jnp.where(mask < 0.5, 1.0, jnp.maximum(r, 1e-12))
    r_sq_safe = jnp.where(mask < 0.5, 1.0, jnp.maximum(r_sq, 1e-24))
    r_safe = jnp.sqrt(r_sq_safe)
    
    pot_term = jax.lax.erfc(self.alpha * r_safe) / r_safe
    v_real = 0.5 * jnp.sum(pot_term * mask)
    
    # V_recip = sum over half-space g points of w_0(G)*|S(G)|^2 where S(G) = sum_j (exp(iGr_j))
    phases = gpoints @ coords.T #phases[g,j] = G_g * r_j, shape (n_gvectors, n_parts)
    sf_real = jnp.sum(jnp.cos(phases), axis=-1)
    sf_imag = jnp.sum(jnp.sin(phases), axis=-1)
    v_recip = jnp.dot(gweight, sf_real**2 + sf_imag**2)
    
    v_self = jnp.asarray(self.self_const_factor, dtype=dtype) * n_parts
    v_g0 = 0.5 * jnp.asarray(self.g0_coplanar_factor, dtype=dtype) * (
        n_parts**2
    )
    
    return v_real + v_recip + v_self + v_g0
  
  def _interlayer_energy(
      self, pos_e: jnp.ndarray, pos_h: jnp.ndarray
  ) -> jnp.ndarray:
    """
    Computes unscreened periodic interaction energy between e and h layers.
    pos_e, pos_h are 2D coordinates of the electrons in one layer and holes in the other layer
    """
    
    n_e = pos_e.shape[0]
    n_h = pos_h.shape[0]
    if n_e == 0 or n_h == 0:
      return jnp.asarray(0.0, dtype=pos_e.dtype)
    
    dtype = pos_e.dtype
    lat_disp = self.lattice_displacements.astype(dtype)
    gpoints = self.gpoints.astype(dtype)
    gweight_d = self.gweight_interlayer.astype(dtype)
    d_sq = jnp.asarray(self.interlayer_distance**2, dtype=dtype)
    
    displacements, _ = self.dist_fn(pos_e, pos_h)  # Minimum-image distances, shape (n_e, n_h, 2)
    rvec = displacements[None, ...] + lat_disp[:, None, None, :]
    # r_3d = jnp.sqrt(jnp.sum(rvec**2, axis=-1) + d_sq) #jnp.sum is just summing delta_x^2 + delta_y^2
    # r_safe = jnp.maximum(r_3d, 1e-12)
    r_3d_sq = jnp.sum(rvec**2, axis=-1) + d_sq #jnp.sum is just summing delta_x^2 + delta_y^2
    r_safe = jnp.sqrt(jnp.maximum(r_3d_sq, 1e-24))
    v_real = -jnp.sum(jax.lax.erfc(self.alpha * r_safe) / r_safe)

    #U_recip = -2*Sum over half-space g points of (W_d(G)* Re[S_e(G)S_h(G)*])
    phases_e = gpoints @ pos_e.T
    phases_h = gpoints @ pos_h.T
    se_real = jnp.sum(jnp.cos(phases_e), axis=-1)
    se_imag = jnp.sum(jnp.sin(phases_e), axis=-1)
    sh_real = jnp.sum(jnp.cos(phases_h), axis=-1)
    sh_imag = jnp.sum(jnp.sin(phases_h), axis=-1)
    #Re((se_real + i*se_imag)*(sh_real - i*sh_imag)) = se_real sH_real + se_imag sh_imag 
    re_se_sh_conj = se_real * sh_real + se_imag * sh_imag
    v_recip = -2.0 * jnp.dot(gweight_d, re_se_sh_conj) #i.e. sum over G in half-space. Both vectors dotted are shape (n_gvectors, )
    
    v_g0 = jnp.asarray(self.g0_interlayer_factor, dtype=dtype) * (n_e * n_h) #same for every pair of particles
    return v_real + v_recip + v_g0

  def _coplanar_energy_charged(
      self, coords: jnp.ndarray, charges: jnp.ndarray
  ) -> jnp.ndarray:
    """Computes unscreened periodic coplanar energy for arbitrary particle charges."""
    n_parts = coords.shape[0]
    if n_parts == 0:
      return jnp.asarray(0.0, dtype=coords.dtype)

    dtype = coords.dtype
    q = charges.astype(dtype)
    lat_disp = self.lattice_displacements.astype(dtype)
    gpoints = self.gpoints.astype(dtype)
    gweight = self.gweight_coplanar.astype(dtype)

    displacements, _ = self.dist_fn(coords, coords)
    rvec = displacements[None, ...] + lat_disp[:, None, None, :]
    r_sq = jnp.sum(rvec**2, axis=-1)

    n_imgs = lat_disp.shape[0]
    mask = jnp.ones((n_imgs, n_parts, n_parts), dtype=dtype)
    mask = mask.at[self.center_image_idx].set(1.0 - jnp.eye(n_parts, dtype=dtype))

    r_sq_safe = jnp.where(mask < 0.5, 1.0, jnp.maximum(r_sq, 1e-24))
    r_safe = jnp.sqrt(r_sq_safe)

    qq = q[:, None] * q[None, :]
    pot_term = jax.lax.erfc(self.alpha * r_safe) / r_safe
    v_real = 0.5 * jnp.sum(pot_term * mask * qq[None, :, :])

    phases = gpoints @ coords.T
    sf_real = jnp.cos(phases) @ q
    sf_imag = jnp.sin(phases) @ q
    v_recip = jnp.dot(gweight, sf_real**2 + sf_imag**2)

    q_sum = jnp.sum(q)
    q_sq_sum = jnp.sum(q**2)
    v_self = jnp.asarray(self.self_const_factor, dtype=dtype) * q_sq_sum
    v_g0 = 0.5 * jnp.asarray(self.g0_coplanar_factor, dtype=dtype) * (q_sum**2)
    return v_real + v_recip + v_self + v_g0

  def _interlayer_energy_charged(
      self,
      pos_0: jnp.ndarray,
      q_0: jnp.ndarray,
      pos_1: jnp.ndarray,
      q_1: jnp.ndarray,
  ) -> jnp.ndarray:
    """Computes unscreened periodic inter-sheet energy for arbitrary charges."""
    n_0 = pos_0.shape[0]
    n_1 = pos_1.shape[0]
    if n_0 == 0 or n_1 == 0:
      return jnp.asarray(0.0, dtype=pos_0.dtype)

    dtype = pos_0.dtype
    qa = q_0.astype(dtype)
    qb = q_1.astype(dtype)
    lat_disp = self.lattice_displacements.astype(dtype)
    gpoints = self.gpoints.astype(dtype)
    gweight_d = self.gweight_interlayer.astype(dtype)
    d_sq = jnp.asarray(self.interlayer_distance**2, dtype=dtype)

    displacements, _ = self.dist_fn(pos_0, pos_1)
    rvec = displacements[None, ...] + lat_disp[:, None, None, :]
    r_3d_sq = jnp.sum(rvec**2, axis=-1) + d_sq
    r_safe = jnp.sqrt(jnp.maximum(r_3d_sq, 1e-24))

    qq = qa[:, None] * qb[None, :]
    v_real = jnp.sum((jax.lax.erfc(self.alpha * r_safe) / r_safe) * qq[None, :, :])

    phases_0 = gpoints @ pos_0.T
    phases_1 = gpoints @ pos_1.T
    s0_real = jnp.cos(phases_0) @ qa
    s0_imag = jnp.sin(phases_0) @ qa
    s1_real = jnp.cos(phases_1) @ qb
    s1_imag = jnp.sin(phases_1) @ qb
    re_s0_s1_conj = s0_real * s1_real + s0_imag * s1_imag
    v_recip = 2.0 * jnp.dot(gweight_d, re_s0_s1_conj)

    v_g0 = -jnp.asarray(self.g0_interlayer_factor, dtype=dtype) * (
        jnp.sum(qa) * jnp.sum(qb)
    )
    return v_real + v_recip + v_g0
    
  def components(
      self, pos_e: jnp.ndarray, pos_h: jnp.ndarray
  ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Returns screened Coulomb components ``(U_ee, U_hh, U_eh)`` in Hartree.

    Args:
      pos_e: Electron in-plane positions, shape ``(n_electrons, 2)``.
      pos_h: Hole in-plane positions, shape ``(n_holes, 2)``.

    Returns:
      Tuple ``(u_ee, u_hh, u_eh)`` of scalar JAX arrays.
    """
    inv_eps = 1.0 / self.dielectric_constant
    u_ee = inv_eps * self._coplanar_energy(pos_e)
    u_hh = inv_eps * self._coplanar_energy(pos_h)
    inter_sign = -1.0 if self.same_charge_valleys else 1.0
    u_eh = (inter_sign * inv_eps) * self._interlayer_energy(pos_e, pos_h)
    return u_ee, u_hh, u_eh
  
  
  def energy(self, positions: jnp.ndarray) -> jnp.ndarray:
    """Evaluates total screened Coulomb energy."""
    if not self._use_block_mode:
      coords = jnp.reshape(positions, (self.n_electrons + self.n_holes, 2))
      if self.same_charge_valleys and self.interlayer_distance == 0.0:
        return (1.0 / self.dielectric_constant) * self._coplanar_energy(coords)
      pos_e = coords[: self.n_electrons]
      pos_h = coords[self.n_electrons :]
      u_ee, u_hh, u_eh = self.components(pos_e, pos_h)
      return u_ee + u_hh + u_eh

    coords = jnp.reshape(positions, (self.n_particles, 2))
    dtype = coords.dtype
    inv_eps = jnp.asarray(1.0 / self.dielectric_constant, dtype=dtype)
    if self._sheet0_idx.size > 0:
      pos_0 = coords[self._sheet0_idx]
      u_00 = self._coplanar_energy_charged(pos_0, self._sheet0_charges)
    else:
      pos_0 = coords[:0]
      u_00 = jnp.asarray(0.0, dtype=dtype)
    if self._sheet1_idx.size > 0:
      pos_1 = coords[self._sheet1_idx]
      u_11 = self._coplanar_energy_charged(pos_1, self._sheet1_charges)
    else:
      pos_1 = coords[:0]
      u_11 = jnp.asarray(0.0, dtype=dtype)
    if self._sheet0_idx.size > 0 and self._sheet1_idx.size > 0:
      u_01 = self._interlayer_energy_charged(
          pos_0, self._sheet0_charges, pos_1, self._sheet1_charges
      )
    else:
      u_01 = jnp.asarray(0.0, dtype=dtype)
    return inv_eps * (u_00 + u_11 + u_01)
  
  
def make_bilayer_ewald_potential(
    lattice: geometry.Array,
    nspins: Sequence[int],
    interlayer_distance: float = 0.0,
    dielectric_constant: float = 1.0,
    ewald_gmax: int = 100,
    nlatvec: int = 1,
    alpha: Optional[float] = None,
    include_capacitor: bool = True,
    allow_charged_capacitor: bool = False,
    same_charge_valleys: bool = False,
    block_charges: Optional[Sequence[float]] = None,
    block_layers: Optional[Sequence[int]] = None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
  """Creates a callable evaluating the 2D-periodic bilayer Coulomb energy.

  Args:
    lattice: Shape ``(2, 2)`` simulation supercell matrix (columns are vectors).
    nspins: Sequence ``(n_electrons, n_holes)`` (2 channels), 3 spin-polarized
      blocks when ``block_charges`` or ``block_layers`` is provided, 4-channel
      spin/valley tuple (2 blocks), or even-length ``>= 6`` multi-valley tuple.
    interlayer_distance: Out-of-plane separation ``d >= 0`` in Bohr.
    dielectric_constant: Relative dielectric constant ``epsilon_r > 0``.
    ewald_gmax: Reciprocal-space integer cutoff per direction.
    nlatvec: Real-space image cutoff around the minimum-image displacement.
    alpha: Optional override for Ewald splitting parameter.
    include_capacitor: Whether to include the ``G = 0`` capacitor term.
    allow_charged_capacitor: Whether to permit ``include_capacitor=True`` when
      net-charged and ``interlayer_distance > 0``.
    same_charge_valleys: If True, treats all carrier blocks as repulsive
      like-charge particles.
    block_charges: Optional sequence of non-zero per-block charges.
    block_layers: Optional sequence of per-block sheet indices in ``{0, 1}``.

  Returns:
    Callable ``potential_fn(positions) -> scalar`` returning the total screened
    Coulomb energy in Hartree.
  """
  ewald = BilayerEwaldSum(
      lattice=lattice,
      nspins=nspins,
      interlayer_distance=interlayer_distance,
      dielectric_constant=dielectric_constant,
      ewald_gmax=ewald_gmax,
      nlatvec=nlatvec,
      alpha=alpha,
      include_capacitor=include_capacitor,
      allow_charged_capacitor=allow_charged_capacitor,
      same_charge_valleys=same_charge_valleys,
      block_charges=block_charges,
      block_layers=block_layers,
  )
  return ewald.energy


# ---------------------------------------------------------------------------
# Pure-JAX Chebyshev evaluation & isolated Rytova-Keldysh helper
# ---------------------------------------------------------------------------


def _cheb_fit_1d(
    func: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    deg: int,
) -> np.ndarray:
  """Fits a degree-``deg`` Chebyshev expansion on ``[a, b]`` via Gauss nodes."""
  k = np.arange(deg + 1, dtype=np.float64)
  t = np.cos(np.pi * (2.0 * k + 1.0) / (2.0 * (deg + 1)))
  x = 0.5 * (b - a) * t + 0.5 * (b + a)
  y = np.asarray(func(x), dtype=np.float64)
  theta = np.arccos(np.clip(t, -1.0, 1.0))
  mat = np.cos(np.outer(theta, np.arange(deg + 1, dtype=np.float64)))
  coeffs = (2.0 / (deg + 1)) * (mat.T @ y)
  coeffs[0] *= 0.5
  return coeffs


def _clenshaw_cheb_jax(u: jnp.ndarray, coeffs: np.ndarray) -> jnp.ndarray:
  """Evaluates ``sum_k coeffs[k] * T_k(u)`` via Clenshaw's algorithm in JAX."""
  dtype = u.dtype
  two_u = 2.0 * u
  b_k1 = jnp.zeros_like(u)
  b_k2 = jnp.zeros_like(u)
  for c in coeffs[:0:-1]:
    b_k = jnp.asarray(float(c), dtype=dtype) + two_u * b_k1 - b_k2
    b_k2 = b_k1
    b_k1 = b_k
  return jnp.asarray(float(coeffs[0]), dtype=dtype) + u * b_k1 - b_k2


def _rk_f_exact_np(x: np.ndarray) -> np.ndarray:
  """Evaluates ``(pi / 2) * [H_0(x) - Y_0(x)]`` accurately for all ``x > 0``."""
  x_arr = np.asarray(x, dtype=np.float64)
  out = np.empty_like(x_arr)
  large = x_arr > 80.0
  if np.any(~large):
    xs = x_arr[~large]
    out[~large] = 0.5 * np.pi * (
        scipy_special.struve(0, xs) - scipy_special.y0(xs)
    )
  if np.any(large):
    xl = x_arr[large]
    inv_x2 = 1.0 / (xl * xl)
    acc = np.ones_like(xl)
    term = np.ones_like(xl)
    for k in range(1, 18):
      term = term * (-(2 * k - 1) ** 2) * inv_x2
      acc = acc + term
    out[large] = acc / xl
  return out


def _build_isolated_rk_tables() -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
  """Precomputes piecewise Chebyshev-log tables for ``(pi/2)*[H0(x)-Y0(x)]``."""
  c_j0 = _cheb_fit_1d(lambda s: scipy_special.j0(np.sqrt(s)), 0.0, 16.0, 14)
  c_r1 = _cheb_fit_1d(
      lambda x: _rk_f_exact_np(x) + np.log(x) * scipy_special.j0(x),
      0.0,
      4.0,
      22,
  )
  c_f2 = _cheb_fit_1d(_rk_f_exact_np, 4.0, 12.0, 22)
  c_g3 = _cheb_fit_1d(
      lambda t: (12.0 / t) * _rk_f_exact_np(12.0 / t),
      0.0,
      1.0,
      26,
  )
  return c_j0, c_r1, c_f2, c_g3


_RK_C_J0, _RK_C_R1, _RK_C_F2, _RK_C_G3 = _build_isolated_rk_tables()


def rytova_keldysh_potential_jax(
    r: jnp.ndarray,
    dielectric_constant: float,
    screening_length: float,
) -> jnp.ndarray:
  r"""Evaluates the isolated repulsive Rytova-Keldysh potential in Hartree.

  Computes

  .. math::
      V_{\text{RK}}(r) = \frac{\pi}{2 \kappa r_0}
      \left[H_0(r / r_0) - Y_0(r / r_0)\right],

  where ``kappa = dielectric_constant`` and ``r_0 = screening_length`` (in
  Bohr), using piecewise Chebyshev-log / asymptotic-Chebyshev expansions
  accurate to ``< 1e-12`` relative error for all ``r > 0`` with NaN-safe
  reverse-mode differentiation.

  Args:
    r: In-plane separation(s) in Bohr (scalar or JAX array).
    dielectric_constant: Background relative dielectric constant ``kappa > 0``.
    screening_length: Effective 2D screening length ``r_0 >= 0`` in Bohr. If
      ``0.0``, reduces to screened Coulomb ``1 / (kappa * r)``.

  Returns:
    Repulsive potential ``V_RK(r) > 0`` in Hartree with the same shape as ``r``.
  """
  if dielectric_constant <= 0.0 or not np.isfinite(dielectric_constant):
    raise ValueError(
        f'dielectric_constant must be finite and > 0, got {dielectric_constant}.'
    )
  if screening_length < 0.0 or not np.isfinite(screening_length):
    raise ValueError(
        f'screening_length must be finite and >= 0, got {screening_length}.'
    )
  r_arr = jnp.asarray(r)
  dtype = r_arr.dtype
  r_safe = jnp.maximum(r_arr, jnp.asarray(1e-12, dtype=dtype))
  kappa = jnp.asarray(float(dielectric_constant), dtype=dtype)
  if screening_length == 0.0:
    return 1.0 / (kappa * r_safe)

  r0 = jnp.asarray(float(screening_length), dtype=dtype)
  x = r_safe / r0

  x1 = jnp.minimum(x, jnp.asarray(4.0, dtype=dtype))
  val1 = -jnp.log(x1) * _clenshaw_cheb_jax(
      (x1 * x1) * jnp.asarray(0.125, dtype=dtype) - 1.0, _RK_C_J0
  ) + _clenshaw_cheb_jax(
      x1 * jnp.asarray(0.5, dtype=dtype) - 1.0, _RK_C_R1
  )

  x2 = jnp.clip(
      x, jnp.asarray(4.0, dtype=dtype), jnp.asarray(12.0, dtype=dtype)
  )
  val2 = _clenshaw_cheb_jax(
      (x2 - jnp.asarray(4.0, dtype=dtype)) * jnp.asarray(0.25, dtype=dtype)
      - 1.0,
      _RK_C_F2,
  )

  x3 = jnp.maximum(x, jnp.asarray(12.0, dtype=dtype))
  t3 = jnp.asarray(12.0, dtype=dtype) / x3
  val3 = _clenshaw_cheb_jax(2.0 * t3 - 1.0, _RK_C_G3) / x3

  f_x = jnp.where(x <= 4.0, val1, jnp.where(x <= 12.0, val2, val3))
  return f_x / (kappa * r0)


# ---------------------------------------------------------------------------
# Exact 2D-periodic Rytova-Keldysh & Two-Sheet Polarizable Ewald summation
# ---------------------------------------------------------------------------

_GL48_X, _GL48_W = np.polynomial.legendre.leggauss(48)
_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)


def _rk_exact_val_np(r: np.ndarray, kappa: float, r0: float) -> np.ndarray:
  """Repulsive monolayer RK kernel ``(pi/(2*kappa*r0))[H0(r/r0)-Y0(r/r0)]``."""
  return _rk_f_exact_np(r / r0) / (kappa * r0)


def _rk_s_derivs_at_rc(rc: float, kappa: float, r0: float) -> np.ndarray:
  """Exact derivatives ``d^m/ds^m V_RK(rc * sqrt(s))`` at ``s = 1``, m=0..3."""
  x = rc / r0
  pref = 1.0 / (kappa * r0)
  f0 = float(_rk_f_exact_np(np.array([x]))[0])
  if x <= 80.0:
    f1 = 1.0 - 0.5 * np.pi * float(
        scipy_special.struve(1, x) - scipy_special.y1(x)
    )
  else:
    inv_x2 = 1.0 / (x * x)
    acc = -1.0
    term = 1.0
    for k in range(1, 18):
      term *= -((2 * k - 1) ** 2) * inv_x2
      acc += -(2 * k + 1) * term
    f1 = acc * inv_x2
  # Exact ODE for f(x) = (pi/2)*(H0 - Y0): f'' + (1/x)*f' + f = 1/x
  f2 = 1.0 / x - f1 / x - f0
  f3 = -1.0 / (x * x) - f2 / x + f1 / (x * x) - f1
  dx1 = 0.5 * x
  dx2 = -0.25 * x
  dx3 = 0.375 * x
  return pref * np.array(
      [
          f0,
          f1 * dx1,
          f2 * dx1 * dx1 + f1 * dx2,
          f3 * (dx1**3) + 3.0 * f2 * dx1 * dx2 + f1 * dx3,
      ],
      dtype=np.float64,
  )


def _coulomb_s_derivs_at_rc(rc: float, kappa: float) -> np.ndarray:
  """Exact derivatives ``d^m/ds^m [1 / (kappa * rc * sqrt(s))]`` at ``s = 1``."""
  pref = 1.0 / (kappa * rc)
  return pref * np.array([1.0, -0.5, 0.75, -1.875], dtype=np.float64)


def _eval_t3_s(s: np.ndarray, derivs: np.ndarray) -> np.ndarray:
  """Evaluates cubic Taylor polynomial in ``s`` matching ``derivs`` at ``s=1``."""
  sm1 = s - 1.0
  return derivs[0] + sm1 * (
      derivs[1] + sm1 * (0.5 * derivs[2] + (sm1 / 6.0) * derivs[3])
  )


def _two_sheet_smooth_hankel_np(
    r_arr: np.ndarray,
    rc: float,
    kappa: float,
    r0_0: float,
    r0_1: float,
    d: float,
    kind: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
  """Evaluates smooth two-sheet Hankel integral, s-derivs at rc, and r=0 value.

  For ``kind == 'inter'``, computes ``V_{01}(r)``.
  For ``kind == 'intra'``, computes the positive screening subtraction
  ``Delta V_{00}(r) = V_RK(r; r0_0) - V_{00}(r)``.
  """
  decay = d if kind == 'inter' else 2.0 * d
  q_max = 42.0 / decay
  r_max = max(float(np.max(r_arr)) if r_arr.size else 0.0, rc)
  n_panels = max(2, int(np.ceil(q_max * max(r_max, decay) / (16.0 * np.pi))) + 1)
  q_edges = np.linspace(0.0, q_max, n_panels + 1)
  qs = np.concatenate([
      0.5 * (qb - qa) * _GL64_X + 0.5 * (qb + qa)
      for qa, qb in zip(q_edges[:-1], q_edges[1:])
  ])
  ws = np.concatenate([
      0.5 * (qb - qa) * _GL64_W
      for qa, qb in zip(q_edges[:-1], q_edges[1:])
  ])
  b0 = r0_0 * qs
  b1 = r0_1 * qs
  u_exp = np.exp(-qs * d)
  denom = (1.0 + b0) * (1.0 + b1) - b0 * b1 * (u_exp * u_exp)
  if kind == 'inter':
    fq = u_exp / denom
  elif kind == 'intra':
    fq = (b1 * u_exp * u_exp) / ((1.0 + b0) * denom)
  else:
    raise ValueError(f'Unknown two-sheet Hankel kind {kind!r}.')

  wfq = (1.0 / kappa) * ws * fq
  vals = (
      scipy_special.j0(np.outer(r_arr, qs)) @ wfq
      if r_arr.size
      else np.empty_like(r_arr)
  )
  # Exact identity: d^m/ds^m J_0(q * rc * sqrt(s))|_{s=1} = (-q*rc/2)^m J_m(q*rc)
  z = qs * rc
  derivs_s = np.array(
      [
          float(np.dot(scipy_special.j0(z), wfq)),
          float(np.dot((-0.5 * z) * scipy_special.j1(z), wfq)),
          float(np.dot(((0.5 * z) ** 2) * scipy_special.jv(2, z), wfq)),
          float(np.dot(((-0.5 * z) ** 3) * scipy_special.jv(3, z), wfq)),
      ],
      dtype=np.float64,
  )
  val_at_0 = float(np.sum(wfq))
  return vals, derivs_s, val_at_0


def _solve_natoli_ceperley_breakup(
    rc: float,
    g_cut: float,
    gnorms_kept: np.ndarray,
    v_target_fn: Callable[[np.ndarray], np.ndarray],
    v_base_u_fn: Callable[[np.ndarray], np.ndarray],
    n_basis: int = 12,
) -> Tuple[np.ndarray, np.ndarray, float]:
  r"""Solves C^3-smooth even-in-r^2 Natoli-Ceperley optimal breakup.

  Finds coefficients ``c_k`` minimizing the 2D Parseval tail residual of
  ``V^L(q) = V_target(q) - V^S(q)`` for ``q >= g_cut``, where

  .. math::
      V^S(r) = V_{\text{base}}(r / r_c)
             + (1 - s)^4 \sum_{k=0}^{K-1} c_k T_k(2 s - 1),
      \qquad s = (r / r_c)^2.

  Returns:
    Tuple ``(coeffs, vs_tilde_at_gnorms, vs_tilde_at_0)``.
  """
  q_max = max(4.0 * g_cut, g_cut + 60.0 / rc)
  q_edges = np.linspace(g_cut, q_max, 9)
  q_nodes = np.concatenate([
      0.5 * (b - a) * _GL48_X + 0.5 * (b + a)
      for a, b in zip(q_edges[:-1], q_edges[1:])
  ])
  wq_nodes = np.concatenate([
      0.5 * (b - a) * _GL48_W for a, b in zip(q_edges[:-1], q_edges[1:])
  ])

  # u = t^3 substitution eliminates the u * ln(u) endpoint singularity cleanly.
  n_osc = int(np.ceil(q_max * rc / (2.0 * np.pi)))
  n_panels_u = max(4, n_osc // 4 + 2)
  t_edges = np.linspace(0.0, 1.0, n_panels_u + 1)
  u_list, wu_list = [], []
  for a, b in zip(t_edges[:-1], t_edges[1:]):
    t = 0.5 * (b - a) * _GL48_X + 0.5 * (b + a)
    wt = 0.5 * (b - a) * _GL48_W
    u = t**3
    du = 3.0 * (t * t) * wt
    u_list.append(u)
    wu_list.append(u * du)
  u_nodes = np.concatenate(u_list)
  wu_nodes = np.concatenate(wu_list)
  s_nodes = u_nodes * u_nodes

  vs_base_u = np.asarray(v_base_u_fn(u_nodes), dtype=np.float64)
  theta = np.arccos(np.clip(2.0 * s_nodes - 1.0, -1.0, 1.0))
  psi = ((1.0 - s_nodes) ** 4)[:, None] * np.cos(
      np.outer(theta, np.arange(n_basis, dtype=np.float64))
  )

  pref = 2.0 * np.pi * rc * rc
  h_mat = pref * (
      scipy_special.j0(np.outer(q_nodes, rc * u_nodes)) * wu_nodes[None, :]
  )
  vs_base_q = h_mat @ vs_base_u
  psi_q = h_mat @ psi
  vt_q = np.asarray(v_target_fn(q_nodes), dtype=np.float64)
  rhs_q = vt_q - vs_base_q

  w_ls = np.sqrt(q_nodes * wq_nodes)
  coeffs, _, _, _ = np.linalg.lstsq(
      psi_q * w_ls[:, None], rhs_q * w_ls, rcond=1e-13
  )

  vs_u = vs_base_u + psi @ coeffs
  vs_tilde_0 = float(pref * np.dot(wu_nodes, vs_u))
  if gnorms_kept.size > 0:
    vs_tilde_g = pref * (
        scipy_special.j0(np.outer(gnorms_kept, rc * u_nodes))
        @ (wu_nodes * vs_u)
    )
  else:
    vs_tilde_g = np.zeros(0, dtype=np.float64)
  return coeffs, vs_tilde_g, vs_tilde_0


def _eval_nc_poly_s(s: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
  """Evaluates ``(1 - s)^4 * sum_k coeffs[k] * T_k(2s - 1)`` in NumPy."""
  return ((1.0 - s) ** 4) * np.polynomial.chebyshev.chebval(
      2.0 * s - 1.0, coeffs
  )


@dataclass(frozen=True)
class _ShortRangeKernel:
  """Pure-JAX piecewise Chebyshev representation of a C^3 short-range kernel."""

  kind: str  # 'none' | 'rk' | 'coulomb' | 'smooth_s'
  rc: float
  u_split: float = 1.0
  log_pref: float = 0.0
  cheb_j0: Optional[np.ndarray] = None
  cheb_tot: Optional[np.ndarray] = None
  panels: Tuple[Tuple[float, float, np.ndarray], ...] = ()
  inv_kappa: float = 0.0

  def eval_jax(
      self, r_sq: jnp.ndarray, active_mask: jnp.ndarray
  ) -> jnp.ndarray:
    """Evaluates ``V^S(r)`` on active pairs with ``r < rc`` (0 elsewhere)."""
    dtype = r_sq.dtype
    if self.kind == 'none':
      return jnp.zeros_like(r_sq)

    rc = jnp.asarray(self.rc, dtype=dtype)
    rc_sq = rc * rc
    active = active_mask & (r_sq < rc_sq)

    if self.kind == 'smooth_s':
      s = jnp.where(
          active,
          jnp.minimum(r_sq / rc_sq, jnp.asarray(1.0, dtype=dtype)),
          jnp.asarray(1.0, dtype=dtype),
      )
      a0, b0, c0 = self.panels[0]
      s0 = jnp.clip(s, jnp.asarray(a0, dtype=dtype), jnp.asarray(b0, dtype=dtype))
      t0 = (2.0 * s0 - jnp.asarray(a0 + b0, dtype=dtype)) / jnp.asarray(
          b0 - a0, dtype=dtype
      )
      val = _clenshaw_cheb_jax(t0, c0)
      for a, b, c in self.panels[1:]:
        sp = jnp.clip(
            s, jnp.asarray(a, dtype=dtype), jnp.asarray(b, dtype=dtype)
        )
        tp = (2.0 * sp - jnp.asarray(a + b, dtype=dtype)) / jnp.asarray(
            b - a, dtype=dtype
        )
        val = jnp.where(s > a, _clenshaw_cheb_jax(tp, c), val)
      return jnp.where(active, val, jnp.asarray(0.0, dtype=dtype))

    r_sq_safe = jnp.where(
        active,
        jnp.maximum(r_sq, jnp.asarray(1e-24, dtype=dtype)),
        rc_sq,
    )
    r_safe = jnp.sqrt(r_sq_safe)

    if self.kind == 'coulomb':
      s = jnp.minimum(r_sq_safe / rc_sq, jnp.asarray(1.0, dtype=dtype))
      a0, b0, c0 = self.panels[0]
      s0 = jnp.clip(s, jnp.asarray(a0, dtype=dtype), jnp.asarray(b0, dtype=dtype))
      t0 = (2.0 * s0 - jnp.asarray(a0 + b0, dtype=dtype)) / jnp.asarray(
          b0 - a0, dtype=dtype
      )
      reg = _clenshaw_cheb_jax(t0, c0)
      for a, b, c in self.panels[1:]:
        sp = jnp.clip(
            s, jnp.asarray(a, dtype=dtype), jnp.asarray(b, dtype=dtype)
        )
        tp = (2.0 * sp - jnp.asarray(a + b, dtype=dtype)) / jnp.asarray(
            b - a, dtype=dtype
        )
        reg = jnp.where(s > a, _clenshaw_cheb_jax(tp, c), reg)
      val = jnp.asarray(self.inv_kappa, dtype=dtype) / r_safe + reg
      return jnp.where(active, val, jnp.asarray(0.0, dtype=dtype))

    if self.kind == 'rk':
      assert self.cheb_j0 is not None and self.cheb_tot is not None
      u = r_safe / rc
      u_split = jnp.asarray(self.u_split, dtype=dtype)
      u0 = jnp.minimum(u, u_split)
      u0_safe = jnp.maximum(u0, jnp.asarray(1e-15, dtype=dtype))
      u_norm = u0 / u_split
      val = (
          jnp.asarray(self.log_pref, dtype=dtype)
          * jnp.log(u0_safe)
          * _clenshaw_cheb_jax(2.0 * (u_norm * u_norm) - 1.0, self.cheb_j0)
          + _clenshaw_cheb_jax(2.0 * u_norm - 1.0, self.cheb_tot)
      )
      for a, b, c in self.panels:
        up = jnp.clip(
            u, jnp.asarray(a, dtype=dtype), jnp.asarray(b, dtype=dtype)
        )
        tp = (2.0 * up - jnp.asarray(a + b, dtype=dtype)) / jnp.asarray(
            b - a, dtype=dtype
        )
        val = jnp.where(u > a, _clenshaw_cheb_jax(tp, c), val)
      return jnp.where(active, val, jnp.asarray(0.0, dtype=dtype))

    raise ValueError(f'Unknown short-range kernel kind {self.kind!r}.')


def _build_geometric_panels_s(
    s_first: float,
    func_s: Callable[[np.ndarray], np.ndarray],
    deg: int = 24,
) -> Tuple[Tuple[float, float, np.ndarray], ...]:
  """Builds piecewise Chebyshev panels covering ``s in [0, 1]``."""
  if s_first >= 0.5:
    return ((0.0, 1.0, _cheb_fit_1d(func_s, 0.0, 1.0, deg)),)
  edges = [0.0]
  e = max(s_first, 1e-8)
  while e < 0.75:
    edges.append(e)
    e *= 4.0
  edges.append(1.0)
  return tuple(
      (a, b, _cheb_fit_1d(func_s, a, b, deg))
      for a, b in zip(edges[:-1], edges[1:])
  )


def _build_intra_sheet_breakup(
    rc: float,
    g_cut: float,
    gnorms_kept: np.ndarray,
    kappa: float,
    r0_self: float,
    r0_other: float,
    d: float,
) -> Tuple[_ShortRangeKernel, np.ndarray, float, float]:
  """Builds Natoli-Ceperley breakup for an intra-sheet kernel ``V_{ll}``."""
  is_two_sheet = d > 0.0 and r0_other > 0.0
  include_dv_in_base = is_two_sheet and (2.0 * g_cut * d < 25.0)

  def v_target_q(q: np.ndarray) -> np.ndarray:
    if d == 0.0 or r0_other == 0.0:
      if r0_self == 0.0:
        return 2.0 * np.pi / (kappa * q)
      return 2.0 * np.pi / (kappa * q * (1.0 + r0_self * q))
    b0 = r0_self * q
    b1 = r0_other * q
    u_exp = np.exp(-q * d)
    denom = (1.0 + b0) * (1.0 + b1) - b0 * b1 * (u_exp * u_exp)
    return (2.0 * np.pi / (kappa * q)) * (1.0 + b1 * (1.0 - u_exp * u_exp)) / denom

  if is_two_sheet:
    _, ds_dv, dv_at_0 = _two_sheet_smooth_hankel_np(
        np.zeros(0, dtype=np.float64), rc, kappa, r0_self, r0_other, d, 'intra'
    )
  else:
    ds_dv = np.zeros(4, dtype=np.float64)
    dv_at_0 = 0.0

  if r0_self > 0.0:
    ds_sing = _rk_s_derivs_at_rc(rc, kappa, r0_self)
  else:
    ds_sing = _coulomb_s_derivs_at_rc(rc, kappa)

  ds_total = (ds_sing - ds_dv) if include_dv_in_base else ds_sing

  def eval_dv_u(u: np.ndarray) -> np.ndarray:
    if not include_dv_in_base:
      return np.zeros_like(u)
    vals, _, _ = _two_sheet_smooth_hankel_np(
        rc * u, rc, kappa, r0_self, r0_other, d, 'intra'
    )
    return vals

  def v_base_u(u: np.ndarray) -> np.ndarray:
    s = u * u
    t3 = _eval_t3_s(s, ds_total)
    if r0_self > 0.0:
      sing = _rk_exact_val_np(rc * u, kappa, r0_self)
    else:
      sing = 1.0 / (kappa * rc * u)
    return sing - eval_dv_u(u) - t3

  coeffs, vs_tilde_g, vs_tilde_0 = _solve_natoli_ceperley_breakup(
      rc=rc,
      g_cut=g_cut,
      gnorms_kept=gnorms_kept,
      v_target_fn=v_target_q,
      v_base_u_fn=v_base_u,
      n_basis=12,
  )

  # Exact self-energy limit: lim_{r -> 0} [V^S_{ll}(r) - V_{ll}(r)]
  nc_at_0 = float(np.dot(coeffs, (-1.0) ** np.arange(coeffs.size)))
  t3_at_0 = float(_eval_t3_s(np.array([0.0]), ds_total)[0])
  if include_dv_in_base:
    self_factor = -t3_at_0 + nc_at_0
  else:
    self_factor = -t3_at_0 + nc_at_0 + dv_at_0

  vl_tilde_g = (
      v_target_q(gnorms_kept) - vs_tilde_g
      if gnorms_kept.size > 0
      else np.zeros(0, dtype=np.float64)
  )

  if r0_self > 0.0:
    lam = rc / r0_self
    log_pref = -1.0 / (kappa * r0_self)
    r_scale = min(r0_self, 2.0 * d) if include_dv_in_base else r0_self
    if rc <= 6.0 * r_scale:
      u_split = 1.0
      outer_edges: Tuple[float, ...] = ()
    else:
      u_split = min(0.5, 4.0 * r_scale / rc)
      edges_list = [u_split]
      e = u_split * 3.0
      while e < 0.85:
        edges_list.append(e)
        e *= 3.0
      edges_list.append(1.0)
      outer_edges = tuple(edges_list)

    cheb_j0 = _cheb_fit_1d(
        lambda s0: scipy_special.j0((lam * u_split) * np.sqrt(s0)),
        0.0,
        1.0,
        16,
    )

    def r_tot_u0(u: np.ndarray) -> np.ndarray:
      s = u * u
      vs_val = (
          _rk_exact_val_np(rc * u, kappa, r0_self)
          - eval_dv_u(u)
          - _eval_t3_s(s, ds_total)
          + _eval_nc_poly_s(s, coeffs)
      )
      return vs_val - log_pref * np.log(u) * scipy_special.j0(lam * u)

    cheb_tot = _cheb_fit_1d(r_tot_u0, 0.0, u_split, 24)

    outer_panels = []
    if outer_edges:
      def vs_direct_u(u: np.ndarray) -> np.ndarray:
        s = u * u
        return (
            _rk_exact_val_np(rc * u, kappa, r0_self)
            - eval_dv_u(u)
            - _eval_t3_s(s, ds_total)
            + _eval_nc_poly_s(s, coeffs)
        )

      for a, b in zip(outer_edges[:-1], outer_edges[1:]):
        outer_panels.append((a, b, _cheb_fit_1d(vs_direct_u, a, b, 24)))

    sr_kernel = _ShortRangeKernel(
        kind='rk',
        rc=rc,
        u_split=u_split,
        log_pref=log_pref,
        cheb_j0=cheb_j0,
        cheb_tot=cheb_tot,
        panels=tuple(outer_panels),
    )
  else:
    def reg_s(s: np.ndarray) -> np.ndarray:
      u = np.sqrt(np.maximum(s, 0.0))
      return -eval_dv_u(u) - _eval_t3_s(s, ds_total) + _eval_nc_poly_s(s, coeffs)

    s_first = (
        min(1.0, (2.5 * 2.0 * d / rc) ** 2) if include_dv_in_base else 1.0
    )
    panels = _build_geometric_panels_s(
        s_first, reg_s, deg=(24 if include_dv_in_base else 20)
    )
    sr_kernel = _ShortRangeKernel(
        kind='coulomb',
        rc=rc,
        panels=panels,
        inv_kappa=1.0 / kappa,
    )

  return sr_kernel, vl_tilde_g, vs_tilde_0, self_factor


def _build_inter_sheet_breakup(
    rc: float,
    g_cut: float,
    gnorms_kept: np.ndarray,
    kappa: float,
    r0_0: float,
    r0_1: float,
    d: float,
) -> Tuple[_ShortRangeKernel, np.ndarray, float]:
  """Builds Natoli-Ceperley breakup for inter-sheet kernel ``V_{01}`` (``d>0``)."""

  def v01_q(q: np.ndarray) -> np.ndarray:
    b0 = r0_0 * q
    b1 = r0_1 * q
    u_exp = np.exp(-q * d)
    denom = (1.0 + b0) * (1.0 + b1) - b0 * b1 * (u_exp * u_exp)
    return (2.0 * np.pi / (kappa * q)) * u_exp / denom

  if g_cut * d >= 25.0:
    vl_tilde_g = (
        v01_q(gnorms_kept)
        if gnorms_kept.size > 0
        else np.zeros(0, dtype=np.float64)
    )
    return _ShortRangeKernel(kind='none', rc=rc), vl_tilde_g, 0.0

  use_exact_base = (g_cut * d) < 12.0
  if not use_exact_base:
    coeffs, vs_tilde_g, vs_tilde_0 = _solve_natoli_ceperley_breakup(
        rc=rc,
        g_cut=g_cut,
        gnorms_kept=gnorms_kept,
        v_target_fn=v01_q,
        v_base_u_fn=lambda u: np.zeros_like(u),
        n_basis=14,
    )
    panels = (
        (
            0.0,
            1.0,
            _cheb_fit_1d(lambda s: _eval_nc_poly_s(s, coeffs), 0.0, 1.0, 20),
        ),
    )
  else:
    _, ds_01, _ = _two_sheet_smooth_hankel_np(
        np.zeros(0, dtype=np.float64), rc, kappa, r0_0, r0_1, d, 'inter'
    )

    def v_base_u(u: np.ndarray) -> np.ndarray:
      vals, _, _ = _two_sheet_smooth_hankel_np(
          rc * u, rc, kappa, r0_0, r0_1, d, 'inter'
      )
      return vals - _eval_t3_s(u * u, ds_01)

    coeffs, vs_tilde_g, vs_tilde_0 = _solve_natoli_ceperley_breakup(
        rc=rc,
        g_cut=g_cut,
        gnorms_kept=gnorms_kept,
        v_target_fn=v01_q,
        v_base_u_fn=v_base_u,
        n_basis=14,
    )

    def vs_01_s(s: np.ndarray) -> np.ndarray:
      u = np.sqrt(np.maximum(s, 0.0))
      vals, _, _ = _two_sheet_smooth_hankel_np(
          rc * u, rc, kappa, r0_0, r0_1, d, 'inter'
      )
      return vals - _eval_t3_s(s, ds_01) + _eval_nc_poly_s(s, coeffs)

    s_first = min(1.0, (2.5 * d / rc) ** 2)
    panels = _build_geometric_panels_s(s_first, vs_01_s, deg=24)

  vl_tilde_g = (
      v01_q(gnorms_kept) - vs_tilde_g
      if gnorms_kept.size > 0
      else np.zeros(0, dtype=np.float64)
  )
  return (
      _ShortRangeKernel(kind='smooth_s', rc=rc, panels=panels),
      vl_tilde_g,
      vs_tilde_0,
  )


def _halfspace_gvectors_within_radius(
    reduced_lattice: np.ndarray, g_cut: float
) -> Tuple[np.ndarray, np.ndarray]:
  """Enumerates all half-space reciprocal vectors with ``0 < |G| <= g_cut``."""
  inv_red = np.linalg.inv(reduced_lattice)
  rec_rows = 2.0 * np.pi * inv_red
  a_norms = np.linalg.norm(reduced_lattice, axis=0)
  m1_max = max(1, int(np.ceil(g_cut * a_norms[0] / (2.0 * np.pi))) + 1)
  m2_max = max(1, int(np.ceil(g_cut * a_norms[1] / (2.0 * np.pi))) + 1)

  m1_pos = np.arange(1, m1_max + 1, dtype=np.int32)
  m2_full = np.arange(-m2_max, m2_max + 1, dtype=np.int32)
  m2_pos = np.arange(1, m2_max + 1, dtype=np.int32)

  g0_1, g0_2 = np.meshgrid(m1_pos, m2_full, indexing='ij')
  block0 = np.stack([g0_1.ravel(), g0_2.ravel()], axis=-1)
  block1 = np.stack([np.zeros_like(m2_pos), m2_pos], axis=-1)
  indices = np.concatenate([block0, block1], axis=0)

  gpoints = indices @ rec_rows
  gnorm = np.linalg.norm(gpoints, axis=-1)
  keep = (gnorm > 0.0) & (gnorm <= g_cut * (1.0 + 1e-12))
  return gpoints[keep], gnorm[keep]


class RytovaKeldyshEwaldSum:
  r"""Exact 2D-periodic monolayer Rytova-Keldysh & two-sheet polarizable Ewald.

  Supports:
    - **Monolayer Rytova-Keldysh** (``interlayer_distance == 0.0``):
      ``V(q) = 2 * pi / (kappa * q * (1 + r_{0,eff} * q))`` with
      ``Delta V(0) = -2 * pi * r_{0,eff} / kappa``. When scalar
      ``screening_length`` (or a 1-element ``screening_lengths=(r_0,)``) is
      provided, ``r_{0,eff} = r_0``. When an explicit two-sheet pair
      ``screening_lengths=(r_{0,0}, r_{0,1})`` is provided at
      ``interlayer_distance == 0.0``, both sheets coincide at ``z = 0`` with
      parallel polarizabilities, yielding the exact ``d -> 0+`` limit
      ``r_{0,eff} = r_{0,0} + r_{0,1}`` for all carrier pairs.
    - **Two-sheet polarizable bilayer** (``interlayer_distance > 0.0``) with
      per-sheet effective screening lengths ``(r_{0,0}, r_{0,1})``:

      .. math::
          D(q) = (1 + b_0)(1 + b_1) - b_0 b_1 e^{-2 q d},
          \quad b_\ell = r_{0,\ell} q, \\
          V_{00}(q) = \frac{2\pi}{\kappa q}\frac{1 + b_1(1 - e^{-2 q d})}{D(q)},
          \quad
          V_{01}(q) = \frac{2\pi}{\kappa q}\frac{e^{-q d}}{D(q)},

      with exact ``G = 0`` finite regular limits
      ``Delta V_{00}(0) = Delta V_{11}(0) = -2 * pi * (r_{0,0} + r_{0,1}) / kappa``
      and
      ``Delta V_{01}(0) = -2 * pi * (d + r_{0,0} + r_{0,1}) / kappa`` (when
      ``include_capacitor=True``) or ``-2 * pi * (r_{0,0} + r_{0,1}) / kappa``
      (when ``include_capacitor=False``).
    - **Zero-screening fallback**: when ``r_{0,0} == r_{0,1} == 0``, delegates
      transparently to ``BilayerEwaldSum``.

  Uses a ``C^3``-smooth Natoli-Ceperley optimal short/long-range breakup on
  ``r_c = rc_fraction * h_min`` (``0 < rc_fraction <= 0.48``), guaranteeing
  that at most the single exact Voronoi minimum image lies inside ``r_c``.
  """

  def __init__(
      self,
      lattice: geometry.Array,
      nspins: Sequence[int],
      interlayer_distance: float = 0.0,
      dielectric_constant: float = 1.0,
      screening_length: float = 0.0,
      screening_lengths: Optional[Sequence[float]] = None,
      ewald_gmax: int = 20,
      rc_fraction: float = 0.45,
      include_capacitor: bool = True,
      allow_charged_capacitor: bool = False,
      same_charge_valleys: bool = False,
      block_charges: Optional[Sequence[float]] = None,
      block_layers: Optional[Sequence[int]] = None,
  ):
    if interlayer_distance < 0.0 or not np.isfinite(interlayer_distance):
      raise ValueError(
          f'interlayer_distance must be finite and >= 0, got '
          f'{interlayer_distance}.'
      )
    if dielectric_constant <= 0.0 or not np.isfinite(dielectric_constant):
      raise ValueError(
          f'dielectric_constant must be finite and > 0, got '
          f'{dielectric_constant}.'
      )
    if ewald_gmax < 1:
      raise ValueError(f'ewald_gmax must be >= 1, got {ewald_gmax}.')
    if (
        not np.isfinite(rc_fraction)
        or float(rc_fraction) <= 0.0
        or float(rc_fraction) > 0.48
    ):
      raise ValueError(
          f'rc_fraction must satisfy 0 < rc_fraction <= 0.48, got '
          f'{rc_fraction}.'
      )

    self.latvec_np = geometry.validate_lattice_2d(lattice)
    self.interlayer_distance = float(interlayer_distance)
    self.dielectric_constant = float(dielectric_constant)
    self.ewald_gmax = int(ewald_gmax)
    self.rc_fraction = float(rc_fraction)
    self.include_capacitor = bool(include_capacitor)
    self.allow_charged_capacitor = bool(allow_charged_capacitor)
    self.same_charge_valleys = bool(same_charge_valleys)

    if screening_lengths is not None:
      sl_tuple = tuple(float(x) for x in screening_lengths)
      if len(sl_tuple) == 1 and self.interlayer_distance == 0.0:
        r0_0 = sl_tuple[0]
        r0_1 = 0.0
      elif len(sl_tuple) == 2:
        r0_0, r0_1 = sl_tuple
      else:
        raise ValueError(
            'screening_lengths must have length 2 (or 1 when '
            f'interlayer_distance=0), got {screening_lengths!r}.'
        )
      if (
          not np.isfinite(r0_0)
          or not np.isfinite(r0_1)
          or r0_0 < 0.0
          or r0_1 < 0.0
      ):
        raise ValueError(
            f'screening_lengths must be finite and >= 0, got {sl_tuple}.'
        )
      # In the explicit two-sheet coincident limit (d == 0), both sheets lie at
      # z = 0 with parallel polarizabilities:
      #   D(q)|_{d=0} = (1 + b_0)(1 + b_1) - b_0 b_1
      #               = 1 + (r_{0,0} + r_{0,1}) * q,
      # so F_{00}(q) = F_{11}(q) = F_{01}(q) = 1 / (1 + (r_{0,0} + r_{0,1}) * q).
      # For a 1-element monolayer spec (r0,), r0_1 == 0 so r0_eff == r0.
      r0_eff = r0_0 + r0_1 if self.interlayer_distance == 0.0 else r0_0
    else:
      if not np.isfinite(screening_length) or float(screening_length) < 0.0:
        raise ValueError(
            f'screening_length must be finite and >= 0, got {screening_length}.'
        )
      r0_0 = r0_1 = float(screening_length)
      r0_eff = float(screening_length)

    self.screening_lengths = (r0_0, r0_1)
    self.screening_length = r0_eff

    use_block_mode = block_charges is not None or block_layers is not None
    if not use_block_mode:
      block_counts = geometry.carrier_block_counts(nspins)
      if len(block_counts) > 2 and (
          not self.same_charge_valleys or self.interlayer_distance != 0.0
      ):
        raise ValueError(
            f'RytovaKeldyshEwaldSum with >2 carrier blocks (got '
            f'{len(block_counts)} blocks from nspins={nspins}) requires '
            'same_charge_valleys=True and interlayer_distance=0.0, or '
            'explicit block_charges/block_layers.'
        )
    else:
      block_counts = _resolve_block_counts(nspins)

    charges, layers = _resolve_block_charges_and_layers(
        block_counts=block_counts,
        interlayer_distance=self.interlayer_distance,
        same_charge_valleys=self.same_charge_valleys,
        block_charges=block_charges,
        block_layers=block_layers,
    )
    self.block_charges = charges
    self.block_layers = layers
    self.n_particles = sum(block_counts)
    self.n_electrons = sum(
        cnt for cnt, q in zip(block_counts, charges) if q < 0.0
    )
    self.n_holes = sum(
        cnt for cnt, q in zip(block_counts, charges) if q > 0.0
    )

    (
        self._sheet0_idx,
        sheet0_q_np,
        self._sheet1_idx,
        sheet1_q_np,
    ) = _build_sheet_partition(
        block_counts,
        charges,
        layers,
        collapse_to_sheet0=(self.interlayer_distance == 0.0),
    )
    self._sheet0_charges = jnp.asarray(sheet0_q_np)
    self._sheet1_charges = jnp.asarray(sheet1_q_np)

    total_charge = float(np.sum(sheet0_q_np) + np.sum(sheet1_q_np))
    net_charge_imbalance = not np.isclose(total_charge, 0.0, atol=1e-12)
    if (
        net_charge_imbalance
        and self.interlayer_distance > 0.0
        and self.include_capacitor
        and not self.allow_charged_capacitor
    ):
      raise ValueError(
          f'Charge-imbalanced two-sheet system (total_charge={total_charge:.3g}) '
          f'with interlayer_distance={self.interlayer_distance} > 0 has an '
          'ambiguous G=0 capacitor energy unless the neutralizing-background '
          'convention is specified. Set include_capacitor=False or '
          'allow_charged_capacitor=True.'
      )

    self._coulomb_fallback: Optional[BilayerEwaldSum] = None
    if r0_0 == 0.0 and r0_1 == 0.0:
      self._coulomb_fallback = BilayerEwaldSum(
          lattice=self.latvec_np,
          nspins=nspins,
          interlayer_distance=self.interlayer_distance,
          dielectric_constant=self.dielectric_constant,
          ewald_gmax=max(self.ewald_gmax, 40),
          include_capacitor=self.include_capacitor,
          allow_charged_capacitor=self.allow_charged_capacitor,
          same_charge_valleys=self.same_charge_valleys,
          block_charges=block_charges,
          block_layers=block_layers,
      )
      return

    self.area = float(abs(np.linalg.det(self.latvec_np)))
    self.dist_fn = geometry.make_minimum_image_distance_fn(self.latvec_np)
    reduced_np = geometry.lll_reduced_basis(self.latvec_np)
    inv_red = np.linalg.inv(reduced_np)
    self.h_min = float(np.amin(1.0 / np.linalg.norm(inv_red, axis=1)))
    self.rc = self.rc_fraction * self.h_min
    self.g_cut = float(self.ewald_gmax) * (2.0 * np.pi / self.h_min)

    gpoints_np, gnorm_np = _halfspace_gvectors_within_radius(
        reduced_np, self.g_cut
    )
    self.gpoints = jnp.asarray(gpoints_np)

    kappa = self.dielectric_constant
    d = self.interlayer_distance

    (
        self._sr_00,
        vl_00_g,
        vs0_00,
        self.self_factor_0,
    ) = _build_intra_sheet_breakup(
        rc=self.rc,
        g_cut=self.g_cut,
        gnorms_kept=gnorm_np,
        kappa=kappa,
        r0_self=(r0_eff if d == 0.0 else r0_0),
        r0_other=(0.0 if d == 0.0 else r0_1),
        d=d,
    )
    self.gweight_00 = jnp.asarray(vl_00_g / self.area)

    if d == 0.0:
      delta_v00_0 = -2.0 * np.pi * r0_eff / kappa
      self.g0_factor_00 = float((delta_v00_0 - vs0_00) / self.area)
      self._sr_11 = self._sr_00
      self.gweight_11 = self.gweight_00
      self.self_factor_1 = self.self_factor_0
      self.g0_factor_11 = self.g0_factor_00
      self._sr_01 = _ShortRangeKernel(kind='none', rc=self.rc)
      self.gweight_01 = jnp.zeros_like(self.gweight_00)
      self.g0_factor_01 = 0.0
    else:
      delta_intra_0 = -2.0 * np.pi * (r0_0 + r0_1) / kappa
      self.g0_factor_00 = float((delta_intra_0 - vs0_00) / self.area)

      if np.isclose(r0_0, r0_1, rtol=1e-14, atol=1e-15):
        self._sr_11 = self._sr_00
        self.gweight_11 = self.gweight_00
        self.self_factor_1 = self.self_factor_0
        self.g0_factor_11 = self.g0_factor_00
      else:
        (
            self._sr_11,
            vl_11_g,
            vs0_11,
            self.self_factor_1,
        ) = _build_intra_sheet_breakup(
            rc=self.rc,
            g_cut=self.g_cut,
            gnorms_kept=gnorm_np,
            kappa=kappa,
            r0_self=r0_1,
            r0_other=r0_0,
            d=d,
        )
        self.gweight_11 = jnp.asarray(vl_11_g / self.area)
        self.g0_factor_11 = float((delta_intra_0 - vs0_11) / self.area)

      self._sr_01, vl_01_g, vs0_01 = _build_inter_sheet_breakup(
          rc=self.rc,
          g_cut=self.g_cut,
          gnorms_kept=gnorm_np,
          kappa=kappa,
          r0_0=r0_0,
          r0_1=r0_1,
          d=d,
      )
      self.gweight_01 = jnp.asarray(vl_01_g / self.area)
      if self.include_capacitor:
        delta_v01_0 = -2.0 * np.pi * (d + r0_0 + r0_1) / kappa
      else:
        delta_v01_0 = -2.0 * np.pi * (r0_0 + r0_1) / kappa
      self.g0_factor_01 = float((delta_v01_0 - vs0_01) / self.area)

  def _intra_real_energy(
      self,
      coords: jnp.ndarray,
      charges: jnp.ndarray,
      sr_kernel: _ShortRangeKernel,
  ) -> jnp.ndarray:
    """Computes short-range intra-sheet pair energy using exact MIC."""
    n_parts = coords.shape[0]
    if n_parts < 2:
      return jnp.asarray(0.0, dtype=coords.dtype)
    dtype = coords.dtype
    q = charges.astype(dtype)
    disp, _ = self.dist_fn(coords, coords)
    r_sq = jnp.sum(disp**2, axis=-1)
    off_diag = ~jnp.eye(n_parts, dtype=bool)
    vs_vals = sr_kernel.eval_jax(r_sq, off_diag)
    qq = q[:, None] * q[None, :]
    return 0.5 * jnp.sum(vs_vals * qq)

  def _inter_real_energy(
      self,
      pos_0: jnp.ndarray,
      q_0: jnp.ndarray,
      pos_1: jnp.ndarray,
      q_1: jnp.ndarray,
  ) -> jnp.ndarray:
    """Computes short-range inter-sheet pair energy using exact MIC."""
    if self._sr_01.kind == 'none' or pos_0.shape[0] == 0 or pos_1.shape[0] == 0:
      return jnp.asarray(0.0, dtype=pos_0.dtype)
    dtype = pos_0.dtype
    qa = q_0.astype(dtype)
    qb = q_1.astype(dtype)
    disp, _ = self.dist_fn(pos_0, pos_1)
    r_sq = jnp.sum(disp**2, axis=-1)
    active = jnp.ones((pos_0.shape[0], pos_1.shape[0]), dtype=bool)
    vs_vals = self._sr_01.eval_jax(r_sq, active)
    qq = qa[:, None] * qb[None, :]
    return jnp.sum(vs_vals * qq)

  def energy(self, positions: jnp.ndarray) -> jnp.ndarray:
    """Evaluates total 2D-periodic Rytova-Keldysh / two-sheet energy in Ha."""
    if self._coulomb_fallback is not None:
      return self._coulomb_fallback.energy(positions)

    coords = jnp.reshape(positions, (self.n_particles, 2))
    dtype = coords.dtype
    if self.n_particles == 0:
      return jnp.asarray(0.0, dtype=dtype)

    gpoints = self.gpoints.astype(dtype)
    has_0 = self._sheet0_idx.size > 0
    has_1 = self._sheet1_idx.size > 0

    total = jnp.asarray(0.0, dtype=dtype)
    if has_0:
      pos_0 = coords[self._sheet0_idx]
      q_0 = self._sheet0_charges.astype(dtype)
      phases_0 = gpoints @ pos_0.T
      s0_re = jnp.cos(phases_0) @ q_0
      s0_im = jnp.sin(phases_0) @ q_0
      u0_real = self._intra_real_energy(pos_0, q_0, self._sr_00)
      u0_recip = jnp.dot(self.gweight_00.astype(dtype), s0_re**2 + s0_im**2)
      u0_self = (
          0.5 * jnp.asarray(self.self_factor_0, dtype=dtype) * jnp.sum(q_0**2)
      )
      q0_sum = jnp.sum(q_0)
      u0_g0 = 0.5 * jnp.asarray(self.g0_factor_00, dtype=dtype) * (q0_sum**2)
      total = total + u0_real + u0_recip + u0_self + u0_g0

    if has_1:
      pos_1 = coords[self._sheet1_idx]
      q_1 = self._sheet1_charges.astype(dtype)
      phases_1 = gpoints @ pos_1.T
      s1_re = jnp.cos(phases_1) @ q_1
      s1_im = jnp.sin(phases_1) @ q_1
      u1_real = self._intra_real_energy(pos_1, q_1, self._sr_11)
      u1_recip = jnp.dot(self.gweight_11.astype(dtype), s1_re**2 + s1_im**2)
      u1_self = (
          0.5 * jnp.asarray(self.self_factor_1, dtype=dtype) * jnp.sum(q_1**2)
      )
      q1_sum = jnp.sum(q_1)
      u1_g0 = 0.5 * jnp.asarray(self.g0_factor_11, dtype=dtype) * (q1_sum**2)
      total = total + u1_real + u1_recip + u1_self + u1_g0

    if has_0 and has_1:
      u01_real = self._inter_real_energy(pos_0, q_0, pos_1, q_1)
      u01_recip = 2.0 * jnp.dot(
          self.gweight_01.astype(dtype), s0_re * s1_re + s0_im * s1_im
      )
      u01_g0 = jnp.asarray(self.g0_factor_01, dtype=dtype) * (q0_sum * q1_sum)
      total = total + u01_real + u01_recip + u01_g0

    return total


def make_rytova_keldysh_ewald_potential(
    lattice: geometry.Array,
    nspins: Sequence[int],
    interlayer_distance: float = 0.0,
    dielectric_constant: float = 1.0,
    screening_length: float = 0.0,
    screening_lengths: Optional[Sequence[float]] = None,
    ewald_gmax: int = 20,
    rc_fraction: float = 0.45,
    include_capacitor: bool = True,
    allow_charged_capacitor: bool = False,
    same_charge_valleys: bool = False,
    block_charges: Optional[Sequence[float]] = None,
    block_layers: Optional[Sequence[int]] = None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
  """Creates a callable evaluating the 2D-periodic Rytova-Keldysh Ewald energy.

  Args:
    lattice: Shape ``(2, 2)`` simulation supercell matrix (columns are vectors).
    nspins: Sequence of particle counts per channel (2-, 3-, 4-, or even
      ``>= 6``-channel tuple).
    interlayer_distance: Out-of-plane separation ``d >= 0`` in Bohr.
    dielectric_constant: Background relative dielectric constant ``kappa > 0``.
    screening_length: Effective 2D screening length ``r_0 >= 0`` in Bohr (used
      when ``screening_lengths`` is ``None``).
    screening_lengths: Optional per-sheet effective screening lengths
      ``(r_{0,0}, r_{0,1})`` in Bohr for two-sheet polarizable heterostructures
      (when ``interlayer_distance == 0.0``, uses the exact coincident-sheet
      limit ``r_{0,eff} = r_{0,0} + r_{0,1}``).
    ewald_gmax: Reciprocal-space cutoff index controlling ``g_cut``.
    rc_fraction: Short-range cutoff fraction ``r_c / h_min`` in ``(0, 0.48]``.
    include_capacitor: Whether to include the physical ``G = 0`` capacitor term.
    allow_charged_capacitor: Whether to permit ``include_capacitor=True`` for
      net-charged two-sheet systems with ``interlayer_distance > 0``.
    same_charge_valleys: If True, treats all carrier blocks as like-charge.
    block_charges: Optional per-block particle charges.
    block_layers: Optional per-block sheet indices in ``{0, 1}``.

  Returns:
    Callable ``potential_fn(positions) -> scalar`` returning the total 2D
    periodic interaction energy in Hartree.
  """
  ewald = RytovaKeldyshEwaldSum(
      lattice=lattice,
      nspins=nspins,
      interlayer_distance=interlayer_distance,
      dielectric_constant=dielectric_constant,
      screening_length=screening_length,
      screening_lengths=screening_lengths,
      ewald_gmax=ewald_gmax,
      rc_fraction=rc_fraction,
      include_capacitor=include_capacitor,
      allow_charged_capacitor=allow_charged_capacitor,
      same_charge_valleys=same_charge_valleys,
      block_charges=block_charges,
      block_layers=block_layers,
  )
  return ewald.energy


def single_carrier_madelung_energy(
    lattice: geometry.Array,
    dielectric_constant: float = 1.0,
    screening_length: float = 0.0,
    screening_lengths: Optional[Sequence[float]] = None,
    interlayer_distance: float = 0.0,
    layer: int = 0,
    ewald_gmax: int = 20,
    rc_fraction: float = 0.45,
    charge: float = -1.0,
) -> float:
  r"""Evaluates the isolated single-carrier periodic Madelung energy in Hartree.

  Uses the exact same ``RytovaKeldyshEwaldSum`` (or ``BilayerEwaldSum`` when
  screening is zero) electrostatic convention as ``local_energy``, so charged
  complex binding energies such as
  :math:`E_b^{X^-}(L) = E_X(L) + E_e(L) - E_{X^-}(L)` can be computed
  consistently at finite supercell size ``L`` without neutralizing-background
  offset errors.

  The single-carrier Madelung energy is strictly translation-invariant, scales
  as ``charge**2``, and is independent of ``include_capacitor`` because only a
  single sheet is occupied.

  Args:
    lattice: Shape ``(2, 2)`` simulation supercell matrix (columns are vectors)
      in Bohr.
    dielectric_constant: Background relative dielectric constant ``kappa > 0``.
    screening_length: Effective 2D screening length ``r_0 >= 0`` in Bohr (used
      when ``screening_lengths`` is ``None``). If zero (and
      ``screening_lengths`` is ``None`` or ``(0.0, 0.0)``), evaluates the
      2D-periodic Coulomb Madelung energy via ``BilayerEwaldSum``.
    screening_lengths: Optional per-sheet effective screening lengths
      ``(r_{0,0}, r_{0,1})`` in Bohr for two-sheet polarizable electrostatics
      (when ``interlayer_distance == 0.0``, uses the exact coincident-sheet
      limit ``r_{0,eff} = r_{0,0} + r_{0,1}``).
    interlayer_distance: Out-of-plane sheet separation ``d >= 0`` in Bohr.
    layer: Sheet index in ``{0, 1}`` occupied by the carrier (relevant when
      ``interlayer_distance > 0`` and ``r_{0,0} != r_{0,1}``).
    ewald_gmax: Reciprocal-space cutoff index controlling ``g_cut`` (the
      zero-screening ``BilayerEwaldSum`` fallback uses ``max(ewald_gmax, 40)``).
    rc_fraction: Short-range cutoff fraction ``r_c / h_min`` in ``(0, 0.48]``.
    charge: Non-zero finite carrier charge (default ``-1.0``).

  Returns:
    Isolated single-carrier periodic Madelung energy ``E_e(L)`` in Hartree.
  """
  q = _validate_charge(charge, 'charge')
  lyr = _validate_layer(layer, 'layer')
  ewald = RytovaKeldyshEwaldSum(
      lattice=lattice,
      nspins=(1, 0),
      interlayer_distance=interlayer_distance,
      dielectric_constant=dielectric_constant,
      screening_length=screening_length,
      screening_lengths=screening_lengths,
      ewald_gmax=ewald_gmax,
      rc_fraction=rc_fraction,
      include_capacitor=False,
      allow_charged_capacitor=False,
      block_charges=(q, -q),
      block_layers=(lyr, 1 - lyr),
  )
  return float(ewald.energy(jnp.zeros((2,))))
