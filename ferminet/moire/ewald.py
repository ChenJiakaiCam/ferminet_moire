"""
2D-periodic Ewald summation for electron-hole bilayers with finite separation.

Essentially same as ferminet/pbc/ewald.py but for bilayers we have to implement Coulomb interactions between particles in different layers separately, adding in the interlayer seapration. 
Configuration here is having electrons in one layer and holes in another, where electron and hole numbers can be varied separately. No fixed nuclei are implemented. 
Also included dielectric screening. 

"""

import math
from typing import Callable, Optional, Sequence, Tuple
import warnings

from ferminet.moire import geometry
import jax
import jax.numpy as jnp
import numpy as np
from scipy import special as scipy_special

# Reciprocal vectors whose Ewald weights fall below this threshold are dropped
# during setup (preserved unchanged for ungated backward compatibility).
_GWEIGHT_TOL = 1e-12
# Tighter reciprocal weight cutoff used when include_gates=True so the slower
# exponential tail Delta W_ab(G) ~ exp(-2 G d_min) maintains full float64
# accuracy and alpha-independence.
_GATE_GWEIGHT_TOL = 1e-15
# Outer-shell boundary weight threshold above which a convergence warning is
# emitted when dual-gate screening is enabled.
_GATE_BOUNDARY_WARN_TOL = 1e-10


def _validate_positive_scalar(
    value: object,
    name: str,
    *,
    allow_inf: bool = False,
) -> float:
  """Validates a strictly positive numeric scalar (rejecting booleans/NaN)."""
  if isinstance(value, (bool, np.bool_)):
    raise ValueError(f'{name} must be a positive real number, got {value!r}.')
  try:
    val = float(value)
  except (TypeError, ValueError) as exc:
    raise ValueError(
        f'{name} must be a positive real number, got {value!r}.'
    ) from exc
  if math.isnan(val) or val <= 0.0:
    raise ValueError(f'{name} must be > 0, got {value!r}.')
  if not allow_inf and math.isinf(val):
    raise ValueError(f'{name} must be finite, got {value!r}.')
  return val


def _resolve_dielectric_parameters(
    dielectric_constant: float,
    dielectric_constant_parallel: Optional[float] = None,
    dielectric_constant_perp: Optional[float] = None,
) -> Tuple[float, float, Optional[float], Optional[float]]:
  """Resolves effective dielectric ``eps_eff`` and anisotropy ``eta``.

  For uniaxial media with in-plane ``eps_par`` and out-of-plane ``eps_perp``:
  ``eps_eff = sqrt(eps_par * eps_perp)`` and ``eta = sqrt(eps_par / eps_perp)``.
  When neither is specified, falls back to isotropic ``dielectric_constant``
  with ``eta = 1.0``.
  """
  eps_iso = _validate_positive_scalar(
      dielectric_constant, 'dielectric_constant'
  )
  has_par = dielectric_constant_parallel is not None
  has_perp = dielectric_constant_perp is not None
  if has_par != has_perp:
    raise ValueError(
        'dielectric_constant_parallel and dielectric_constant_perp must '
        'either both be provided or both be None, got '
        f'dielectric_constant_parallel={dielectric_constant_parallel!r}, '
        f'dielectric_constant_perp={dielectric_constant_perp!r}.'
    )
  if not has_par:
    return eps_iso, 1.0, None, None
  eps_par = _validate_positive_scalar(
      dielectric_constant_parallel, 'dielectric_constant_parallel'
  )
  eps_perp = _validate_positive_scalar(
      dielectric_constant_perp, 'dielectric_constant_perp'
  )
  eps_eff = float(math.sqrt(eps_par * eps_perp))
  eta = float(math.sqrt(eps_par / eps_perp))
  return eps_eff, eta, eps_par, eps_perp


def _resolve_gate_distances(
    include_gates: bool,
    gate_distance: Optional[float] = None,
    gate_distance_bottom: Optional[float] = None,
    gate_distance_top: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
  """Resolves ``(d_bottom, d_top)`` in Bohr when ``include_gates=True``."""
  if not bool(include_gates):
    return None, None
  has_sym = gate_distance is not None
  has_bot = gate_distance_bottom is not None
  has_top = gate_distance_top is not None
  if has_sym and (has_bot or has_top):
    raise ValueError(
        'Specify either gate_distance (symmetric) or '
        '(gate_distance_bottom, gate_distance_top), not both.'
    )
  if has_sym:
    d_sym = _validate_positive_scalar(gate_distance, 'gate_distance')
    return d_sym, d_sym
  if not (has_bot and has_top):
    raise ValueError(
        'include_gates=True requires either gate_distance (symmetric d_b=d_t) '
        'or both gate_distance_bottom and gate_distance_top in Bohr '
        '(math.inf may be passed for one side for a single-gate limit).'
    )
  d_bot = _validate_positive_scalar(
      gate_distance_bottom, 'gate_distance_bottom', allow_inf=True
  )
  d_top = _validate_positive_scalar(
      gate_distance_top, 'gate_distance_top', allow_inf=True
  )
  if math.isinf(d_bot) and math.isinf(d_top):
    raise ValueError(
        'At least one of gate_distance_bottom or gate_distance_top must be '
        'finite when include_gates=True (use include_gates=False for ungated).'
    )
  return d_bot, d_top


def _parry_free_gweight(
    gnorm: np.ndarray,
    area: float,
    alpha: float,
    separation: float,
) -> np.ndarray:
  """Parry 2D Ewald half-space reciprocal weight ``W_d(G)`` for ``d >= 0``."""
  if separation == 0.0:
    return (
        2.0
        * np.pi
        * scipy_special.erfc(gnorm / (2.0 * alpha))
        / (area * gnorm)
    )
  u_plus = gnorm / (2.0 * alpha) + alpha * separation
  u_minus = gnorm / (2.0 * alpha) - alpha * separation
  term_plus = np.exp(
      -(gnorm**2) / (4.0 * alpha**2) - (alpha * separation) ** 2
  ) * scipy_special.erfcx(u_plus)
  term_minus = np.exp(-gnorm * separation) * scipy_special.erfc(u_minus)
  return np.pi * (term_plus + term_minus) / (area * gnorm)


def _dual_gate_delta_f(
    gnorm: np.ndarray,
    a_eff: float,
    b_eff: float,
    d_ab_eff: float,
) -> np.ndarray:
  """Dimensionless gate-image shift ``Delta F_ab(G) <= 0``, overflow-free."""
  if math.isinf(b_eff):
    return -np.exp(-gnorm * (d_ab_eff + 2.0 * a_eff))
  if math.isinf(a_eff):
    return -np.exp(-gnorm * (d_ab_eff + 2.0 * b_eff))
  total_d = a_eff + b_eff + d_ab_eff
  num = (
      np.exp(-2.0 * gnorm * a_eff) * (-np.expm1(-2.0 * gnorm * b_eff))
      + np.exp(-2.0 * gnorm * b_eff)
      * (-np.expm1(-2.0 * gnorm * (a_eff + d_ab_eff)))
  )
  denom = -np.expm1(-2.0 * gnorm * total_d)
  return -np.exp(-gnorm * d_ab_eff) * (num / denom)


def _dual_gate_gated_weight_and_shift(
    gnorm: np.ndarray,
    w_free: np.ndarray,
    area: float,
    alpha: float,
    a_eff: float,
    b_eff: float,
    d_ab_eff: float,
) -> Tuple[np.ndarray, np.ndarray]:
  """Returns ``(W_ab^gated(G), Delta W_ab(G))`` free of overflow/cancellation."""
  delta_f = _dual_gate_delta_f(gnorm, a_eff, b_eff, d_ab_eff)
  dw = (2.0 * np.pi / (area * gnorm)) * delta_f
  w_gated = w_free + dw

  # Guard small-(G * D) regime where W_free and Delta W could partially cancel.
  if math.isinf(b_eff):
    scale_d = a_eff + d_ab_eff
  elif math.isinf(a_eff):
    scale_d = b_eff + d_ab_eff
  else:
    scale_d = a_eff + b_eff + d_ab_eff
  small_mask = (gnorm * scale_d < 0.1) & (gnorm / (2.0 * alpha) <= 1.0)
  if np.any(small_mask):
    g_s = gnorm[small_mask]
    if math.isinf(b_eff):
      form_s = -np.expm1(-2.0 * g_s * a_eff)
    elif math.isinf(a_eff):
      form_s = -np.expm1(-2.0 * g_s * b_eff)
    else:
      total_d = a_eff + b_eff + d_ab_eff
      form_s = (
          (-np.expm1(-2.0 * g_s * a_eff))
          * (-np.expm1(-2.0 * g_s * b_eff))
          / (-np.expm1(-2.0 * g_s * total_d))
      )
    if d_ab_eff == 0.0:
      w_small = (2.0 * np.pi / (area * g_s)) * (
          form_s - scipy_special.erf(g_s / (2.0 * alpha))
      )
    else:
      w_full_s = (
          (2.0 * np.pi / (area * g_s)) * np.exp(-g_s * d_ab_eff) * form_s
      )
      w_sr_s = (np.pi / (area * g_s)) * (
          np.exp(-g_s * d_ab_eff)
          * scipy_special.erfc(alpha * d_ab_eff - g_s / (2.0 * alpha))
          - np.exp(-(g_s**2) / (4.0 * alpha**2) - (alpha * d_ab_eff) ** 2)
          * scipy_special.erfcx(alpha * d_ab_eff + g_s / (2.0 * alpha))
      )
      w_small = w_full_s - w_sr_s
    w_gated = w_gated.copy()
    w_gated[small_mask] = w_small
  return w_gated, dw


def _dual_gate_g0_cap_factor(
    a_eff: float,
    b_eff: float,
    d_ab_eff: float,
    area: float,
) -> float:
  """Unscreened ``G = 0`` dual-gate capacitance factor ``eps_eff * V_ab(0) / A``."""
  if math.isinf(a_eff):
    return float((4.0 * np.pi / area) * b_eff)
  if math.isinf(b_eff):
    return float((4.0 * np.pi / area) * a_eff)
  total_d = a_eff + b_eff + d_ab_eff
  return float((4.0 * np.pi / area) * (a_eff * b_eff) / total_d)


def _validate_nonnegative_scalar(value: object, name: str) -> float:
  """Validates a finite non-negative numeric scalar (rejecting booleans/NaN)."""
  if isinstance(value, (bool, np.bool_)):
    raise ValueError(
        f'{name} must be a non-negative real number, got {value!r}.'
    )
  try:
    val = float(value)
  except (TypeError, ValueError) as exc:
    raise ValueError(
        f'{name} must be a non-negative real number, got {value!r}.'
    ) from exc
  if math.isnan(val) or math.isinf(val) or val < 0.0:
    raise ValueError(f'{name} must be finite and >= 0, got {value!r}.')
  return val


def _dual_gate_total_cap_energy(
    n_e: int,
    n_h: int,
    *,
    same_charge_valleys: bool,
    d_eff: float,
    d_b_eff: float,
    d_t_eff: float,
    eps_eff: float,
    area: float,
) -> float:
  """Cancellation-free exact total ``G = 0`` dual-gate capacitance energy.

  Uses the exact identity (all terms non-negative):
  ``d_b(d + d_t) Q_1^2 + (d_b + d) d_t Q_2^2 + 2 d_b d_t Q_1 Q_2
    = d_b d_t (Q_1 + Q_2)^2 + d (d_b Q_1^2 + d_t Q_2^2)``
  so float32 VMC evaluations never suffer ``+O(d_b) - O(d_b)`` cancellation
  even at arbitrarily large gate distances.
  """
  q1 = -float(n_e)
  q2 = -float(n_h) if same_charge_valleys else float(n_h)
  q_tot = q1 + q2
  pref = 2.0 * np.pi / (eps_eff * area)
  if math.isinf(d_t_eff):
    return float(pref * (d_b_eff * q_tot**2 + d_eff * q2**2))
  if math.isinf(d_b_eff):
    return float(pref * (d_t_eff * q_tot**2 + d_eff * q1**2))
  d_tot_eff = d_b_eff + d_eff + d_t_eff
  return float(
      pref
      * (d_b_eff * d_t_eff * q_tot**2 + d_eff * (d_b_eff * q1**2 + d_t_eff * q2**2))
      / d_tot_eff
  )


def _dual_gate_self_image_energy_single(
    a_eff: float,
    b_eff: float,
    eps_eff: float,
) -> float:
  """Exact isolated single-particle self-image energy in Hartree."""
  if math.isinf(b_eff):
    return float(-1.0 / (4.0 * eps_eff * a_eff))
  if math.isinf(a_eff):
    return float(-1.0 / (4.0 * eps_eff * b_eff))
  total_d = a_eff + b_eff
  frac = a_eff / total_d
  return float(
      (
          2.0 * np.euler_gamma
          + scipy_special.digamma(frac)
          + scipy_special.digamma(1.0 - frac)
      )
      / (4.0 * eps_eff * total_d)
  )


def dual_gate_fourier_kernels(
    gnorm: np.ndarray,
    *,
    interlayer_distance: float = 0.0,
    dielectric_constant: float = 1.0,
    include_gates: bool = False,
    gate_distance: Optional[float] = None,
    gate_distance_bottom: Optional[float] = None,
    gate_distance_top: Optional[float] = None,
    dielectric_constant_parallel: Optional[float] = None,
    dielectric_constant_perp: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Evaluates unsigned 2D Fourier Coulomb kernels ``(V_ee, V_hh, V_eh)`` for ``G != 0``.

  Sets ``G == 0`` entries (``gnorm <= 1e-12``) to ``0.0`` so the returned
  kernels can be used directly in reciprocal-space Hartree-Fock convolutions
  with ``G = 0`` handled separately.

  Returns:
    Tuple ``(v_ee, v_hh, v_eh)`` of float64 arrays matching ``gnorm.shape`` in
    Hartree * Bohr^2 (unsigned positive magnitude; multiply ``v_eh`` by
    ``+1`` for same-charge or ``-1`` for opposite-charge layers).
  """
  d_val = _validate_nonnegative_scalar(
      interlayer_distance, 'interlayer_distance'
  )
  eps_eff, eta, _, _ = _resolve_dielectric_parameters(
      dielectric_constant,
      dielectric_constant_parallel=dielectric_constant_parallel,
      dielectric_constant_perp=dielectric_constant_perp,
  )
  d_bot, d_top = _resolve_gate_distances(
      include_gates=include_gates,
      gate_distance=gate_distance,
      gate_distance_bottom=gate_distance_bottom,
      gate_distance_top=gate_distance_top,
  )
  g_arr = np.asarray(gnorm, dtype=np.float64)
  nz = g_arr > 1e-12
  g_safe = np.where(nz, g_arr, 1.0)
  d_eff = eta * d_val

  if d_bot is None:
    v_intra = np.where(nz, 2.0 * np.pi / (eps_eff * g_safe), 0.0)
    v_inter = v_intra * (np.exp(-g_arr * d_eff) if d_eff > 0.0 else 1.0)
    return v_intra, v_intra, v_inter

  d_b_eff = eta * d_bot
  d_t_eff = eta * d_top

  def _eval_pair(a_eff: float, b_eff: float, d_ab_eff: float) -> np.ndarray:
    if math.isinf(b_eff):
      form = -np.expm1(-2.0 * g_safe * a_eff)
    elif math.isinf(a_eff):
      form = -np.expm1(-2.0 * g_safe * b_eff)
    else:
      total_d = a_eff + b_eff + d_ab_eff
      form = (
          (-np.expm1(-2.0 * g_safe * a_eff))
          * (-np.expm1(-2.0 * g_safe * b_eff))
          / (-np.expm1(-2.0 * g_safe * total_d))
      )
    return np.where(
        nz,
        (2.0 * np.pi / (eps_eff * g_safe)) * np.exp(-g_safe * d_ab_eff) * form,
        0.0,
    )

  v_ee = _eval_pair(d_b_eff, d_eff + d_t_eff, 0.0)
  v_hh = _eval_pair(d_b_eff + d_eff, d_t_eff, 0.0)
  v_eh = _eval_pair(d_b_eff, d_t_eff, d_eff)
  return v_ee, v_hh, v_eh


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
  relative dielectric permittivity ``epsilon_r`` (or uniaxial anisotropic slab
  ``(epsilon_parallel, epsilon_perp)``) and optional grounded top/bottom
  metallic gates.

  In the ungated isotropic default (``include_gates=False``):

  .. math::
      v_{ee}(r) = v_{hh}(r) = \frac{1}{\epsilon_r r}, \qquad
      v_{eh}(r) = -\frac{1}{\epsilon_r \sqrt{r^2 + d^2}},

  where ``r`` is the in-plane distance and ``d >= 0`` is the fixed interlayer
  separation between the electron plane (``z_e = 0``) and the hole plane
  (``z_h = d``).

  When ``include_gates=True``, the electron plane sits at ``z_e = d_b`` and the
  hole plane at ``z_h = d_b + d`` inside a slab of total thickness
  ``D_g = d_b + d + d_t`` bounded by grounded metallic gates at ``z = 0`` and
  ``z = D_g``. Because the gate-image correction ``Delta V_ab(G)`` is smooth
  and decays exponentially in ``G``, the real-space Parry Ewald sum stays
  unchanged while ``Delta V_ab(G)`` is folded into the precomputed reciprocal
  weights and exact ``G = 0`` capacitance matrix.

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
      include_gates: bool = False,
      gate_distance: Optional[float] = None,
      gate_distance_bottom: Optional[float] = None,
      gate_distance_top: Optional[float] = None,
      dielectric_constant_parallel: Optional[float] = None,
      dielectric_constant_perp: Optional[float] = None,
  ):
    """Initializes precomputed lattice and reciprocal-space Ewald tables.

    Args:
      lattice: Shape ``(2, 2)`` simulation supercell matrix (columns are direct
        lattice vectors).
      nspins: Sequence of particle counts per channel: ``(n_electrons, n_holes)``
        (2 channels), ``(n_e_up, n_e_down, n_h_up, n_h_down)`` (4 channels / 2
        carrier blocks), or an even-length ``>= 6`` multi-valley tuple (e.g.
        6 channels / 3 valleys, which requires ``same_charge_valleys=True`` and
        ``interlayer_distance=0.0``).
      interlayer_distance: Out-of-plane distance ``d >= 0`` between electron and
        hole layers in Bohr.
      dielectric_constant: Relative isotropic dielectric constant ``epsilon_r > 0``
        (ignored if both ``dielectric_constant_parallel`` and
        ``dielectric_constant_perp`` are specified).
      ewald_gmax: Reciprocal-space cutoff index in each direction.
      nlatvec: Real-space image shell cutoff around the minimum-image vector.
      alpha: Optional override for Ewald splitting parameter ``alpha``. Defaults
        to ``5.0 / h_min`` where ``h_min`` is the smallest perpendicular height
        of the simulation cell.
      include_capacitor: If True (default), include the physical ``G = 0``
        capacitor energy: for ungated bilayers ``+(2 * pi * d / (eps * A)) *
        N_e * N_h``; for ``include_gates=True`` the exact finite dual-gate
        capacitance matrix ``(1 / (2 A)) [N_e^2 V_ee(0) + N_h^2 V_hh(0)
        + 2 q_1 q_2 N_e N_h V_eh(0)]``. If False, subtract this uniform ``G = 0``
        capacitor contribution (per-layer neutralizing backgrounds).
      allow_charged_capacitor: If False (default), raises ``ValueError`` for
        ungated charge-imbalanced bilayers with ``interlayer_distance > 0`` and
        ``include_capacitor=True``. Not required when ``include_gates=True``
        because grounded metallic gates physically neutralize net charge.
      same_charge_valleys: If True, treats all carrier blocks as repulsive
        like-charge electrons (e.g. two or three coplanar valleys ``+-Q_1``,
        ``+-Q_2``, ``+-Q_3``). Required (along with ``interlayer_distance=0.0``)
        whenever ``nspins`` defines more than 2 carrier blocks.
      include_gates: If True, enables exact dual-gate metallic screening.
        Default False preserves 100% backward-compatible ungated behavior (any
        ``gate_distance*`` arguments are ignored when False).
      gate_distance: Symmetric distance ``d_b = d_t > 0`` in Bohr from layer 1
        to the bottom gate and layer 2 to the top gate (used when
        ``include_gates=True``).
      gate_distance_bottom: Distance ``d_b > 0`` in Bohr from layer 1 (electrons)
        to the bottom metallic gate (used when ``include_gates=True``; may be
        ``math.inf`` if ``gate_distance_top`` is finite for single-top-gate).
      gate_distance_top: Distance ``d_t > 0`` in Bohr from layer 2 (holes) to
        the top metallic gate (used when ``include_gates=True``; may be
        ``math.inf`` if ``gate_distance_bottom`` is finite for single-bottom-gate).
      dielectric_constant_parallel: Optional in-plane relative permittivity
        ``epsilon_parallel > 0`` for uniaxial anisotropic slabs (e.g. hBN).
      dielectric_constant_perp: Optional out-of-plane relative permittivity
        ``epsilon_perp > 0`` for uniaxial anisotropic slabs.
    """

    block_counts = geometry.carrier_block_counts(nspins)
    d_val = _validate_nonnegative_scalar(
        interlayer_distance, 'interlayer_distance'
    )
    if nlatvec < 0:
      raise ValueError(f'nlatvec must be >= 0, got {nlatvec}.')

    eps_eff, eta, eps_par, eps_perp = _resolve_dielectric_parameters(
        dielectric_constant,
        dielectric_constant_parallel=dielectric_constant_parallel,
        dielectric_constant_perp=dielectric_constant_perp,
    )
    d_bot, d_top = _resolve_gate_distances(
        include_gates=include_gates,
        gate_distance=gate_distance,
        gate_distance_bottom=gate_distance_bottom,
        gate_distance_top=gate_distance_top,
    )

    if len(block_counts) == 2:
      self.n_electrons, self.n_holes = block_counts
    else:
      if not bool(same_charge_valleys) or d_val != 0.0:
        raise ValueError(
            f'BilayerEwaldSum with >2 carrier blocks (got {len(block_counts)} '
            f'blocks from nspins={nspins}) requires same_charge_valleys=True '
            f'and interlayer_distance=0.0, got '
            f'same_charge_valleys={bool(same_charge_valleys)}, '
            f'interlayer_distance={d_val}.'
        )
      self.n_electrons = sum(block_counts)
      self.n_holes = 0

    self.latvec_np = geometry.validate_lattice_2d(lattice) # Note this is the supercell lattice, not the moire unit cell lattice
    self.interlayer_distance = d_val
    self.dielectric_constant = float(dielectric_constant)
    self.dielectric_constant_parallel = eps_par
    self.dielectric_constant_perp = eps_perp
    self.eps_eff = float(eps_eff)
    self.anisotropy_eta = float(eta)
    self.effective_interlayer_distance = (
        self.interlayer_distance
        if self.anisotropy_eta == 1.0
        else float(self.anisotropy_eta * self.interlayer_distance)
    )
    self.include_capacitor = bool(include_capacitor)
    self.allow_charged_capacitor = bool(allow_charged_capacitor)
    self.same_charge_valleys = bool(same_charge_valleys)
    self.include_gates = bool(include_gates)
    self.gate_distance_bottom = d_bot
    self.gate_distance_top = d_top
    self.total_gate_distance = (
        None
        if not self.include_gates
        else float(d_bot + self.interlayer_distance + d_top)
    )

    net_charge_imbalance = (
        (self.n_electrons + self.n_holes) != 0
        if self.same_charge_valleys
        else (self.n_electrons != self.n_holes)
    )
    if (
        not self.include_gates
        and net_charge_imbalance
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
    grid = np.meshgrid(
        np.arange(-nlatvec, nlatvec + 1, dtype=np.int32),
        np.arange(-nlatvec, nlatvec + 1, dtype=np.int32),
        indexing='ij',
    )
    indices = np.stack([grid[0].ravel(), grid[1].ravel()], axis=-1)
    self.lattice_displacements = jnp.asarray(indices @ self.latvec_np.T)
    self.center_image_idx = 2 * nlatvec * (nlatvec + 1)

    inv_lat = np.linalg.inv(self.latvec_np)
    smallest_height = float(np.amin(1.0 / np.linalg.norm(inv_lat, axis=1)))
    self.alpha = float(5.0 / smallest_height if alpha is None else alpha)
    if self.alpha <= 0.0:
      raise ValueError(f'Ewald alpha must be > 0, got {self.alpha}.')

    # Half-space reciprocal lattice vectors G.
    g_indices = _halfspace_gpoint_indices_2d(ewald_gmax)
    rec_rows = 2.0 * np.pi * inv_lat  # rows are b_1, b_2
    gpoints_np = g_indices @ rec_rows
    gnorm_np = np.linalg.norm(gpoints_np, axis=-1)

    d_eff = self.effective_interlayer_distance
    w0_np = _parry_free_gweight(gnorm_np, self.area, self.alpha, 0.0)

    # Self-interaction and base short-range G=0 factors.
    self.self_const_factor = -self.alpha / np.sqrt(np.pi)
    g0_sr_0 = -2.0 * np.sqrt(np.pi) / (self.area * self.alpha)

    if not self.include_gates:
      keep = w0_np > _GWEIGHT_TOL
      gpoints_kept = gpoints_np[keep]
      gnorm_kept = gnorm_np[keep]
      w0_kept = w0_np[keep]

      self.gpoints = jnp.asarray(gpoints_kept)
      self.gweight_coplanar = jnp.asarray(w0_kept)
      self.gweight_coplanar_e = self.gweight_coplanar
      self.gweight_coplanar_h = self.gweight_coplanar

      if d_eff == 0.0:
        self.gweight_interlayer = self.gweight_coplanar
      else:
        wd_kept = _parry_free_gweight(gnorm_kept, self.area, self.alpha, d_eff)
        self.gweight_interlayer = jnp.asarray(wd_kept)

      self.g0_coplanar_factor = g0_sr_0
      self.g0_coplanar_e_factor = g0_sr_0
      self.g0_coplanar_h_factor = g0_sr_0
      if self.include_capacitor:
        self.g0_interlayer_factor = float(
            (2.0 * np.sqrt(np.pi) / self.area)
            * (
                np.exp(-((self.alpha * d_eff) ** 2)) / self.alpha
                + np.sqrt(np.pi) * d_eff * scipy_special.erf(self.alpha * d_eff)
            )
        )
      else:
        self.g0_interlayer_factor = float(
            (2.0 * np.sqrt(np.pi) / self.area)
            * (
                np.exp(-((self.alpha * d_eff) ** 2)) / self.alpha
                - np.sqrt(np.pi) * d_eff * scipy_special.erfc(self.alpha * d_eff)
            )
        )
      self.g0_cap_ee_factor = 0.0
      self.g0_cap_hh_factor = 0.0
      self.g0_cap_eh_factor = 0.0
      self._g0_sr_0 = g0_sr_0
      self._g0_inter_sr_attr = self.g0_interlayer_factor
      self._gated_cap_energy_total = 0.0
      self.self_image_energy_e = 0.0
      self.self_image_energy_h = 0.0
      self.self_image_energy = 0.0
    else:
      d_b_eff = float(self.anisotropy_eta * d_bot)
      d_t_eff = float(self.anisotropy_eta * d_top)
      wd_free_np = (
          w0_np
          if d_eff == 0.0
          else _parry_free_gweight(gnorm_np, self.area, self.alpha, d_eff)
      )
      w_ee_np, dw_ee_np = _dual_gate_gated_weight_and_shift(
          gnorm_np, w0_np, self.area, self.alpha, d_b_eff, d_eff + d_t_eff, 0.0
      )
      w_hh_np, dw_hh_np = _dual_gate_gated_weight_and_shift(
          gnorm_np, w0_np, self.area, self.alpha, d_b_eff + d_eff, d_t_eff, 0.0
      )
      w_eh_np, dw_eh_np = _dual_gate_gated_weight_and_shift(
          gnorm_np, wd_free_np, self.area, self.alpha, d_b_eff, d_t_eff, d_eff
      )

      on_boundary = (np.abs(g_indices[:, 0]) == ewald_gmax) | (
          np.abs(g_indices[:, 1]) == ewald_gmax
      )
      boundary_max = float(
          max(
              np.max(np.abs(w0_np[on_boundary])),
              np.max(np.abs(w_ee_np[on_boundary])),
              np.max(np.abs(w_hh_np[on_boundary])),
              np.max(np.abs(w_eh_np[on_boundary])),
          )
      )
      if boundary_max > _GATE_BOUNDARY_WARN_TOL:
        warnings.warn(
            f'Dual-gate Ewald reciprocal weight at outer shell '
            f'ewald_gmax={ewald_gmax} is {boundary_max:.2e} '
            f'(> {_GATE_BOUNDARY_WARN_TOL:.0e}); consider increasing '
            'ewald_gmax for close gates.',
            RuntimeWarning,
            stacklevel=2,
        )

      # Keep every G where either the bare Parry weight OR any gate-image shift
      # exceeds _GATE_GWEIGHT_TOL (note Delta W_ab(G) decays exponentially in G
      # while w0 decays as a Gaussian, and total gated weights can be negative).
      keep = (
          (w0_np > _GATE_GWEIGHT_TOL)
          | (np.abs(dw_ee_np) > _GATE_GWEIGHT_TOL)
          | (np.abs(dw_hh_np) > _GATE_GWEIGHT_TOL)
          | (np.abs(dw_eh_np) > _GATE_GWEIGHT_TOL)
      )
      self.gpoints = jnp.asarray(gpoints_np[keep])
      self.gweight_coplanar_e = jnp.asarray(w_ee_np[keep])
      self.gweight_coplanar_h = jnp.asarray(w_hh_np[keep])
      self.gweight_coplanar = self.gweight_coplanar_e
      self.gweight_interlayer = jnp.asarray(w_eh_np[keep])

      # G=0 factors: zero-mean Parry baseline + exact dual-gate capacitance.
      g0_inter_sr_attr = float(
          (2.0 * np.sqrt(np.pi) / self.area)
          * (
              np.exp(-((self.alpha * d_eff) ** 2)) / self.alpha
              - np.sqrt(np.pi) * d_eff * scipy_special.erfc(self.alpha * d_eff)
          )
      )
      c_ee = _dual_gate_g0_cap_factor(d_b_eff, d_eff + d_t_eff, 0.0, self.area)
      c_hh = _dual_gate_g0_cap_factor(d_b_eff + d_eff, d_t_eff, 0.0, self.area)
      c_eh = _dual_gate_g0_cap_factor(d_b_eff, d_t_eff, d_eff, self.area)
      self.g0_cap_ee_factor = c_ee
      self.g0_cap_hh_factor = c_hh
      self.g0_cap_eh_factor = c_eh
      self._g0_sr_0 = g0_sr_0
      self._g0_inter_sr_attr = g0_inter_sr_attr
      self._gated_cap_energy_total = (
          _dual_gate_total_cap_energy(
              self.n_electrons,
              self.n_holes,
              same_charge_valleys=self.same_charge_valleys,
              d_eff=d_eff,
              d_b_eff=d_b_eff,
              d_t_eff=d_t_eff,
              eps_eff=self.eps_eff,
              area=self.area,
          )
          if self.include_capacitor
          else 0.0
      )

      if self.include_capacitor:
        self.g0_coplanar_e_factor = float(g0_sr_0 + c_ee)
        self.g0_coplanar_h_factor = float(g0_sr_0 + c_hh)
        # Signed for attractive e-h inside _interlayer_energy:
        # opposite charges contribute -(c_eh / eps_eff) * N_e * N_h.
        self.g0_interlayer_factor = float(g0_inter_sr_attr - c_eh)
      else:
        self.g0_coplanar_e_factor = g0_sr_0
        self.g0_coplanar_h_factor = g0_sr_0
        self.g0_interlayer_factor = g0_inter_sr_attr
      self.g0_coplanar_factor = self.g0_coplanar_e_factor

      self.self_image_energy_e = _dual_gate_self_image_energy_single(
          d_b_eff, d_eff + d_t_eff, self.eps_eff
      )
      self.self_image_energy_h = _dual_gate_self_image_energy_single(
          d_b_eff + d_eff, d_t_eff, self.eps_eff
      )
      self.self_image_energy = float(
          self.n_electrons * self.self_image_energy_e
          + self.n_holes * self.self_image_energy_h
      )

  def _coplanar_energy(
      self,
      coords: jnp.ndarray,
      gweight: Optional[jnp.ndarray] = None,
      g0_factor: Optional[float] = None,
  ) -> jnp.ndarray:
    """Computes unscreened periodic energy for one coplanar species.

    U = U_real + U_k + U_self + U_G0

    Args:
      coords: Shape ``(N, 2)`` array of in-plane coordinates in one layer.
      gweight: Optional half-space reciprocal weights (defaults to
        ``self.gweight_coplanar``).
      g0_factor: Optional ``G = 0`` scalar factor (defaults to
        ``self.g0_coplanar_factor``).
    """

    n_parts = coords.shape[0]
    if n_parts == 0:
      return jnp.asarray(0.0, dtype=coords.dtype)

    dtype = coords.dtype
    lat_disp = self.lattice_displacements.astype(dtype)
    gpoints = self.gpoints.astype(dtype)
    gweight_arr = (
        self.gweight_coplanar if gweight is None else gweight
    ).astype(dtype)
    g0_val = self.g0_coplanar_factor if g0_factor is None else g0_factor

    displacements, _ = self.dist_fn(coords, coords)
    rvec = displacements[None, ...] + lat_disp[:, None, None, :]
    r_sq = jnp.sum(rvec**2, axis=-1)

    n_imgs = lat_disp.shape[0]
    mask = jnp.ones((n_imgs, n_parts, n_parts), dtype=dtype)
    mask = mask.at[self.center_image_idx].set(1.0 - jnp.eye(n_parts, dtype=dtype))

    r_sq_safe = jnp.where(mask < 0.5, 1.0, jnp.maximum(r_sq, 1e-24))
    r_safe = jnp.sqrt(r_sq_safe)

    pot_term = jax.lax.erfc(self.alpha * r_safe) / r_safe
    v_real = 0.5 * jnp.sum(pot_term * mask)

    phases = gpoints @ coords.T
    sf_real = jnp.sum(jnp.cos(phases), axis=-1)
    sf_imag = jnp.sum(jnp.sin(phases), axis=-1)
    v_recip = jnp.dot(gweight_arr, sf_real**2 + sf_imag**2)

    v_self = jnp.asarray(self.self_const_factor, dtype=dtype) * n_parts
    v_g0 = 0.5 * jnp.asarray(g0_val, dtype=dtype) * (n_parts**2)

    return v_real + v_recip + v_self + v_g0

  def _interlayer_energy(
      self,
      pos_e: jnp.ndarray,
      pos_h: jnp.ndarray,
      g0_factor: Optional[float] = None,
  ) -> jnp.ndarray:
    """Computes unscreened periodic interaction energy between e and h layers."""

    n_e = pos_e.shape[0]
    n_h = pos_h.shape[0]
    if n_e == 0 or n_h == 0:
      return jnp.asarray(0.0, dtype=pos_e.dtype)

    dtype = pos_e.dtype
    lat_disp = self.lattice_displacements.astype(dtype)
    gpoints = self.gpoints.astype(dtype)
    gweight_d = self.gweight_interlayer.astype(dtype)
    d_sq = jnp.asarray(self.effective_interlayer_distance**2, dtype=dtype)
    g0_val = self.g0_interlayer_factor if g0_factor is None else g0_factor

    displacements, _ = self.dist_fn(pos_e, pos_h)
    rvec = displacements[None, ...] + lat_disp[:, None, None, :]
    r_3d_sq = jnp.sum(rvec**2, axis=-1) + d_sq
    r_safe = jnp.sqrt(jnp.maximum(r_3d_sq, 1e-24))
    v_real = -jnp.sum(jax.lax.erfc(self.alpha * r_safe) / r_safe)

    phases_e = gpoints @ pos_e.T
    phases_h = gpoints @ pos_h.T
    se_real = jnp.sum(jnp.cos(phases_e), axis=-1)
    se_imag = jnp.sum(jnp.sin(phases_e), axis=-1)
    sh_real = jnp.sum(jnp.cos(phases_h), axis=-1)
    sh_imag = jnp.sum(jnp.sin(phases_h), axis=-1)
    re_se_sh_conj = se_real * sh_real + se_imag * sh_imag
    v_recip = -2.0 * jnp.dot(gweight_d, re_se_sh_conj)

    v_g0 = jnp.asarray(g0_val, dtype=dtype) * (n_e * n_h)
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
    inv_eps = 1.0 / self.eps_eff
    u_ee = inv_eps * self._coplanar_energy(
        pos_e,
        gweight=self.gweight_coplanar_e,
        g0_factor=self.g0_coplanar_e_factor,
    )
    u_hh = inv_eps * self._coplanar_energy(
        pos_h,
        gweight=self.gweight_coplanar_h,
        g0_factor=self.g0_coplanar_h_factor,
    )
    inter_sign = -1.0 if self.same_charge_valleys else 1.0
    u_eh = (inter_sign * inv_eps) * self._interlayer_energy(pos_e, pos_h)
    return u_ee, u_hh, u_eh

  def energy(self, positions: jnp.ndarray) -> jnp.ndarray:
    """Evaluates total screened Coulomb energy ``U_ee + U_hh + U_eh``."""
    coords = jnp.reshape(positions, (self.n_electrons + self.n_holes, 2))
    if self.same_charge_valleys and self.interlayer_distance == 0.0:
      return (1.0 / self.eps_eff) * self._coplanar_energy(
          coords,
          gweight=self.gweight_coplanar_e,
          g0_factor=self.g0_coplanar_e_factor,
      )
    pos_e = coords[: self.n_electrons]
    pos_h = coords[self.n_electrons :]
    if self.include_gates and self.include_capacitor:
      # Evaluate zero-mean G=0 parts per component and add the pre-combined
      # cancellation-free capacitance energy once to avoid float32 precision
      # loss when d_b or d_t is large.
      inv_eps = 1.0 / self.eps_eff
      u_ee_sr = inv_eps * self._coplanar_energy(
          pos_e, gweight=self.gweight_coplanar_e, g0_factor=self._g0_sr_0
      )
      u_hh_sr = inv_eps * self._coplanar_energy(
          pos_h, gweight=self.gweight_coplanar_h, g0_factor=self._g0_sr_0
      )
      inter_sign = -1.0 if self.same_charge_valleys else 1.0
      u_eh_sr = (inter_sign * inv_eps) * self._interlayer_energy(
          pos_e, pos_h, g0_factor=self._g0_inter_sr_attr
      )
      cap_total = jnp.asarray(self._gated_cap_energy_total, dtype=coords.dtype)
      return u_ee_sr + u_hh_sr + u_eh_sr + cap_total
    u_ee, u_hh, u_eh = self.components(pos_e, pos_h)
    return u_ee + u_hh + u_eh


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
    include_gates: bool = False,
    gate_distance: Optional[float] = None,
    gate_distance_bottom: Optional[float] = None,
    gate_distance_top: Optional[float] = None,
    dielectric_constant_parallel: Optional[float] = None,
    dielectric_constant_perp: Optional[float] = None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
  """Creates a callable evaluating the 2D-periodic bilayer Coulomb energy.

  Args:
    lattice: Shape ``(2, 2)`` simulation supercell matrix (columns are vectors).
    nspins: Sequence ``(n_electrons, n_holes)`` (2 channels), 4-channel
      spin/valley tuple (2 blocks), or even-length ``>= 6`` multi-valley tuple
      (e.g. 6 channels / 3 coplanar like-charge valleys).
    interlayer_distance: Out-of-plane separation ``d >= 0`` in Bohr.
    dielectric_constant: Relative dielectric constant ``epsilon_r > 0``.
    ewald_gmax: Reciprocal-space integer cutoff per direction.
    nlatvec: Real-space image cutoff around the minimum-image displacement.
    alpha: Optional override for Ewald splitting parameter.
    include_capacitor: Whether to include the ``G = 0`` capacitor term.
    allow_charged_capacitor: Whether to permit ``include_capacitor=True`` when
      ``n_electrons != n_holes`` and ``interlayer_distance > 0`` (ungated).
    same_charge_valleys: If True, treats all carrier blocks as repulsive
      like-charge electrons (e.g. two or three coplanar valleys ``+-Q_1``,
      ``+-Q_2``, ``+-Q_3``). Required when ``nspins`` defines >2 blocks.
    include_gates: If True, enables exact dual-gate metallic screening.
    gate_distance: Symmetric gate distance ``d_b = d_t > 0`` in Bohr.
    gate_distance_bottom: Bottom gate distance ``d_b > 0`` in Bohr.
    gate_distance_top: Top gate distance ``d_t > 0`` in Bohr.
    dielectric_constant_parallel: Optional in-plane relative permittivity.
    dielectric_constant_perp: Optional out-of-plane relative permittivity.

  Returns:
    Callable ``potential_fn(positions) -> scalar`` returning ``U_ee + U_hh + U_eh``.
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
      include_gates=include_gates,
      gate_distance=gate_distance,
      gate_distance_bottom=gate_distance_bottom,
      gate_distance_top=gate_distance_top,
      dielectric_constant_parallel=dielectric_constant_parallel,
      dielectric_constant_perp=dielectric_constant_perp,
  )
  return ewald.energy
    

    
    
    
    
    
      
      
    

    
    
    
    
    
    
    
    
    
    
    
    
    
    
      
    
      
    
  
    
    
    
    
    
    
    