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

"""2x2 continuum model parameters, supercells, and band solver for twisted TMD homobilayers.

Implements the effective two-component (layer-pseudospin) continuum Hamiltonian
for AA-stacked twisted transition-metal dichalcogenide homobilayers (such as
twisted bilayer MoTe2, tMoTe2), following:

  - F. Wu, T. Lovorn, E. Tutuc, I. Martin, and A. H. MacDonald,
    Phys. Rev. Lett. 122, 086402 (2019).
  - A. P. Reddy, F. Alsallom, Y. Zhang, T. Devakul, and L. Fu,
    Phys. Rev. B 108, 085117 (2023).
  - X. Li, Y. Chen, B. Li, H. Chen, F. Wu, J. Chen, and W. Ren,
    "Deep Learning Sheds Light on Integer and Fractional Topological Insulators",
    arXiv:2503.11756 (2025), Main Eqs. (1)-(2), (4) and SI Eqs. (1)-(3),
    Tables I and III.

After particle-hole transformation, the single-particle 2x2 hole Hamiltonian in
the layer pseudospin basis ``(bottom, top)`` is:

  H_up(r) = [ (-i grad - K_+)^2 / (2 m*) + Delta_b(r) + V_z/2,   Delta_T(r) ]
            [ Delta_T*(r),   (-i grad - K_-)^2 / (2 m*) + Delta_t(r) - V_z/2 ]

  H_dn(r) = H_up*(r)
          = [ (-i grad + K_+)^2 / (2 m*) + Delta_b(r) + V_z/2,   Delta_T*(r) ]
            [ Delta_T(r),    (-i grad + K_-)^2 / (2 m*) + Delta_t(r) - V_z/2 ]

with first-shell reciprocal lattice vectors (using the canonical 120-deg
triangular primitive lattice ``l_1 = a_M (sqrt(3)/2, -1/2)``,
``l_2 = a_M (0, 1)`` from ``geometry.triangular_lattice``):

  g_i = (4 pi / (sqrt(3) a_M)) (cos(pi (i-1) / 3), sin(pi (i-1) / 3)), i=1..6
  K_+ = (g_1 + g_2) / 3,   K_- = (g_1 + g_6) / 3
  Delta_{b/t}(r) = -2 V sum_{i in {1,3,5}} cos(g_i . r +- delta)
  Delta_T(r)     = w (1 + exp(i g_2 . r) + exp(i g_3 . r))

Optional second-harmonic intralayer potential ``V_2, delta_2`` and interlayer
tunneling ``w_2``, vertical displacement field ``V_z``, twist momentum ``k_s``,
and finite interlayer separation ``d`` are also supported.

All internal calculations returned for FermiNet use Hartree atomic units
(lengths in Bohr, wavevectors in Bohr^-1, energies in Hartree, masses in m_0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional, Sequence, Tuple, Union

from ferminet import network_blocks
from ferminet.moire import geometry
from ferminet.utils import units
import jax.numpy as jnp
import numpy as np


# Exact CODATA unit conversion constants (consistent with tmose2_continuum.py).
HARTREE_TO_MEV: float = 27211.386245988
MEV_TO_HARTREE: float = 1.0 / HARTREE_TO_MEV
NM_TO_BOHR: float = 10.0 * units.BOHR_ANGSTROM
BOHR_TO_NM: float = 1.0 / NM_TO_BOHR
NM_INV_TO_BOHR_INV: float = 0.1 * units.ANGSTROM_BOHR
BOHR_INV_TO_NM_INV: float = 1.0 / NM_INV_TO_BOHR_INV


# Verified parameter presets from the literature.
# Default tMoTe2 parameters: Reddy et al., PRB 108, 085117 (2023) &
# Li et al., arXiv:2503.11756 (2025) SI Table I.
TMOTE2_REDDY2023_PARAMS = {
    'name': 'tmote2_reddy2023',
    'a0_nm': 0.352,
    'mass': 0.62,
    'v_mev': 11.2,
    'w_mev': -13.3,
    'delta_deg': -91.0,
    'v2_mev': 0.0,
    'w2_mev': 0.0,
    'delta2_deg': 0.0,
    'dielectric_constant': 10.0,
}

TMD_HOMOBILAYER_PRESETS = {
    'tmote2': TMOTE2_REDDY2023_PARAMS,
    'tmote2_reddy2023': TMOTE2_REDDY2023_PARAMS,
    'tmote2_li2025': TMOTE2_REDDY2023_PARAMS,
}


def require_strict_int(
    value,
    name: str,
    *,
    min_value: Optional[int] = None,
) -> int:
  """Validates that ``value`` is a strict integer (rejecting bools & floats)."""
  if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
    raise ValueError(
        f'{name} must be an integer (not bool or float), got {value!r} '
        f'({type(value).__name__}).'
    )
  iv = int(value)
  if min_value is not None and iv < min_value:
    raise ValueError(f'{name} must be >= {min_value}, got {iv}.')
  return iv


def validate_strict_int_matrix_2x2(
    matrix,
    name: str = 'supercell_matrix',
) -> np.ndarray:
  """Validates a ``(2, 2)`` matrix of strict integers before NumPy coercion.

  Rejects booleans (including mixed tuples like ``((3, True), (0, 4))``) and
  non-integer floats (including near-integers like ``3.00002``).
  """
  if isinstance(matrix, np.ndarray):
    if matrix.shape != (2, 2):
      raise ValueError(f'{name} must have shape (2, 2), got {matrix.shape}.')
    if matrix.dtype == np.bool_:
      raise ValueError(
          f'{name} must be a (2, 2) integer matrix (not bool), got {matrix!r}.'
      )
    if np.issubdtype(matrix.dtype, np.integer):
      return matrix.astype(int, copy=True)
    if matrix.dtype != object:
      raise ValueError(
          f'{name} must be a (2, 2) integer matrix (not {matrix.dtype}), '
          f'got {matrix!r}.'
      )
    rows = matrix.tolist()
  else:
    rows = matrix

  try:
    row_list = list(rows)
  except TypeError as exc:
    raise ValueError(
        f'{name} must be a (2, 2) integer matrix, got {matrix!r}.'
    ) from exc
  if len(row_list) != 2:
    raise ValueError(
        f'{name} must have shape (2, 2), got {len(row_list)} rows.'
    )
  out = np.zeros((2, 2), dtype=int)
  for r in range(2):
    try:
      col_list = list(row_list[r])
    except TypeError as exc:
      raise ValueError(
          f'{name}[{r}] must be a length-2 integer sequence, got {row_list[r]!r}.'
      ) from exc
    if len(col_list) != 2:
      raise ValueError(
          f'{name}[{r}] must have length 2, got {len(col_list)}.'
      )
    for c in range(2):
      out[r, c] = require_strict_int(col_list[c], f'{name}[{r}][{c}]')
  return out


@dataclass(frozen=True)
class TMDHomobilayerModel:
  """Container for a 2x2 twisted TMD homobilayer continuum model."""

  name: str
  theta_deg: float
  a0_nm: float
  a_m_nm: float
  a_m_bohr: float
  mass: float
  v_mev: float
  w_mev: float
  delta_deg: float
  v2_mev: float
  w2_mev: float
  delta2_deg: float
  displacement_field_mev: float
  dielectric_constant: float
  interlayer_distance_nm: float
  # Atomic-unit quantities for FermiNet / JAX.
  v_hartree: float
  w_hartree: float
  delta_rad: float
  v2_hartree: float
  w2_hartree: float
  delta2_rad: float
  displacement_field_hartree: float
  interlayer_distance_bohr: float
  primitive_lattice_bohr: np.ndarray  # (2, 2), columns are l_1, l_2
  unit_lattice_bohr: np.ndarray       # (2, 2), primitive or rectangular/sqrt3
  sim_lattice_bohr: np.ndarray        # (2, 2), columns are L_1, L_2
  supercell_matrix: np.ndarray        # (2, 2) int: sim = prim @ supercell_matrix
  num_moire_cells: int
  g_first_shell_bohr_inv: np.ndarray  # (6, 2): g_1 .. g_6
  k_plus_bohr_inv: np.ndarray         # (2,): (g_1 + g_2) / 3
  k_minus_bohr_inv: np.ndarray        # (2,): (g_1 + g_6) / 3
  twist_momentum_bohr_inv: np.ndarray  # (2,): k_s

  def local_energy_kwargs(
      self,
      *,
      ewald_gmax: int = 100,
      nlatvec: int = 1,
      ewald_alpha: Optional[float] = None,
      include_coulomb: bool = True,
      include_madelung: bool = True,
      time_reversal_spin_down: bool = True,
  ) -> dict:
    """Builds keyword arguments for ``spinor_hamiltonian.local_energy``."""
    v_moire = (
        (self.v_hartree, self.v2_hartree)
        if self.v2_hartree != 0.0
        else self.v_hartree
    )
    delta = (
        (self.delta_rad, self.delta2_rad)
        if self.v2_hartree != 0.0
        else self.delta_rad
    )
    w_tunnel = (
        (self.w_hartree, self.w2_hartree)
        if self.w2_hartree != 0.0
        else self.w_hartree
    )
    return {
        'lattice': self.sim_lattice_bohr.copy(),
        'moire_lattice': self.primitive_lattice_bohr.copy(),
        'mass': self.mass,
        'k_plus': self.k_plus_bohr_inv.copy(),
        'k_minus': self.k_minus_bohr_inv.copy(),
        'twist_momentum': self.twist_momentum_bohr_inv.copy(),
        'v_moire': v_moire,
        'delta': delta,
        'w_tunnel': w_tunnel,
        'displacement_field': self.displacement_field_hartree,
        'dielectric_constant': self.dielectric_constant,
        'interlayer_distance': self.interlayer_distance_bohr,
        'ewald_gmax': require_strict_int(ewald_gmax, 'ewald_gmax', min_value=1),
        'nlatvec': require_strict_int(nlatvec, 'nlatvec', min_value=0),
        'ewald_alpha': ewald_alpha,
        'include_coulomb': bool(include_coulomb),
        'include_madelung': bool(include_madelung),
        'time_reversal_spin_down': bool(time_reversal_spin_down),
    }


def moire_period_nm(a0_nm: float, theta_deg: float) -> float:
  """Returns the homobilayer moire period ``a_M = a_0 / (2 sin(theta/2))``."""
  a0 = float(a0_nm)
  theta = float(theta_deg)
  if not math.isfinite(a0) or a0 <= 0.0:
    raise ValueError(f'a0_nm must be finite and positive, got {a0_nm}.')
  if not math.isfinite(theta) or not (0.0 < theta < 60.0):
    raise ValueError(
        f'theta_deg must be in (0, 60), got {theta_deg}.'
    )
  return a0 / (2.0 * math.sin(math.radians(theta) / 2.0))


def moire_reciprocal_vectors_and_kpoints(
    primitive_lattice: geometry.Array,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Computes ``(g_1..g_6, K_+, K_-)`` for a triangular moire lattice.

  For the canonical 120-degree primitive lattice ``geometry.triangular_lattice``
  with ``l_1 = a_M (sqrt(3)/2, -1/2)``, ``l_2 = a_M (0, 1)``, the returned
  ``g_all[i - 1]`` matches Eq. (1) of Li et al. (arXiv:2503.11756):
    ``g_i = (4 pi / (sqrt(3) a_M)) (cos(pi (i-1)/3), sin(pi (i-1)/3))``
  with ``K_+ = (g_1 + g_2) / 3`` and ``K_- = (g_1 + g_6) / 3``.

  Computed in exact NumPy float64 regardless of ``jax_enable_x64``.

  Args:
    primitive_lattice: ``(2, 2)`` triangular primitive lattice (columns are
      direct lattice vectors) in Bohr.

  Returns:
    ``(g_all, k_plus, k_minus)`` with shapes ``(6, 2)``, ``(2,)``, ``(2,)`` in
    ``Bohr^-1``.
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  # Validate triangularity using geometry helper, then compute exact float64
  # reciprocal vectors directly in NumPy so results do not depend on x64 mode.
  geometry.moire_first_shell_gvectors(prim)
  b_rows = 2.0 * np.pi * np.linalg.inv(prim)
  b1, b2 = b_rows[0], b_rows[1]
  if float(np.dot(b1, b2)) >= 0.0:
    g_all = np.stack([b1, b2, b2 - b1, -b1, -b2, b1 - b2], axis=0)
  else:
    g_all = np.stack([b1, b1 + b2, b2, -b1, -(b1 + b2), -b2], axis=0)
  # For right-handed primitive_lattice (det > 0), g_all is ordered in 60-deg
  # counter-clockwise steps [g_1, g_2, g_3, g_4, g_5, g_6].
  k_plus = (g_all[0] + g_all[1]) / 3.0
  k_minus = (g_all[0] + g_all[5]) / 3.0
  return g_all, k_plus, k_minus


def moire_second_shell_gvectors(
    g_first_shell: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
  """Returns 2nd-shell intralayer ``(3, 2)`` and tunneling ``(3, 2)`` G-vectors.

  Given ``g_1..g_6`` from ``moire_reciprocal_vectors_and_kpoints``:
    - Intralayer 2nd C3 shell (norm ``sqrt(3) |g_1|``):
      ``(g_1 + g_2, g_3 + g_4, g_5 + g_6)`` (sum = 0, 120-deg apart).
    - Interlayer tunneling 2nd shell in periodic gauge (momentum transfer norm
      ``2 |K_+|`` relative to ``K_+ - K_- = (g_2 + g_3) / 3``):
      ``(g_2 + g_3, -g_1, +g_1)``.
  """
  g = np.asarray(g_first_shell, dtype=np.float64)
  if g.shape != (6, 2):
    raise ValueError(f'Expected g_first_shell shape (6, 2), got {g.shape}.')
  g_intra_2 = np.stack([g[0] + g[1], g[2] + g[3], g[4] + g[5]], axis=0)
  g_tunnel_2 = np.stack([g[1] + g[2], -g[0], g[0]], axis=0)
  return g_intra_2, g_tunnel_2


def build_supercell_lattices(
    a_m_bohr: float,
    supercell: Tuple[int, int] = (3, 3),
    cell_type: str = 'triangular',
    supercell_matrix: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Constructs ``(L_prim, L_unit, L_sim, S_total)`` for a twisted TMD bilayer.

  Args:
    a_m_bohr: Moire lattice constant in Bohr.
    supercell: ``(N_1, N_2)`` supercell repetitions along ``L_unit`` columns.
    cell_type: One of:
      - ``'triangular'``: ``L_unit = L_prim`` (1 moire cell per unit cell;
        used for n=-2, -2/3 (3x4), -3/5 (3x5), -1/3 (6x6) in Li et al. 2025).
      - ``'rectangular'``: ``L_unit = L_prim @ [[2, 0], [1, 1]]`` giving
        ``l_1 = a_M (sqrt(3), 0)``, ``l_2 = a_M (0, 1)`` (2 moire cells per
        unit cell; used for n=-1 in Li et al. 2025 Table III).
      - ``'sqrt3'``: ``L_unit = L_prim @ [[2, -1], [1, 1]]`` (3 moire cells per
        unit cell; ``supercell=(3, 3)`` gives the 27-site ``3sqrt(3) x 3sqrt(3)``
        supercell of Li et al. 2025 Fig. 4 and Table VIII).
    supercell_matrix: Optional explicit ``(2, 2)`` integer matrix ``S`` such
      that ``L_sim = L_prim @ S`` (overrides ``supercell`` and ``cell_type``).

  Returns:
    ``(L_prim, L_unit, L_sim, S_total)`` where ``L_sim = L_prim @ S_total``.
  """
  a_m = float(a_m_bohr)
  l_prim = np.array(
      [[0.5 * math.sqrt(3.0) * a_m, 0.0], [-0.5 * a_m, a_m]],
      dtype=np.float64,
  )
  if supercell_matrix is not None:
    s_mat = validate_strict_int_matrix_2x2(
        supercell_matrix, name='supercell_matrix'
    )
    if int(round(np.linalg.det(s_mat))) == 0:
      raise ValueError(
          'supercell_matrix must be non-singular, '
          f'got {supercell_matrix!r}.'
      )
    l_sim = l_prim @ s_mat.astype(np.float64)
    return l_prim, l_prim.copy(), l_sim, s_mat

  if len(supercell) != 2:
    raise ValueError(
        f'supercell must be a pair of positive integers, got {supercell!r}.'
    )
  n1 = require_strict_int(supercell[0], 'supercell[0]', min_value=1)
  n2 = require_strict_int(supercell[1], 'supercell[1]', min_value=1)
  cell_key = cell_type.strip().lower()
  if cell_key == 'triangular':
    m_unit = np.eye(2, dtype=int)
  elif cell_key == 'rectangular':
    m_unit = np.array([[2, 0], [1, 1]], dtype=int)
  elif cell_key in ('sqrt3', 'sqrt3xsqrt3'):
    m_unit = np.array([[2, -1], [1, 1]], dtype=int)
  else:
    raise ValueError(
        f"Unsupported cell_type={cell_type!r}; expected 'triangular', "
        "'rectangular', or 'sqrt3'."
    )
  s_diag = np.diag([n1, n2]).astype(int)
  s_total = m_unit @ s_diag
  l_unit = l_prim @ m_unit.astype(np.float64)
  l_sim = l_prim @ s_total.astype(np.float64)
  return l_prim, l_unit, l_sim, s_total


def make_supercell_mbz_kpoints(
    primitive_lattice: geometry.Array,
    sim_lattice: geometry.Array,
    sort_by_norm: bool = True,
) -> np.ndarray:
  """Returns the ``N_cell`` supercell crystal momenta folded into the 1st mBZ.

  Every returned wavevector ``k`` satisfies ``exp(i k . L) = 1`` for every
  supercell lattice vector ``L`` (columns of ``sim_lattice``), and the
  ``N_cell = |det(L_prim^-1 L_sim)|`` vectors are distinct modulo the primitive
  reciprocal lattice ``B_prim = 2 pi L_prim^-1``. Each vector is folded into
  the Wigner-Seitz (first) moire Brillouin zone around Gamma.

  This matches the k-point sets used in Li et al. (arXiv:2503.11756, SI Sec. III)
  for both closed-shell integer-filling envelopes and full-mBZ trainable
  fractional-filling envelopes.

  Args:
    primitive_lattice: ``(2, 2)`` primitive lattice in Bohr.
    sim_lattice: ``(2, 2)`` supercell lattice commensurate with
      ``primitive_lattice``.
    sort_by_norm: If True (default), sort k-points by ascending Euclidean norm
      (then polar angle for deterministic tie-breaking).

  Returns:
    ``np.ndarray`` of shape ``(N_cell, 2)`` in ``Bohr^-1``.
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  sim = geometry.validate_lattice_2d(sim_lattice, name='sim_lattice')
  s_mat = geometry.validate_commensurate(prim, sim)
  n_cell = abs(int(round(np.linalg.det(s_mat))))

  b_prim = 2.0 * np.pi * np.linalg.inv(prim)
  b_sim = 2.0 * np.pi * np.linalg.inv(sim)
  # Express b_sim rows in the primitive reciprocal basis: b_sim = (S^-1)^T b_prim.
  b_prim_inv = np.linalg.inv(b_prim)

  # Enumerate integer combinations of b_sim rows and deduplicate modulo b_prim.
  bound = int(np.max(np.abs(s_mat))) * 2 + 2
  seen = {}
  k_candidates = []
  for m1 in range(-bound, bound + 1):
    for m2 in range(-bound, bound + 1):
      k_raw = m1 * b_sim[0] + m2 * b_sim[1]
      frac = k_raw @ b_prim_inv
      # Map fractional coords into [0, 1) with integer wrap for exact k storage
      # (never add a tolerance offset to the stored wavevector!).
      int_shift = np.floor(frac + 1e-9)
      frac_exact = frac - int_shift
      key = (
          int(round(frac_exact[0] * 1e6)),
          int(round(frac_exact[1] * 1e6)),
      )
      if key not in seen:
        seen[key] = True
        k_candidates.append(k_raw - int_shift @ b_prim)
  if len(k_candidates) != n_cell:
    raise RuntimeError(
        f'Expected {n_cell} distinct mBZ k-points, found {len(k_candidates)}.'
    )

  # Fold each k-point into the Wigner-Seitz cell of b_prim (nearest to Gamma).
  shifts = np.array(
      [
          n1 * b_prim[0] + n2 * b_prim[1]
          for n1 in range(-2, 3)
          for n2 in range(-2, 3)
      ],
      dtype=np.float64,
  )
  k_folded = []
  for k in k_candidates:
    shifted = k[None, :] + shifts
    norms = np.linalg.norm(shifted, axis=-1)
    min_norm = np.min(norms)
    # Deterministic tie-breaking on Brillouin-zone boundary using angle.
    tied = np.where(norms <= min_norm + 1e-10)[0]
    best = min(
        tied,
        key=lambda idx: (
            round(float(np.arctan2(shifted[idx, 1], shifted[idx, 0])), 9),
            round(float(shifted[idx, 0]), 9),
        ),
    )
    k_folded.append(shifted[best])

  kpts = np.asarray(k_folded, dtype=np.float64)
  if sort_by_norm:
    order = sorted(
        range(n_cell),
        key=lambda idx: (
            round(float(np.linalg.norm(kpts[idx])), 9),
            round(float(np.arctan2(kpts[idx, 1], kpts[idx, 0])), 9),
        ),
    )
    kpts = kpts[order]
  return kpts


def fold_kpoint_to_mbz(
    k_raw: Sequence[float] | np.ndarray,
    primitive_lattice: geometry.Array,
) -> np.ndarray:
  """Folds a 2D wavevector ``k_raw`` into the 1st mBZ Wigner-Seitz cell."""
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  b_prim = 2.0 * np.pi * np.linalg.inv(prim)
  b_prim_inv = np.linalg.inv(b_prim)
  k_arr = np.asarray(k_raw, dtype=np.float64)
  if k_arr.shape != (2,) or not np.all(np.isfinite(k_arr)):
    raise ValueError(f'k_raw must be a finite (2,) vector, got {k_raw!r}.')
  # Map into [0, 1)^2 of b_prim first with exact integer shifts.
  frac = k_arr @ b_prim_inv
  int_shift = np.floor(frac + 1e-9)
  k_unit = k_arr - int_shift @ b_prim
  shifts = np.array(
      [
          n1 * b_prim[0] + n2 * b_prim[1]
          for n1 in range(-2, 3)
          for n2 in range(-2, 3)
      ],
      dtype=np.float64,
  )
  shifted = k_unit[None, :] + shifts
  norms = np.linalg.norm(shifted, axis=-1)
  min_norm = np.min(norms)
  tied = np.where(norms <= min_norm + 1e-10)[0]
  best = min(
      tied,
      key=lambda idx: (
          round(float(np.arctan2(shifted[idx, 1], shifted[idx, 0])), 9),
          round(float(shifted[idx, 0]), 9),
      ),
  )
  return shifted[best].copy()


def resolve_com_momentum_xy(
    primitive_lattice: geometry.Array,
    sim_lattice: geometry.Array,
    com_momentum_xy: Sequence[int],
) -> np.ndarray:
  """Resolves integer supercell momentum coordinates ``(kx, ky)`` into 1st mBZ.

  Computes ``k = kx * G_1 + ky * G_2`` (where ``G_1, G_2`` are the rows of
  ``2 pi L_sim^-1``) and folds it into the first moire Brillouin zone. For a
  diagonal ``N_1 x N_2`` triangular supercell (Li et al., arXiv:2503.11756,
  SI Fig. 2 & Tables VI-VII), ``(kx, ky)`` satisfies
  ``exp(i k . l_1) = exp(2 pi i kx / N_1)`` and
  ``exp(i k . l_2) = exp(2 pi i ky / N_2)``.
  """
  if len(com_momentum_xy) != 2:
    raise ValueError(
        f'com_momentum_xy must be a pair of integers (kx, ky), got '
        f'{com_momentum_xy!r}.'
    )
  kx = require_strict_int(com_momentum_xy[0], 'com_momentum_xy[0]')
  ky = require_strict_int(com_momentum_xy[1], 'com_momentum_xy[1]')
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  sim = geometry.validate_lattice_2d(sim_lattice, name='sim_lattice')
  geometry.validate_commensurate(prim, sim)
  b_sim = 2.0 * np.pi * np.linalg.inv(sim)
  k_raw = kx * b_sim[0] + ky * b_sim[1]
  return fold_kpoint_to_mbz(k_raw, prim)


def resolve_com_momentum_paper_index(
    primitive_lattice: geometry.Array,
    sim_lattice: geometry.Array,
    paper_index: int,
) -> Tuple[np.ndarray, Tuple[int, int]]:
  """Resolves Li et al. (2025) linear momentum index ``k_paper = kx + N_1 * ky``.

  Requires a diagonal triangular supercell ``L_sim = L_prim @ diag(N_1, N_2)``
  (such as ``3x4`` for ``n=-2/3`` Table VI or ``3x5`` for ``n=-3/5`` Table VII,
  where ``paper_index in {0, 1, 2}`` corresponds to the three nearly degenerate
  FCI ground states ``(kx, ky) = (0, 0), (1, 0), (2, 0)``).

  Returns:
    ``(k_mbz_bohr_inv, (kx, ky))``.
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  sim = geometry.validate_lattice_2d(sim_lattice, name='sim_lattice')
  s_mat = geometry.validate_commensurate(prim, sim)
  if s_mat[0, 1] != 0 or s_mat[1, 0] != 0 or s_mat[0, 0] <= 0 or s_mat[1, 1] <= 0:
    raise ValueError(
        'com_momentum_paper_index (k = kx + N_1 * ky from Li et al. SI Fig. 2) '
        'is only defined for diagonal positive triangular supercells '
        f'L_sim = L_prim @ diag(N_1, N_2), got supercell matrix {s_mat.tolist()}. '
        'Use com_momentum_xy=(kx, ky) for non-diagonal supercells.'
    )
  n1, n2 = int(s_mat[0, 0]), int(s_mat[1, 1])
  idx = require_strict_int(paper_index, 'com_momentum_paper_index', min_value=0)
  if idx >= n1 * n2:
    raise ValueError(
        f'com_momentum_paper_index={idx} out of range [0, {n1 * n2}) for '
        f'{n1}x{n2} supercell.'
    )
  kx = idx % n1
  ky = idx // n1
  return resolve_com_momentum_xy(prim, sim, (kx, ky)), (kx, ky)


def mbz_kpoint_xy_and_paper_indices(
    primitive_lattice: geometry.Array,
    sim_lattice: geometry.Array,
    kpoints: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
  """Returns supercell ``(kx, ky)`` coordinates and optional Li et al. linear indices.

  For a diagonal ``N_1 x N_2`` triangular supercell, returns ``(xy, paper_idx)``
  where ``xy`` has shape ``(nk, 2)`` in ``[0, N_1) x [0, N_2)`` and
  ``paper_idx = xy[:, 0] + N_1 * xy[:, 1]``. For non-diagonal supercells,
  returns ``(xy_raw, None)`` where ``xy_raw = round(k @ L_sim / (2 pi))``.
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  sim = geometry.validate_lattice_2d(sim_lattice, name='sim_lattice')
  s_mat = geometry.validate_commensurate(prim, sim)
  kpts = (
      make_supercell_mbz_kpoints(prim, sim)
      if kpoints is None
      else np.asarray(kpoints, dtype=np.float64)
  )
  coords = (kpts @ sim) / (2.0 * np.pi)
  if not np.allclose(coords, np.rint(coords), atol=1e-8):
    raise ValueError('kpoints are not commensurate with sim_lattice.')
  xy = np.rint(coords).astype(int)
  if s_mat[0, 1] == 0 and s_mat[1, 0] == 0 and s_mat[0, 0] > 0 and s_mat[1, 1] > 0:
    n1, n2 = int(s_mat[0, 0]), int(s_mat[1, 1])
    xy = np.column_stack([xy[:, 0] % n1, xy[:, 1] % n2])
    paper = xy[:, 0] + n1 * xy[:, 1]
    return xy, paper
  return xy, None


def chern_polarization_translation_allowed(
    primitive_lattice: geometry.Array,
    sim_lattice: geometry.Array,
    nspins: Sequence[int],
) -> Tuple[Tuple[bool, bool, bool], ...]:
  """Checks whether ``(Z_1, Z_2, Z_12)`` are allowed by primitive translations.

  Under simultaneous primitive translation by ``l_a`` (columns of
  ``primitive_lattice``), ``Z_alpha(G_j) = exp(i G_j . sum_{i in alpha} r_i)``
  acquires phase ``exp(2 pi i N_alpha (M^-1)_{j a})``, where
  ``L_sim = L_prim @ M``. Thus ``<Z_alpha(G)>`` can be nonzero in a primitive
  translation eigenstate iff the corresponding row (or row sum for ``G_1+G_2``)
  of ``N_alpha * M^-1`` has integer entries.

  Note that symmetry allowance alone does NOT establish a quantized single-point
  Chern marker (e.g., fractional CDW/FCI cells like ``6x6`` with ``N=12`` allow
  nonzero ``Z``, while translation-symmetry-broken states such as unpolarized
  ``n=-1`` in Li et al. SI Table V can also have nonzero ``Z``).

  Returns a tuple of ``(z1_ok, z2_ok, z12_ok)`` boolean triples per channel
  (all True for empty channels).
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  sim = geometry.validate_lattice_2d(sim_lattice, name='sim_lattice')
  m_mat = geometry.validate_commensurate(prim, sim)
  m_inv = np.linalg.inv(m_mat.astype(np.float64))
  out = []
  for idx, count in enumerate(nspins):
    n_ch = require_strict_int(count, f'nspins[{idx}]', min_value=0)
    if n_ch == 0:
      out.append((True, True, True))
    else:
      phases = float(n_ch) * m_inv
      all_rows = np.vstack([phases, phases[0] + phases[1]])
      allowed = np.all(
          np.isclose(all_rows, np.rint(all_rows), rtol=0.0, atol=1e-9), axis=1
      )
      out.append((bool(allowed[0]), bool(allowed[1]), bool(allowed[2])))
  return tuple(out)


def chern_polarization_channel_validity(
    primitive_lattice: geometry.Array,
    sim_lattice: geometry.Array,
    nspins: Sequence[int],
) -> Tuple[bool, ...]:
  """Checks per-spin-channel integer-filling validity for the Chern marker.

  The single-point Resta/Chern marker (Li et al., arXiv:2503.11756, Eqs. (6)-(7);
  Kang et al., PRL 126, 016402, 2021) is designed for **integer per-spin
  fillings** ``N_alpha % N_cell == 0`` (where ``N_cell = |det(L_prim^-1 L_sim)|``),
  which is sufficient (though not necessary) for ``N_alpha M^-1 in Z^{2x2}``.
  At fractional per-spin fillings, even if ``N_alpha M^-1 in Z^{2x2}`` allows
  nonzero ``<Z_alpha(G)>`` (e.g. ``cdw_1_3_27`` or ``cdw_1_3_36``), the
  single-point formula does not generally give a quantized band Chern number;
  and when ``N_alpha M^-1`` has non-integer entries (e.g. ``fci_2_3``,
  ``fci_3_5``, ``n1_unpol``), translation eigenstates have vanishing
  ``<Z_alpha(G)>`` along the corresponding reciprocal vectors.

  Returns a tuple of booleans (one per spin channel in ``nspins``): ``True``
  if the channel is empty or has integer per-spin filling ``N_alpha % N_cell == 0``.
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  sim = geometry.validate_lattice_2d(sim_lattice, name='sim_lattice')
  m_mat = geometry.validate_commensurate(prim, sim)
  n_cell = abs(int(round(np.linalg.det(m_mat))))
  validity = []
  for idx, count in enumerate(nspins):
    n_ch = require_strict_int(count, f'nspins[{idx}]', min_value=0)
    validity.append(n_ch == 0 or (n_ch % n_cell == 0))
  return tuple(validity)


def is_chern_polarization_well_defined(
    primitive_lattice: geometry.Array,
    sim_lattice: geometry.Array,
    nspins: Sequence[int],
) -> bool:
  """Returns True iff every occupied spin channel supports a non-vanishing ``<Z(G)>``."""
  return all(
      chern_polarization_channel_validity(primitive_lattice, sim_lattice, nspins)
  )


def make_supercell_primitive_shifts(
    primitive_lattice: geometry.Array,
    sim_lattice: geometry.Array,
) -> np.ndarray:
  """Returns the ``N_cell`` distinct primitive-cell shifts ``l`` inside ``L_sim``.

  Used for constructing center-of-mass momentum ``k_p``-symmetrized
  wavefunctions (Li et al., arXiv:2503.11756, Eq. (9)):

    Psi_{k_p}(r_1, ..., r_N, S) = sum_{l in supercell} exp(i k_p . l)
                                  * Psi_Net(r_1 - l, ..., r_N - l, S)

  Args:
    primitive_lattice: ``(2, 2)`` primitive lattice in Bohr.
    sim_lattice: ``(2, 2)`` commensurate supercell lattice in Bohr.

  Returns:
    ``np.ndarray`` of shape ``(N_cell, 2)`` in Bohr, starting with ``(0, 0)``.
  """
  prim = geometry.validate_lattice_2d(
      primitive_lattice, name='primitive_lattice'
  )
  sim = geometry.validate_lattice_2d(sim_lattice, name='sim_lattice')
  s_mat = geometry.validate_commensurate(prim, sim)
  n_cell = abs(int(round(np.linalg.det(s_mat))))
  sim_inv = np.linalg.inv(sim)

  bound = int(np.max(np.abs(s_mat))) * 2 + 2
  seen = {}
  shifts = []
  # Ensure (0, 0) is first.
  for n1 in range(-bound, bound + 1):
    for n2 in range(-bound, bound + 1):
      l_vec = n1 * prim[:, 0] + n2 * prim[:, 1]
      frac = sim_inv @ l_vec
      int_shift = np.floor(frac + 1e-9)
      frac_exact = frac - int_shift
      key = (
          int(round(frac_exact[0] * 1e6)),
          int(round(frac_exact[1] * 1e6)),
      )
      if key not in seen:
        seen[key] = True
        shifts.append(l_vec - sim @ int_shift)
  if len(shifts) != n_cell:
    raise RuntimeError(
        f'Expected {n_cell} distinct primitive shifts, found {len(shifts)}.'
    )
  shifts_arr = np.asarray(shifts, dtype=np.float64)
  order = sorted(
      range(n_cell),
      key=lambda idx: (
          round(float(np.linalg.norm(shifts_arr[idx])), 9),
          round(float(shifts_arr[idx, 0]), 9),
          round(float(shifts_arr[idx, 1]), 9),
      ),
  )
  return shifts_arr[order]


def build_tmd_homobilayer_model(
    *,
    preset: str = 'tmote2_reddy2023',
    theta_deg: float = 2.0,
    supercell: Tuple[int, int] = (3, 3),
    cell_type: str = 'triangular',
    supercell_matrix: Optional[Sequence[Sequence[int]]] = None,
    a0_nm: Optional[float] = None,
    mass: Optional[float] = None,
    v_mev: Optional[float] = None,
    w_mev: Optional[float] = None,
    delta_deg: Optional[float] = None,
    v2_mev: Optional[float] = None,
    w2_mev: Optional[float] = None,
    delta2_deg: Optional[float] = None,
    displacement_field_mev: float = 0.0,
    dielectric_constant: Optional[float] = None,
    interlayer_distance_nm: float = 0.0,
    twist_flux: Tuple[float, float] = (0.0, 0.0),
) -> TMDHomobilayerModel:
  """Constructs a ``TMDHomobilayerModel`` with verified atomic-unit quantities.

  Args:
    preset: Name of parameter preset (default ``'tmote2_reddy2023'`` matching
      Reddy et al. PRB 108, 085117 (2023) and Li et al. arXiv:2503.11756
      Table I).
    theta_deg: Twist angle in degrees.
    supercell: ``(N_1, N_2)`` supercell repetitions along ``L_unit``.
    cell_type: ``'triangular'``, ``'rectangular'``, or ``'sqrt3'``.
    supercell_matrix: Optional explicit ``(2, 2)`` integer matrix ``S`` with
      ``L_sim = L_prim @ S``.
    a0_nm: Optional override for monolayer lattice constant (nm).
    mass: Optional override for hole effective mass (units of ``m_0``).
    v_mev: Optional override for 1st-harmonic intralayer potential ``V`` (meV).
    w_mev: Optional override for 1st-harmonic interlayer tunneling ``w`` (meV).
    delta_deg: Optional override for intralayer phase ``delta`` (degrees).
    v2_mev: Optional 2nd-harmonic intralayer potential ``V_2`` (meV).
    w2_mev: Optional 2nd-harmonic interlayer tunneling ``w_2`` (meV).
    delta2_deg: Optional 2nd-harmonic intralayer phase ``delta_2`` (degrees).
    displacement_field_mev: Vertical displacement field ``V_z`` (meV), adding
      ``+V_z / 2`` on bottom layer and ``-V_z / 2`` on top layer.
    dielectric_constant: Optional override for relative dielectric constant.
    interlayer_distance_nm: Optional finite interlayer separation ``d`` (nm);
      defaults to ``0.0`` (coplanar 2D Coulomb as in Li et al. 2025).
    twist_flux: ``(phi_1, phi_2)`` boundary-condition flux insertion in units
      of ``2 pi`` along supercell reciprocal vectors ``G_1, G_2`` so
      ``k_s = phi_1 G_1 + phi_2 G_2``.

  Returns:
    ``TMDHomobilayerModel`` dataclass instance.
  """
  key = preset.strip().lower()
  if key not in TMD_HOMOBILAYER_PRESETS:
    raise ValueError(
        f'Unknown preset={preset!r}; expected one of '
        f'{sorted(TMD_HOMOBILAYER_PRESETS)}.'
    )
  base = TMD_HOMOBILAYER_PRESETS[key]
  a0 = float(base['a0_nm'] if a0_nm is None else a0_nm)
  m_eff = float(base['mass'] if mass is None else mass)
  v1 = float(base['v_mev'] if v_mev is None else v_mev)
  w1 = float(base['w_mev'] if w_mev is None else w_mev)
  d1 = float(base['delta_deg'] if delta_deg is None else delta_deg)
  v2 = float(base['v2_mev'] if v2_mev is None else v2_mev)
  w2 = float(base['w2_mev'] if w2_mev is None else w2_mev)
  d2 = float(base['delta2_deg'] if delta2_deg is None else delta2_deg)
  vz = float(displacement_field_mev)
  eps = float(
      base['dielectric_constant']
      if dielectric_constant is None
      else dielectric_constant
  )
  d_nm = float(interlayer_distance_nm)

  if not math.isfinite(m_eff) or m_eff <= 0.0:
    raise ValueError(f'mass must be finite and positive, got {m_eff}.')
  if not math.isfinite(eps) or eps <= 0.0:
    raise ValueError(
        f'dielectric_constant must be finite and positive, got {eps}.'
    )
  if not math.isfinite(d_nm) or d_nm < 0.0:
    raise ValueError(
        f'interlayer_distance_nm must be finite and >= 0, got {d_nm}.'
    )

  a_m_nm = moire_period_nm(a0, theta_deg)
  a_m_bohr = a_m_nm * NM_TO_BOHR
  l_prim, l_unit, l_sim, s_mat = build_supercell_lattices(
      a_m_bohr,
      supercell=supercell,
      cell_type=cell_type,
      supercell_matrix=supercell_matrix,
  )
  n_cells = abs(int(round(np.linalg.det(s_mat))))
  g_all, k_plus, k_minus = moire_reciprocal_vectors_and_kpoints(l_prim)

  flux = np.asarray(twist_flux, dtype=np.float64)
  if flux.shape != (2,) or not np.all(np.isfinite(flux)):
    raise ValueError(
        f'twist_flux must be a finite length-2 sequence, got {twist_flux!r}.'
    )
  b_sim = 2.0 * np.pi * np.linalg.inv(l_sim)
  k_s = flux[0] * b_sim[0] + flux[1] * b_sim[1]

  return TMDHomobilayerModel(
      name=base['name'],
      theta_deg=float(theta_deg),
      a0_nm=a0,
      a_m_nm=a_m_nm,
      a_m_bohr=a_m_bohr,
      mass=m_eff,
      v_mev=v1,
      w_mev=w1,
      delta_deg=d1,
      v2_mev=v2,
      w2_mev=w2,
      delta2_deg=d2,
      displacement_field_mev=vz,
      dielectric_constant=eps,
      interlayer_distance_nm=d_nm,
      v_hartree=v1 * MEV_TO_HARTREE,
      w_hartree=w1 * MEV_TO_HARTREE,
      delta_rad=math.radians(d1),
      v2_hartree=v2 * MEV_TO_HARTREE,
      w2_hartree=w2 * MEV_TO_HARTREE,
      delta2_rad=math.radians(d2),
      displacement_field_hartree=vz * MEV_TO_HARTREE,
      interlayer_distance_bohr=d_nm * NM_TO_BOHR,
      primitive_lattice_bohr=l_prim,
      unit_lattice_bohr=l_unit,
      sim_lattice_bohr=l_sim,
      supercell_matrix=s_mat,
      num_moire_cells=n_cells,
      g_first_shell_bohr_inv=g_all,
      k_plus_bohr_inv=k_plus,
      k_minus_bohr_inv=k_minus,
      twist_momentum_bohr_inv=k_s,
  )


def _plane_wave_hamiltonian(
    model: TMDHomobilayerModel,
    k_bohr_inv: np.ndarray,
    *,
    spin: str = 'up',
    pw_cutoff: int = 5,
    ns_list: Optional[Sequence[Tuple[int, int]]] = None,
    idx_map: Optional[dict[Tuple[int, int], int]] = None,
    g_list: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, list[Tuple[int, int]], np.ndarray]:
  """Builds the 2*N_pw x 2*N_pw plane-wave Bloch Hamiltonian ``H_spin(k)``."""
  spin_key = spin.strip().lower()
  if spin_key not in ('up', 'down', 'dn'):
    raise ValueError(f"spin must be 'up' or 'down', got {spin!r}.")
  is_up = spin_key == 'up'

  pw_cutoff = require_strict_int(pw_cutoff, 'pw_cutoff', min_value=0)
  g1 = model.g_first_shell_bohr_inv[0]
  g2 = model.g_first_shell_bohr_inv[1]
  if ns_list is None or idx_map is None or g_list is None:
    ns_list = [
        (n1, n2)
        for n1 in range(-pw_cutoff, pw_cutoff + 1)
        for n2 in range(-pw_cutoff, pw_cutoff + 1)
    ]
    idx_map = {n: i for i, n in enumerate(ns_list)}
    g_list = np.asarray(
        [n1 * g1 + n2 * g2 for n1, n2 in ns_list], dtype=np.float64
    )

  n_pw = len(ns_list)
  h_mat = np.zeros((2 * n_pw, 2 * n_pw), dtype=np.complex128)
  k_b = (model.k_plus_bohr_inv if is_up else -model.k_plus_bohr_inv) - model.twist_momentum_bohr_inv
  k_t = (model.k_minus_bohr_inv if is_up else -model.k_minus_bohr_inv) - model.twist_momentum_bohr_inv
  inv_2m = 0.5 / model.mass
  half_vz = 0.5 * model.displacement_field_hartree

  k_vec = np.asarray(k_bohr_inv, dtype=np.float64)
  kp = k_vec[None, :] + g_list
  diag_b = np.sum((kp - k_b[None, :]) ** 2, axis=-1) * inv_2m + half_vz
  diag_t = np.sum((kp - k_t[None, :]) ** 2, axis=-1) * inv_2m - half_vz
  h_mat[np.arange(n_pw), np.arange(n_pw)] = diag_b
  h_mat[n_pw + np.arange(n_pw), n_pw + np.arange(n_pw)] = diag_t

  # Intralayer 1st shell: g_1=(1,0), g_3=(-1,1), g_5=(0,-1).
  # Delta_{b/t}(r) = -2 V sum cos(g.r +- delta)
  #                = -V sum (e^{i(g.r +- delta)} + e^{-i(g.r +- delta)}).
  intra_shells = [(model.v_hartree, model.delta_rad, [(1, 0), (-1, 1), (0, -1)])]
  if model.v2_hartree != 0.0:
    # 2nd C3 shell: g_1+g_2=(1,1), g_3+g_4=(-2,1), g_5+g_6=(1,-2).
    intra_shells.append(
        (model.v2_hartree, model.delta2_rad, [(1, 1), (-2, 1), (1, -2)])
    )

  # Tunneling 1st shell: (0,0), g_2=(0,1), g_3=(-1,1) for up; conjugated
  # (sign-flipped G) for down because Delta_T_dn(r) = Delta_T_up*(r).
  tunnel_shells = [(model.w_hartree, [(0, 0), (0, 1), (-1, 1)])]
  if model.w2_hartree != 0.0:
    # 2nd shell: g_2+g_3=(-1,2), -g_1=(-1,0), +g_1=(1,0).
    tunnel_shells.append((model.w2_hartree, [(-1, 2), (-1, 0), (1, 0)]))

  for i, (n1, n2) in enumerate(ns_list):
    for v_amp, d_phase, dn_list in intra_shells:
      if v_amp == 0.0:
        continue
      for dn1, dn2 in dn_list:
        for sgn, ph in ((1, d_phase), (-1, -d_phase)):
          nb = (n1 + sgn * dn1, n2 + sgn * dn2)
          j = idx_map.get(nb)
          if j is not None:
            h_mat[j, i] += -v_amp * np.exp(1j * ph)
            h_mat[n_pw + j, n_pw + i] += -v_amp * np.exp(-1j * ph)
    for w_amp, dn_list in tunnel_shells:
      if w_amp == 0.0:
        continue
      t_sgn = 1 if is_up else -1
      w_eff = w_amp if is_up else np.conj(w_amp)
      for dn1, dn2 in dn_list:
        nb = (n1 + t_sgn * dn1, n2 + t_sgn * dn2)
        j = idx_map.get(nb)
        if j is not None:
          h_mat[j, n_pw + i] += w_eff
          h_mat[n_pw + i, j] += np.conj(w_eff)

  return h_mat, list(ns_list), g_list


def solve_single_particle_bands(
    model: TMDHomobilayerModel,
    kpoints_bohr_inv: np.ndarray,
    *,
    spin: str = 'up',
    pw_cutoff: int = 5,
    num_bands: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Diagonalizes the single-particle 2x2 continuum model at given k-points.

  Args:
    model: ``TMDHomobilayerModel``.
    kpoints_bohr_inv: Array of shape ``(n_k, 2)`` in ``Bohr^-1``.
    spin: ``'up'`` or ``'down'``.
    pw_cutoff: Plane-wave grid cutoff ``n1, n2 in [-pw_cutoff, pw_cutoff]``.
    num_bands: Number of lowest bands to return.

  Returns:
    ``(energies_hartree, eigvecs, g_list)`` where:
      - ``energies_hartree`` has shape ``(n_k, num_bands)`` in Hartree,
      - ``eigvecs`` has shape ``(n_k, 2, n_pw, num_bands)`` complex128 giving
        bottom (index 0) and top (index 1) plane-wave coefficients,
      - ``g_list`` has shape ``(n_pw, 2)`` in ``Bohr^-1``.
  """
  pw_cutoff = require_strict_int(pw_cutoff, 'pw_cutoff', min_value=0)
  num_bands = require_strict_int(num_bands, 'num_bands', min_value=1)
  kpts = np.asarray(kpoints_bohr_inv, dtype=np.float64)
  if kpts.ndim == 1:
    kpts = kpts[None, :]
  g1 = model.g_first_shell_bohr_inv[0]
  g2 = model.g_first_shell_bohr_inv[1]
  ns_list = [
      (n1, n2)
      for n1 in range(-pw_cutoff, pw_cutoff + 1)
      for n2 in range(-pw_cutoff, pw_cutoff + 1)
  ]
  idx_map = {n: i for i, n in enumerate(ns_list)}
  g_list = np.asarray(
      [n1 * g1 + n2 * g2 for n1, n2 in ns_list], dtype=np.float64
  )
  n_pw = len(ns_list)

  evals = np.zeros((kpts.shape[0], num_bands), dtype=np.float64)
  evecs = np.zeros((kpts.shape[0], 2, n_pw, num_bands), dtype=np.complex128)
  for idx, k in enumerate(kpts):
    h_mat, _, _ = _plane_wave_hamiltonian(
        model,
        k,
        spin=spin,
        pw_cutoff=pw_cutoff,
        ns_list=ns_list,
        idx_map=idx_map,
        g_list=g_list,
    )
    w, v = np.linalg.eigh(h_mat)
    evals[idx] = w[:num_bands]
    evecs[idx, 0] = v[:n_pw, :num_bands]
    evecs[idx, 1] = v[n_pw:, :num_bands]
  return evals, evecs, g_list


def compute_single_band_chern_number(
    model: TMDHomobilayerModel,
    *,
    spin: str = 'up',
    band_index: int = 0,
    nk: int = 12,
    pw_cutoff: int = 5,
) -> float:
  """Computes the Chern number of a single moire band via Fukui-Hatsugai-Suzuki.

  Uses the convention ``C = (i / 2 pi) int d^2k (<d_x u|d_y u> - <d_y u|d_x u>)``
  (equivalently ``A = i <u|grad u>``, ``F = grad x A``) over the positively
  oriented reciprocal primitive cell ``(g_1, g_2)``. For default tMoTe2
  parameters (Reddy et al. 2023 / Li et al. 2025), the lowest spin-up band has
  ``C_up = +1`` and spin-down has ``C_dn = -1``.
  """
  band_index = require_strict_int(band_index, 'band_index', min_value=0)
  nk = require_strict_int(nk, 'nk', min_value=2)
  pw_cutoff = require_strict_int(pw_cutoff, 'pw_cutoff', min_value=1)
  g1 = model.g_first_shell_bohr_inv[0]
  g2 = model.g_first_shell_bohr_inv[1]
  ns_list = [
      (n1, n2)
      for n1 in range(-pw_cutoff, pw_cutoff + 1)
      for n2 in range(-pw_cutoff, pw_cutoff + 1)
  ]
  idx_map = {n: i for i, n in enumerate(ns_list)}
  g_list = np.asarray(
      [n1 * g1 + n2 * g2 for n1, n2 in ns_list], dtype=np.float64
  )
  n_pw = len(ns_list)

  vecs = np.zeros((nk, nk, 2 * n_pw), dtype=np.complex128)
  for ix in range(nk):
    for iy in range(nk):
      k = (ix / nk) * g1 + (iy / nk) * g2
      h_mat, _, _ = _plane_wave_hamiltonian(
          model,
          k,
          spin=spin,
          pw_cutoff=pw_cutoff,
          ns_list=ns_list,
          idx_map=idx_map,
          g_list=g_list,
      )
      _, v = np.linalg.eigh(h_mat)
      vecs[ix, iy] = v[:, band_index]

  def _shifted_vec(ix: int, iy: int) -> np.ndarray:
    sx, ix0 = divmod(ix, nk)
    sy, iy0 = divmod(iy, nk)
    if sx == 0 and sy == 0:
      return vecs[ix0, iy0]
    v = vecs[ix0, iy0]
    out = np.zeros_like(v)
    for i, (n1, n2) in enumerate(ns_list):
      j = idx_map.get((n1 + sx, n2 + sy))
      if j is not None:
        out[i] = v[j]
        out[n_pw + i] = v[n_pw + j]
    return out

  # Account for orientation of (g1, g2).
  orient = 1.0 if (g1[0] * g2[1] - g1[1] * g2[0]) > 0.0 else -1.0
  total_flux = 0.0
  for ix in range(nk):
    for iy in range(nk):
      v00 = _shifted_vec(ix, iy)
      v10 = _shifted_vec(ix + 1, iy)
      v11 = _shifted_vec(ix + 1, iy + 1)
      v01 = _shifted_vec(ix, iy + 1)
      u1 = np.vdot(v00, v10)
      u2 = np.vdot(v10, v11)
      u3 = np.vdot(v11, v01)
      u4 = np.vdot(v01, v00)
      # With A = i <u|grad u>, <u(k)|u(k+dk)> ~ exp(-i A.dk), so the
      # counterclockwise plaquette phase equals -int F = -2 pi C. Negate to
      # obtain C = (1 / 2 pi) int F.
      total_flux += -np.angle(
          (u1 / abs(u1)) * (u2 / abs(u2)) * (u3 / abs(u3)) * (u4 / abs(u4))
      )
  return float(orient * total_flux / (2.0 * np.pi))


def make_exact_noninteracting_slater_fn(
    model: TMDHomobilayerModel,
    nspins: Tuple[int, int],
    *,
    kpoints_up: Optional[np.ndarray] = None,
    kpoints_dn: Optional[np.ndarray] = None,
    band_indices_up: Optional[Sequence[int]] = None,
    band_indices_dn: Optional[Sequence[int]] = None,
    pw_cutoff: int = 5,
) -> Tuple[Callable, float]:
  """Builds an exact continuous-spin Slater eigenstate of the non-interacting 2x2 H.

  Returns ``(signed_network, exact_energy_hartree)``, where ``signed_network``
  matches ``networks.FermiNetLike`` and satisfies the exact zero-variance
  property ``E_loc(R, S) == exact_energy_hartree`` everywhere when Coulomb
  interactions are disabled. Useful for airtight end-to-end verification of
  ``spinor_hamiltonian.local_energy`` and spinor observables.
  """
  if len(nspins) != 2:
    raise ValueError(f'nspins must be a (N_up, N_dn) pair, got {nspins!r}.')
  n_up = require_strict_int(nspins[0], 'nspins[0]', min_value=0)
  n_dn = require_strict_int(nspins[1], 'nspins[1]', min_value=0)
  pw_cutoff = require_strict_int(pw_cutoff, 'pw_cutoff', min_value=0)
  if (n_up + n_dn) == 0:
    raise ValueError(f'Invalid nspins={nspins!r}.')

  mbz_kpts = make_supercell_mbz_kpoints(
      model.primitive_lattice_bohr, model.sim_lattice_bohr
  )
  blocks_data = []
  total_energy = 0.0

  for spin_name, count, kpts_in, bands_in in (
      ('up', n_up, kpoints_up, band_indices_up),
      ('down', n_dn, kpoints_dn, band_indices_dn),
  ):
    if count == 0:
      continue
    if kpts_in is None:
      k_sel = np.asarray(
          [mbz_kpts[i % len(mbz_kpts)] for i in range(count)], dtype=np.float64
      )
    else:
      k_sel = np.asarray(kpts_in, dtype=np.float64)
      if k_sel.shape != (count, 2):
        raise ValueError(
            f'Expected {spin_name} kpoints shape ({count}, 2), got {k_sel.shape}.'
        )
    if bands_in is None:
      b_sel = [i // len(mbz_kpts) for i in range(count)]
    else:
      b_sel = [
          require_strict_int(b, f'band_indices_{spin_name}[{idx}]', min_value=0)
          for idx, b in enumerate(bands_in)
      ]
      if len(b_sel) != count:
        raise ValueError(
            f'Expected {count} band indices for {spin_name}, got {len(b_sel)}.'
        )
    max_b = max(b_sel) + 1
    evals, evecs, g_list = solve_single_particle_bands(
        model, k_sel, spin=spin_name, pw_cutoff=pw_cutoff, num_bands=max_b
    )
    # Build per-orbital wavevector table k_j + G (shape: count, n_pw, 2) and
    # coefficients c_b, c_t (shape: count, n_pw).
    kg_all = k_sel[:, None, :] + g_list[None, :, :]
    c_b = np.stack([evecs[j, 0, :, b_sel[j]] for j in range(count)], axis=0)
    c_t = np.stack([evecs[j, 1, :, b_sel[j]] for j in range(count)], axis=0)
    total_energy += float(sum(evals[j, b_sel[j]] for j in range(count)))
    blocks_data.append((count, kg_all, c_b, c_t))

  def signed_network(params, pos, spins, atoms, charges):
    del params, atoms, charges
    coords = jnp.reshape(pos, (n_up + n_dn, 2))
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
      # phase[i, j, p] = r_i . (k_j + G_p)
      phase = jnp.einsum('id,jpd->ijp', r_ch, kg)
      pw = jnp.cos(phase) + 1.0j * jnp.sin(phase)
      phi_b = jnp.einsum('ijp,jp->ij', pw, cb)
      phi_t = jnp.einsum('ijp,jp->ij', pw, ct)
      eb = jnp.cos(s_ch) + 1.0j * jnp.sin(s_ch)
      et = jnp.cos(s_ch) - 1.0j * jnp.sin(s_ch)
      mat = phi_b * eb[:, None] + phi_t * et[:, None]
      orbitals.append(mat[None, :, :])  # (1, count, count)
    return network_blocks.logdet_matmul(orbitals)

  return signed_network, total_energy
