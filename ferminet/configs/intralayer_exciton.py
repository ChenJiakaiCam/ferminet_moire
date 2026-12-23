"""Configuration presets for intralayer and two-sheet mixed-probe excitons.

Provides ready-to-run, 100% opt-in configurations built on top of the continuum
FermiNet/AGP moire architecture:

  1. ``coulomb_1e1h``:
       Isolated 1e+1h pair under bare 2D Coulomb (d = 0, kappa = 4.5, mu = 0.25).
       Analytic 2D hydrogen benchmark (E_b = 671.9 meV, r_rms = 0.583 nm).
  2. ``rk_1e1h``:
       Isolated 1e+1h pair in an hBN-encapsulated monolayer TMD under periodic
       Rytova-Keldysh (d = 0, kappa = 4.5, r_* = 4.5 nm, mu = 0.25) in a default
       ``20.0 nm x 20.0 nm`` cell matched to ``rk_trion_2e1h`` and
       ``rk_biexciton_2e2h``. Radial solver benchmark (E_b = 180.0 meV,
       r_rms = 1.451 nm).
  3. ``rk_trion_2e1h``:
       Spin-singlet negative trion X^- (2e+1h, nspins = (1, 1, 1, 0)) under
       periodic Rytova-Keldysh in a matched ``20.0 nm x 20.0 nm`` cell with
       exact electron singlet spatial exchange projection (``'e_singlet'``) by
       default. DMC benchmark (Mostaani et al., PRB 96, 075431).

       **Charged-complex binding energy under periodic electrostatics:**
       Because ``X^-`` carries net charge ``-1``, its periodic Ewald energy
       includes the single-carrier periodic Madelung energy ``E_e(L) < 0``.
       Binding energies MUST be computed in matched cells ``L`` using

           E_b^{X^-}(L) = E_X(L) + E_e(L) - E_{X^-}(L),

       via ``trion_binding_energy_mev(e_exciton_ha, e_trion_ha, cfg)``.
  4. ``rk_biexciton_2e2h``:
       Spin-singlet biexciton X_2 (2e+2h, nspins = (1, 1, 1, 1)) under
       periodic Rytova-Keldysh in a matched ``20.0 nm x 20.0 nm`` cell with
       exact electron+hole singlet spatial exchange projection (``'eh_singlet'``)
       by default. DMC benchmark (Mostaani et al., PRB 96, 075431).
  5. ``rk_wigner_polaron``:
       Intralayer exciton polaron (N_doped + 1 electrons + 1 hole) in a 2D
       electron gas / Wigner crystal under periodic Rytova-Keldysh. Defaults to
       ``n_doped_electrons = 7`` (commensurate sqrt(7) x sqrt(7) unstrained
       triangular Wigner crystal; commensurate unstrained counts on an
       equilateral triangular supercell include ``7`` and ``9``).
  6. ``rk_ct_moire``:
       Intralayer charge-transfer moire excitons (d = 0, V_e(r) != V_h(r) on
       the same monolayer under periodic Rytova-Keldysh; Naik et al., Nature
       609, 52, 2022). Uses ``phi_e = -pi/3`` (unique electron minimum at
       Wyckoff site C) and ``phi_h = +pi/3`` (unique hole minimum at Wyckoff
       site B, separated by ``a_M / sqrt(3) = 4.62 nm`` at ``a_M = 8 nm``).
       Because RK attraction (~180 meV at ``kappa = 4.5, r_* = 4.5 nm``)
       competes with the moire offset ``Delta V_e(B -> C) = 9 * v_e``, weak
       amplitudes (e.g. ``v_e_mev = 15, v_h_mev = 25``) yield a compact B-site
       exciton, ``v_e_mev ~ 20`` sits near the compact-to-CT crossover, and the
       default ``v_e_mev = 35, v_h_mev = 35`` (Wyckoff values ``[+105, +105,
       -210] meV`` for e and ``[+105, -210, +105] meV`` for h) lies squarely in
       the intralayer charge-transfer regime (``<r_eh> > 3 nm``,
       ``n_e(B)/n_e(C) < 0.01``). Sweep ``v_e_mev``, ``v_h_mev``, and ``kappa``
       to map the compact-to-CT crossover directly.
  7. ``two_sheet_mixed_probe``:
       3-species / 2-sheet mixed probe of an interlayer exciton crystal:
       (N + 1) MoSe2 electrons on sheet 0, N WSe2 holes on sheet 1 (with moire
       potential V_h), and 1 MoSe2 probe hole on sheet 0 under consistent
       two-sheet polarizable Rytova-Keldysh electrostatics (PRB 97, 195452,
       Appendix A), paired with species-specific AGP 1s residuals and
       detailed-balance multi-scale MCMC.

Centralized physical parameters live in ``cfg.system.exciton`` and are
automatically synchronized across the Hamiltonian, Jastrow, feature layer,
AGP 1s residual fit, spatial exchange projection, and MCMC radii on every
``base_config.resolve(cfg)`` call (including repeated resolves and direct
mutations to either ``cfg.system.exciton.*`` or
``cfg.system.make_local_energy_kwargs.*``), while preserving unrelated user
overrides (such as ``v_h``, ``phi_h``, ``include_capacitor``, and
``neural_init_scale``).

Usage::

    ferminet --config ferminet/configs/intralayer_exciton.py:rk_1e1h
    ferminet --config ferminet/configs/intralayer_exciton.py:two_sheet_mixed_probe
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ferminet import base_config
from ferminet.moire import ewald as moire_ewald
from ferminet.moire import exciton_reference
from ferminet.moire import geometry as moire_geometry
from ferminet.utils import system
import ml_collections
import numpy as np

BOHR_TO_NM = exciton_reference.BOHR_TO_NM
NM_TO_BOHR = 1.0 / BOHR_TO_NM
MEV_TO_HA = 1.0 / exciton_reference.HA_TO_MEV

PRESET_NAMES = (
    'coulomb_1e1h',
    'rk_1e1h',
    'rk_trion_2e1h',
    'rk_biexciton_2e2h',
    'rk_wigner_polaron',
    'rk_ct_moire',
    'two_sheet_mixed_probe',
)

_EXCITON_PARAM_KEYS = (
    'preset',
    'd_nm',
    'kappa',
    'r_star_nm',
    'r_star_other_nm',
    'mass_e',
    'mass_h',
    'mass_h_intra',
    'box_length_nm',
    'moire_period_nm',
    'supercell_matrix',
    'v_e_mev',
    'v_h_mev',
    'phi_e_deg',
    'phi_h_deg',
    'spin_polarized',
    'n_interlayer_pairs',
    'n_doped_electrons',
    'use_agp',
    'use_agp_residual',
    'n_gaussians',
    'enforce_singlet_symmetry',
    'rk_ewald_gmax',
)

_AUTO_MCMC_KEYS = (
    'move_width',
    'rel_move_prob',
    'com_move_prob',
    'unpaired_move_prob',
    'rel_move_width',
    'com_move_width',
    'unpaired_move_width',
)


@contextlib.contextmanager
def _mutable_cfg(cfg: ml_collections.ConfigDict):
  """Temporarily unlocks and disables type-checking on a ConfigDict."""
  was_locked = bool(getattr(cfg, 'is_locked', False))
  if was_locked:
    cfg.unlock()
  try:
    with cfg.ignore_type():
      yield cfg
  finally:
    if was_locked:
      cfg.lock()


def _strip_fit_entry(fit: dict) -> dict:
  """Extracts plain ConfigDict-safe Gaussian mixture keys."""
  return {
      'weights': tuple(float(w) for w in fit['weights']),
      'inv_2sigma2': tuple(float(a) for a in fit['inv_2sigma2']),
  }


def _make_square_lattice_bohr(length_nm: float) -> np.ndarray:
  length_bohr = float(length_nm) * NM_TO_BOHR
  return np.array([[length_bohr, 0.0], [0.0, length_bohr]], dtype=np.float64)


def _norm_opt_float(val: Any) -> Optional[float]:
  return None if val is None else float(val)


def _norm_supercell_matrix(
    val: Any,
) -> Optional[Tuple[Tuple[int, ...], ...]]:
  if val is None:
    return None
  arr = np.asarray(val, dtype=object)
  if arr.shape != (2, 2):
    raise ValueError(
        f'supercell_matrix must have shape (2, 2), got shape {arr.shape}.'
    )
  for x in arr.flat:
    if (
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (int, float, np.integer, np.floating))
        or not np.isfinite(x)
        or int(x) != x
    ):
      raise ValueError(f'supercell_matrix must have integer entries, got {x!r}.')
  return tuple(tuple(int(x) for x in row) for row in arr)


_MAPPING_TYPES = (Mapping, ml_collections.ConfigDict)


def _values_equal(a: Any, b: Any) -> bool:
  """Type-safe equality check with float tolerance for config snapshots."""
  if a is None or b is None:
    return a is None and b is None
  if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
    return (
        isinstance(a, (bool, np.bool_))
        and isinstance(b, (bool, np.bool_))
        and bool(a) == bool(b)
    )
  if isinstance(a, (int, float, np.number)) and isinstance(
      b, (int, float, np.number)
  ):
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-15)
  if isinstance(a, str) or isinstance(b, str):
    return (
        isinstance(a, str)
        and isinstance(b, str)
        and a.strip().lower() == b.strip().lower()
    )
  if isinstance(a, _MAPPING_TYPES) or isinstance(b, _MAPPING_TYPES):
    if not (isinstance(a, _MAPPING_TYPES) and isinstance(b, _MAPPING_TYPES)):
      return False
    if set(a.keys()) != set(b.keys()):
      return False
    return all(_values_equal(a[k], b[k]) for k in a)
  if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
    try:
      arr_a = np.asarray(a, dtype=np.float64)
      arr_b = np.asarray(b, dtype=np.float64)
      return arr_a.shape == arr_b.shape and bool(
          np.allclose(arr_a, arr_b, rtol=1e-12, atol=1e-15)
      )
    except (TypeError, ValueError):
      return False
  if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
    return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
  return a == b


def _to_snapshot_value(val: Any) -> Any:
  """Converts a value into an immutable, ConfigDict/JSON-safe snapshot copy."""
  if val is None or isinstance(val, (bool, int, float, str)):
    return val
  if isinstance(val, np.bool_):
    return bool(val)
  if isinstance(val, np.integer):
    return int(val)
  if isinstance(val, np.floating):
    return float(val)
  if isinstance(val, np.ndarray):
    return _to_snapshot_value(val.tolist())
  if isinstance(val, _MAPPING_TYPES):
    return {k: _to_snapshot_value(v) for k, v in val.items()}
  if isinstance(val, (list, tuple)):
    return tuple(_to_snapshot_value(v) for v in val)
  return val


def _merge_preserving_overrides(
    current_map: Optional[Mapping[str, Any]],
    prev_auto_map: Optional[Mapping[str, Any]],
    new_auto_map: Mapping[str, Any],
    *,
    force_replace: bool = False,
    synced_keys: Sequence[str] = (),
) -> Dict[str, Any]:
  """3-way merges auto-generated kwargs while preserving explicit user edits."""
  if force_replace or current_map is None or prev_auto_map is None:
    return dict(new_auto_map)
  synced_set = set(synced_keys)
  merged: Dict[str, Any] = {}
  for k, new_val in new_auto_map.items():
    if (
        k not in synced_set
        and k in current_map
        and k in prev_auto_map
        and not _values_equal(current_map[k], prev_auto_map[k])
    ):
      merged[k] = current_map[k]
    else:
      merged[k] = new_val
  for k, cur_val in current_map.items():
    if k not in merged and k not in prev_auto_map:
      merged[k] = cur_val
  return merged


def _normalize_exciton_params(ex: ml_collections.ConfigDict) -> Dict[str, Any]:
  """Extracts and normalizes the core physical parameters from cfg.system.exciton."""
  preset_key = str(ex['preset']).strip().lower()
  if preset_key not in PRESET_NAMES:
    raise ValueError(
        f'Unknown preset {ex["preset"]!r}. Expected one of {PRESET_NAMES}.'
    )
  return {
      'preset': preset_key,
      'd_nm': _norm_opt_float(ex['d_nm']),
      'kappa': float(ex['kappa']),
      'r_star_nm': float(ex['r_star_nm']),
      'r_star_other_nm': _norm_opt_float(ex['r_star_other_nm']),
      'mass_e': float(ex['mass_e']),
      'mass_h': float(ex['mass_h']),
      'mass_h_intra': _norm_opt_float(ex['mass_h_intra']),
      'box_length_nm': _norm_opt_float(ex['box_length_nm']),
      'moire_period_nm': float(ex['moire_period_nm']),
      'supercell_matrix': _norm_supercell_matrix(ex['supercell_matrix']),
      'v_e_mev': _norm_opt_float(ex.get('v_e_mev', None)),
      'v_h_mev': _norm_opt_float(ex.get('v_h_mev', None)),
      'phi_e_deg': _norm_opt_float(ex.get('phi_e_deg', None)),
      'phi_h_deg': _norm_opt_float(ex.get('phi_h_deg', None)),
      'spin_polarized': bool(ex['spin_polarized']),
      'n_interlayer_pairs': moire_geometry.validate_nonnegative_int(
          ex['n_interlayer_pairs'], 'n_interlayer_pairs'
      ),
      'n_doped_electrons': moire_geometry.validate_nonnegative_int(
          ex['n_doped_electrons'], 'n_doped_electrons'
      ),
      'use_agp': bool(ex['use_agp']),
      'use_agp_residual': bool(ex['use_agp_residual']),
      'n_gaussians': moire_geometry.validate_nonnegative_int(
          ex['n_gaussians'], 'n_gaussians'
      ),
      'enforce_singlet_symmetry': bool(ex['enforce_singlet_symmetry']),
      'rk_ewald_gmax': moire_geometry.validate_nonnegative_int(
          ex['rk_ewald_gmax'], 'rk_ewald_gmax'
      ),
  }


def trion_binding_energy_mev(
    e_exciton_ha: float,
    e_trion_ha: float,
    cfg: ml_collections.ConfigDict,
    *,
    layer: int = 0,
    charge: float = -1.0,
) -> float:
  r"""Computes the matched-cell trion binding energy ``E_b^{X^-}(L)`` in meV.

  For charged complexes such as the negative trion :math:`X^-` (or positive
  trion :math:`X^+`) under periodic 2D electrostatics with a neutralizing
  background, the total periodic energy includes the single-carrier periodic
  Madelung shift :math:`E_e(L) < 0`. Binding energy MUST therefore include the
  matched-cell single-carrier Madelung energy:

  .. math::
      E_b^{X^-}(L) = E_X(L) + E_e(L) - E_{X^-}(L),

  with :math:`E_X(L)`, :math:`E_e(L)`, and :math:`E_{X^-}(L)` evaluated in the
  same simulation cell ``cfg.system.lattice`` using identical dielectric and
  Rytova-Keldysh parameters.

  Args:
    e_exciton_ha: Periodic neutral exciton energy :math:`E_X(L)` in Hartree.
    e_trion_ha: Periodic charged trion energy :math:`E_{X^\pm}(L)` in Hartree.
    cfg: Preset or resolved ``ConfigDict`` providing ``cfg.system.lattice`` and
      ``cfg.system.make_local_energy_kwargs``.
    layer: Sheet index in ``{0, 1}`` occupied by the excess carrier (default
      ``0``).
    charge: Excess carrier charge (default ``-1.0`` for :math:`X^-`; ``+1.0``
      for :math:`X^+` gives the same Madelung energy).

  Returns:
    Matched-cell trion binding energy :math:`E_b^{X^\pm}(L)` in meV (positive
    for a bound trion).
  """
  le_kw = cfg.system.get('make_local_energy_kwargs', {})
  lattice = le_kw.get('lattice', cfg.system.get('lattice', None))
  if lattice is None:
    raise ValueError(
        'cfg must provide a 2D periodic lattice in cfg.system.lattice or '
        'cfg.system.make_local_energy_kwargs["lattice"].'
    )
  kappa = float(le_kw.get('dielectric_constant', 1.0))
  d_bohr = float(le_kw.get('interlayer_distance', 0.0))

  screening_length = 0.0
  screening_lengths = None
  if le_kw.get('screening_lengths', None) is not None:
    screening_lengths = tuple(float(x) for x in le_kw['screening_lengths'])
  elif le_kw.get('r_stars', None) is not None:
    screening_lengths = tuple(float(x) / kappa for x in le_kw['r_stars'])
  elif le_kw.get('r_star', None) is not None:
    # Match hamiltonian._resolve_interaction_config. Its scalar default of
    # zero is compatible with r_star and does not disable RK screening.
    raw_sl = le_kw.get('screening_length', None)
    if raw_sl is not None and float(raw_sl) != 0.0:
      raise ValueError('Choose either screening_length or r_star.')
    screening_length = float(le_kw['r_star']) / kappa
  elif le_kw.get('screening_length', None) is not None:
    screening_length = float(le_kw['screening_length'])

  ewald_gmax = int(le_kw.get('rk_ewald_gmax', le_kw.get('ewald_gmax', 20)))
  rc_fraction = float(le_kw.get('rk_rc_fraction', 0.45))

  e_single_ha = moire_ewald.single_carrier_madelung_energy(
      lattice=lattice,
      dielectric_constant=kappa,
      screening_length=screening_length,
      screening_lengths=screening_lengths,
      interlayer_distance=d_bohr,
      layer=layer,
      ewald_gmax=ewald_gmax,
      rc_fraction=rc_fraction,
      charge=charge,
  )
  return float(
      (float(e_exciton_ha) + e_single_ha - float(e_trion_ha))
      * exciton_reference.HA_TO_MEV
  )


def _apply_exciton_physics(
    cfg: ml_collections.ConfigDict,
    *,
    is_initial_build: bool = False,
    prev_snapshot: Optional[Dict[str, Any]] = None,
) -> ml_collections.ConfigDict:
  """Populates all physics-dependent fields from ``cfg.system.exciton``."""
  ex = cfg.system.exciton
  params = _normalize_exciton_params(ex)

  preset_key = params['preset']
  d_nm = params['d_nm']
  kappa = params['kappa']
  r_star_nm = params['r_star_nm']
  r_star_other_nm = params['r_star_other_nm']
  mass_e = params['mass_e']
  mass_h = params['mass_h']
  mass_h_intra = params['mass_h_intra']
  box_length_nm = params['box_length_nm']
  moire_period_nm = params['moire_period_nm']
  supercell_matrix = params['supercell_matrix']
  v_e_mev = params['v_e_mev']
  v_h_mev = params['v_h_mev']
  phi_e_deg = params['phi_e_deg']
  phi_h_deg = params['phi_h_deg']
  spin_polarized = params['spin_polarized']
  n_interlayer_pairs = params['n_interlayer_pairs']
  n_doped_electrons = params['n_doped_electrons']
  use_agp = params['use_agp']
  use_agp_residual = params['use_agp_residual']
  n_gaussians = params['n_gaussians']
  enforce_singlet_symmetry = params['enforce_singlet_symmetry']
  rk_ewald_gmax = params['rk_ewald_gmax']

  for name in ('kappa', 'mass_e', 'mass_h', 'mass_h_intra', 'box_length_nm',
               'moire_period_nm'):
    val = params[name]
    if val is not None and (not math.isfinite(val) or val <= 0):
      raise ValueError(f'{name} must be finite and positive, got {val!r}.')
  if rk_ewald_gmax < 1:
    raise ValueError('rk_ewald_gmax must be positive.')
  mu_eh = mass_e * mass_h / (mass_e + mass_h)
  r0_nm = r_star_nm / kappa
  r0_bohr = r0_nm * NM_TO_BOHR
  r_star_bohr = r_star_nm * NM_TO_BOHR

  if preset_key != 'two_sheet_mixed_probe' and d_nm is not None and d_nm != 0.0:
    raise ValueError(
        f'Intralayer preset {preset_key!r} requires d_nm == 0.0 (or None), '
        f'got d_nm={d_nm}.'
    )
  if preset_key not in ('rk_ct_moire', 'two_sheet_mixed_probe') and any(
      v is not None for v in (v_e_mev, v_h_mev, phi_e_deg, phi_h_deg)
  ):
    raise ValueError(
        f'Moire potential overrides (v_e_mev, v_h_mev, phi_e_deg, phi_h_deg) '
        f'are only supported for moire presets, not {preset_key!r}.'
    )

  built_d_bohr = 0.0
  built_mass_q3: Optional[float] = None
  built_r_star_bohr: Optional[float] = None
  built_r_stars_bohr: Optional[Tuple[float, float]] = None
  built_rk_ewald_gmax: Optional[int] = None
  spatial_exch_mode: Optional[str] = None
  agp_residual: Optional[Dict[str, Any]] = None
  pair_select_radius = 0.0
  pair_select_radii: Optional[Tuple[float, ...]] = None

  if preset_key == 'coulomb_1e1h':
    length_nm = 12.0 if box_length_nm is None else box_length_nm
    sim_lat = _make_square_lattice_bohr(length_nm)
    nspins = (1, 1)
    a_b_bohr = kappa / mu_eh

    is_intralayer = True
    le_kwargs = {
        'lattice': sim_lat,
        'mass_e': mass_e,
        'mass_h': mass_h,
        'interlayer_distance': 0.0,
        'dielectric_constant': kappa,
        'intralayer': True,
        'interaction_type': 'coulomb',
        'ewald_gmax': 40,
        'nlatvec': 1,
        'include_capacitor': False,
    }
    jastrow_name = 'bilayer'
    jastrow_kwargs = {
        'mass_e': mass_e,
        'mass_h': mass_h,
        'dielectric_constant': kappa,
        'interlayer_distance': 0.0,
    }
    fl_kwargs = {
        'lattice': sim_lat,
        'primitive_lattice': sim_lat,
        'include_r_ae': False,
        'interlayer_distance': 0.0,
        'distance_scale': float(a_b_bohr),
        # Keep non-zero smoothing tiny relative to a_B^* to prevent sqrt(0) NaNs
        # while the bilayer Jastrow carries the exact 2D Kato cusp.
        'smooth_coplanar_r_ee': 1.0e-3 * float(a_b_bohr),
    }
    if use_agp and use_agp_residual:
      ref_model = exciton_reference.ExcitonModel(
          name='coulomb_1e1h',
          kernel='coulomb',
          d_nm=0.0,
          kappa=kappa,
          r_star_nm=0.0,
          mu=mu_eh,
      )
      fit = exciton_reference.fit_stripped_1s_gaussians(
          ref_model, jastrow_type='bilayer', n_gaussians=n_gaussians
      )
      agp_residual = {
          'pair_gaussians': {'default': _strip_fit_entry(fit)},
          'init_amp': 1.0,
          'offdiag_spin_amp': 1.0,
          'neural_init_scale': 0.05,
          'trainable_amp': True,
          'trainable_widths': False,
      }
    auto_mcmc = {
        'move_width': 0.25 * a_b_bohr,
        'rel_move_prob': 0.40,
        'com_move_prob': 0.35,
        'unpaired_move_prob': 0.0,
        'rel_move_width': 0.35 * a_b_bohr,
        'com_move_width': 2.0 * a_b_bohr,
        'unpaired_move_width': 1.0 * a_b_bohr,
    }
    pair_select_radius = 2.5 * a_b_bohr
    particle_masses: Tuple[float, ...] = (mass_e, mass_h)

  elif preset_key in ('rk_1e1h', 'rk_trion_2e1h', 'rk_biexciton_2e2h'):
    # Use a matched 20.0 nm x 20.0 nm cell across rk_1e1h, rk_trion_2e1h, and
    # rk_biexciton_2e2h so E_X(L), E_e(L), E_{X^-}(L), and E_{X_2}(L) are
    # evaluated in identical cells. For the charged trion X^-, binding energy
    # MUST include the matched-cell single-carrier Madelung energy:
    #   E_b^{X^-}(L) = E_X(L) + E_e(L) - E_{X^-}(L)
    # (see trion_binding_energy_mev).
    length_nm = 20.0 if box_length_nm is None else box_length_nm
    sim_lat = _make_square_lattice_bohr(length_nm)
    if preset_key == 'rk_1e1h':
      nspins = (1, 1)
      rel_p, com_p, unp_p = 0.40, 0.35, 0.0
      spatial_exch_mode = None
    elif preset_key == 'rk_trion_2e1h':
      nspins = (1, 1, 1, 0)
      rel_p, com_p, unp_p = 0.25, 0.25, 0.30
      spatial_exch_mode = 'e_singlet' if enforce_singlet_symmetry else None
    else:
      nspins = (1, 1, 1, 1)
      rel_p, com_p, unp_p = 0.30, 0.30, 0.15
      spatial_exch_mode = 'eh_singlet' if enforce_singlet_symmetry else None

    is_intralayer = True
    built_r_star_bohr = float(r_star_bohr)
    built_rk_ewald_gmax = int(rk_ewald_gmax)
    le_kwargs = {
        'lattice': sim_lat,
        'mass_e': mass_e,
        'mass_h': mass_h,
        'interlayer_distance': 0.0,
        'dielectric_constant': kappa,
        'intralayer': True,
        'interaction_type': 'rytova_keldysh',
        'r_star': float(r_star_bohr),
        'rk_ewald_gmax': rk_ewald_gmax,
        'rk_rc_fraction': 0.45,
        'include_capacitor': False,
    }
    jastrow_name = 'rytova_keldysh'
    jastrow_kwargs = {
        'mass_e': mass_e,
        'mass_h': mass_h,
        'charges': (-1.0, 1.0),
        'layers': (0, 0),
        'dielectric_constant': kappa,
        'screening_length': float(r0_bohr),
        'include_eh_coalescence': True,
    }
    fl_kwargs = {
        'lattice': sim_lat,
        'primitive_lattice': sim_lat,
        'include_r_ae': False,
        'interlayer_distance': 0.0,
        'distance_scale': float(r0_bohr),
        'smooth_coplanar_r_ee': 0.05 * float(r0_bohr),
    }
    if use_agp and use_agp_residual:
      ref_model = exciton_reference.ExcitonModel(
          name=preset_key,
          kernel='rk',
          d_nm=0.0,
          kappa=kappa,
          r_star_nm=r_star_nm,
          mu=mu_eh,
      )
      fit = exciton_reference.fit_stripped_1s_gaussians(
          ref_model, jastrow_type='rytova_keldysh', n_gaussians=n_gaussians
      )
      agp_residual = {
          'pair_gaussians': {'default': _strip_fit_entry(fit)},
          'init_amp': 1.0,
          'offdiag_spin_amp': 1.0,
          'neural_init_scale': 0.05,
          'trainable_amp': True,
          'trainable_widths': False,
      }
    auto_mcmc = {
        'move_width': 0.4 * NM_TO_BOHR,
        'rel_move_prob': rel_p,
        'com_move_prob': com_p,
        'unpaired_move_prob': unp_p,
        'rel_move_width': 0.4 * NM_TO_BOHR,
        'com_move_width': 3.0 * NM_TO_BOHR,
        'unpaired_move_width': 2.0 * NM_TO_BOHR,
    }
    pair_select_radius = max(2.5 * r0_bohr, 2.0 * NM_TO_BOHR)
    particle_masses = (mass_e, mass_h)

  elif preset_key == 'rk_wigner_polaron':
    n_doped = int(n_doped_electrons)
    if n_doped < 1:
      raise ValueError(f'n_doped_electrons must be >= 1, got {n_doped}.')
    if spin_polarized:
      nspins = (n_doped + 1, 1)
    else:
      n_e_tot = n_doped + 1
      n_eu = (n_e_tot + 1) // 2
      n_ed = n_e_tot - n_eu
      nspins = (n_eu, n_ed, 1, 0)
    # Default triangular cell at dilute Wigner density ~ 2e11 cm^-2
    # (area per doped electron ~ 500 nm^2 => a_cell ~ sqrt(2 / sqrt(3) * A)).
    # Commensurate unstrained triangular Wigner crystal counts include 7
    # (sqrt(7) x sqrt(7), default) and 9 (3 x 3).
    if box_length_nm is None:
      area_nm2 = 500.0 * float(n_doped)
      side_nm = math.sqrt(2.0 * area_nm2 / math.sqrt(3.0))
      sim_lat = moire_geometry.triangular_lattice(side_nm * NM_TO_BOHR)
    else:
      sim_lat = moire_geometry.triangular_lattice(box_length_nm * NM_TO_BOHR)
    carrier_spacing_bohr = math.sqrt(
        float(moire_geometry.cell_area(sim_lat)) / float(n_doped)
    )

    is_intralayer = True
    built_r_star_bohr = float(r_star_bohr)
    built_rk_ewald_gmax = int(rk_ewald_gmax)
    le_kwargs = {
        'lattice': sim_lat,
        'mass_e': mass_e,
        'mass_h': mass_h,
        'interlayer_distance': 0.0,
        'dielectric_constant': kappa,
        'intralayer': True,
        'interaction_type': 'rytova_keldysh',
        'r_star': float(r_star_bohr),
        'rk_ewald_gmax': rk_ewald_gmax,
        'rk_rc_fraction': 0.45,
        'include_capacitor': False,
    }
    jastrow_name = 'rytova_keldysh'
    jastrow_kwargs = {
        'mass_e': mass_e,
        'mass_h': mass_h,
        'charges': (-1.0, 1.0),
        'layers': (0, 0),
        'dielectric_constant': kappa,
        'screening_length': float(r0_bohr),
        'include_eh_coalescence': True,
    }
    fl_kwargs = {
        'lattice': sim_lat,
        'primitive_lattice': sim_lat,
        'include_r_ae': False,
        'interlayer_distance': 0.0,
        'distance_scale': float(carrier_spacing_bohr),
        'smooth_coplanar_r_ee': 0.05 * float(r0_bohr),
    }
    if use_agp and use_agp_residual:
      ref_model = exciton_reference.ExcitonModel(
          name='rk_wigner_polaron',
          kernel='rk',
          d_nm=0.0,
          kappa=kappa,
          r_star_nm=r_star_nm,
          mu=mu_eh,
      )
      fit = exciton_reference.fit_stripped_1s_gaussians(
          ref_model, jastrow_type='rytova_keldysh', n_gaussians=n_gaussians
      )
      agp_residual = {
          'pair_gaussians': {'default': _strip_fit_entry(fit)},
          'init_amp': 1.0,
          'offdiag_spin_amp': 1.0,
          'neural_init_scale': 0.05,
          'trainable_amp': True,
          'trainable_widths': False,
      }
    auto_mcmc = {
        'move_width': 0.4 * NM_TO_BOHR,
        'rel_move_prob': 0.25,
        'com_move_prob': 0.25,
        'unpaired_move_prob': 0.30,
        'rel_move_width': 0.4 * NM_TO_BOHR,
        'com_move_width': 3.0 * NM_TO_BOHR,
        'unpaired_move_width': 0.35 * carrier_spacing_bohr,
    }
    pair_select_radius = max(2.5 * r0_bohr, 2.5 * NM_TO_BOHR)
    particle_masses = (mass_e, mass_h)

  elif preset_key == 'rk_ct_moire':
    a_m_bohr = moire_period_nm * NM_TO_BOHR
    prim_lat = moire_geometry.triangular_lattice(a_m_bohr)
    sc_mat = (
        np.array([[2, 0], [0, 2]], dtype=int)
        if supercell_matrix is None
        else np.asarray(supercell_matrix, dtype=int)
    )
    sim_lat = moire_geometry.supercell_lattice(prim_lat, sc_mat)
    n_sites = int(round(abs(np.linalg.det(sc_mat))))
    n_pairs = int(n_interlayer_pairs)
    if n_pairs < 1:
      raise ValueError(
          f'n_interlayer_pairs must be >= 1 for rk_ct_moire, got {n_pairs}.'
      )
    if n_pairs > n_sites:
      raise ValueError(
          f'Requested {n_interlayer_pairs} exciton pairs exceeds the '
          f'{n_sites} moire sites in supercell_matrix={sc_mat.tolist()}. '
          'Enlarge supercell_matrix or reduce n_interlayer_pairs.'
      )
    nspins = (
        (n_pairs, n_pairs)
        if spin_polarized
        else (
            (n_pairs + 1) // 2,
            n_pairs // 2,
            (n_pairs + 1) // 2,
            n_pairs // 2,
        )
    )
    # Distinct intralayer e and h moire phases separate electron and hole minima
    # onto unique non-overlapping Wyckoff sites (C vs B, separated by
    # a_M / sqrt(3) = 4.62 nm at a_M = 8 nm) within the same monolayer:
    #   - Default V_e = 35 meV, phi_e = -60 deg: (A, B, C) = (+105, +105, -210) meV
    #   - Default V_h = 35 meV, phi_h = +60 deg: (A, B, C) = (+105, -210, +105) meV
    # At kappa = 4.5, r_* = 4.5 nm, m_e = m_h = 0.5, exact 4D two-particle
    # diagonalization places the compact-to-CT crossover near v_e_mev ~ 20 meV:
    #   - v_e_mev = 15, v_h_mev = 25 -> compact B-site exciton (<r> ~ 1.3-1.4 nm)
    #   - v_e_mev = 20, v_h_mev = 25 -> hybridized crossover
    #   - v_e_mev = 35, v_h_mev = 35 -> true charge-transfer exciton (<r> ~ 3.1-3.3 nm,
    #     n_e(B)/n_e(C) < 0.01).
    v_e_val_mev = 35.0 if v_e_mev is None else float(v_e_mev)
    v_h_val_mev = 35.0 if v_h_mev is None else float(v_h_mev)
    phi_e_val_deg = -60.0 if phi_e_deg is None else float(phi_e_deg)
    phi_h_val_deg = 60.0 if phi_h_deg is None else float(phi_h_deg)
    v_e_ha = v_e_val_mev * MEV_TO_HA
    v_h_ha = v_h_val_mev * MEV_TO_HA
    phi_e_rad = math.radians(phi_e_val_deg)
    phi_h_rad = math.radians(phi_h_val_deg)

    is_intralayer = True
    built_r_star_bohr = float(r_star_bohr)
    built_rk_ewald_gmax = int(rk_ewald_gmax)
    le_kwargs = {
        'lattice': sim_lat,
        'moire_lattice': prim_lat,
        'mass_e': mass_e,
        'mass_h': mass_h,
        'interlayer_distance': 0.0,
        'dielectric_constant': kappa,
        'v_e': float(v_e_ha),
        'v_h': float(v_h_ha),
        'phi_e': float(phi_e_rad),
        'phi_h': float(phi_h_rad),
        'intralayer': True,
        'interaction_type': 'rytova_keldysh',
        'r_star': float(r_star_bohr),
        'rk_ewald_gmax': rk_ewald_gmax,
        'rk_rc_fraction': 0.45,
        'include_capacitor': False,
    }
    jastrow_name = 'rytova_keldysh'
    jastrow_kwargs = {
        'mass_e': mass_e,
        'mass_h': mass_h,
        'charges': (-1.0, 1.0),
        'layers': (0, 0),
        'dielectric_constant': kappa,
        'screening_length': float(r0_bohr),
        'include_eh_coalescence': True,
    }
    fl_kwargs = {
        'lattice': sim_lat,
        'primitive_lattice': prim_lat,
        'include_r_ae': False,
        'interlayer_distance': 0.0,
        'distance_scale': float(a_m_bohr),
        'smooth_coplanar_r_ee': 0.05 * float(r0_bohr),
    }
    if use_agp and use_agp_residual:
      ref_model = exciton_reference.ExcitonModel(
          name='rk_ct_moire',
          kernel='rk',
          d_nm=0.0,
          kappa=kappa,
          r_star_nm=r_star_nm,
          mu=mu_eh,
      )
      fit = exciton_reference.fit_stripped_1s_gaussians(
          ref_model, jastrow_type='rytova_keldysh', n_gaussians=n_gaussians
      )
      agp_residual = {
          'pair_gaussians': {'default': _strip_fit_entry(fit)},
          'init_amp': 1.0,
          'offdiag_spin_amp': 1.0,
          'neural_init_scale': 0.05,
          'trainable_amp': True,
          'trainable_widths': False,
      }
    auto_mcmc = {
        'move_width': 0.4 * NM_TO_BOHR,
        'rel_move_prob': 0.30,
        'com_move_prob': 0.35,
        'unpaired_move_prob': 0.15,
        'rel_move_width': 0.45 * NM_TO_BOHR,
        'com_move_width': 0.5 * a_m_bohr,
        'unpaired_move_width': 0.3 * a_m_bohr,
    }
    pair_select_radius = max(2.5 * r0_bohr, 0.65 * a_m_bohr)
    particle_masses = (mass_e, mass_h)

  else:
    # Preset 7: two_sheet_mixed_probe
    # (N + 1) MoSe2 electrons on sheet 0, N WSe2 holes on sheet 1 (with moire
    # potential V_h), and 1 MoSe2 probe hole on sheet 0.
    n_host = int(n_interlayer_pairs)
    if n_host < 1:
      raise ValueError(
          f'n_interlayer_pairs must be >= 1 for two_sheet_mixed_probe, got '
          f'{n_host}.'
      )
    d_val_nm = 0.65 if d_nm is None else float(d_nm)
    if d_val_nm <= 0.0:
      raise ValueError(
          f'two_sheet_mixed_probe requires d_nm > 0, got {d_val_nm}.'
      )
    params['d_nm'] = d_val_nm
    d_bohr = d_val_nm * NM_TO_BOHR
    built_d_bohr = float(d_bohr)

    r_star_1_nm = r_star_nm if r_star_other_nm is None else r_star_other_nm
    r0_0_bohr = r_star_nm / kappa * NM_TO_BOHR
    r0_1_bohr = r_star_1_nm / kappa * NM_TO_BOHR
    m_h_inter = mass_h
    m_h_intra = mass_h if mass_h_intra is None else mass_h_intra
    built_mass_q3 = float(m_h_intra)
    built_r_stars_bohr = (
        float(r_star_nm * NM_TO_BOHR),
        float(r_star_1_nm * NM_TO_BOHR),
    )
    built_rk_ewald_gmax = int(rk_ewald_gmax)
    mu_inter = mass_e * m_h_inter / (mass_e + m_h_inter)
    mu_intra = mass_e * m_h_intra / (mass_e + m_h_intra)

    a_m_bohr = moire_period_nm * NM_TO_BOHR
    prim_lat = moire_geometry.triangular_lattice(a_m_bohr)
    sc_mat = (
        np.array([[2, 2], [-2, 4]], dtype=int)  # C6-symmetric 12-site cell
        if supercell_matrix is None
        else np.asarray(supercell_matrix, dtype=int)
    )
    sim_lat = moire_geometry.supercell_lattice(prim_lat, sc_mat)

    if spin_polarized:
      nspins = (n_host + 1, n_host, 1)
      ch_layers = (0, 1, 0)
      ch_masses: Tuple[float, ...] = (mass_e, m_h_inter, m_h_intra)
    else:
      n_e_tot = n_host + 1
      n_eu = (n_e_tot + 1) // 2
      n_ed = n_e_tot - n_eu
      n_h2u = (n_host + 1) // 2
      n_h2d = n_host - n_h2u
      # Place the single intralayer probe hole in the minority hole-spin
      # channel so total spin-up/spin-down holes match (n_eu, n_ed). For
      # n_host=1 this gives (1, 1, 1, 0, 0, 1), whose 2x2 AGP determinant is
      # symmetric (+1) under e_up <-> e_down rather than antisymmetric (-1),
      # avoiding exact cancellation under spatial_exchange_symmetrize='e_singlet'.
      if n_h2u > n_h2d:
        n_h3u, n_h3d = 0, 1
      else:
        n_h3u, n_h3d = 1, 0
      nspins = (n_eu, n_ed, n_h2u, n_h2d, n_h3u, n_h3d)
      ch_layers = (0, 0, 1, 1, 0, 0)
      ch_masses = (
          mass_e,
          mass_e,
          m_h_inter,
          m_h_inter,
          m_h_intra,
          m_h_intra,
      )
      if n_host == 1 and enforce_singlet_symmetry:
        spatial_exch_mode = 'e_singlet'

    # Representative WS2/WSe2 hole moire potential (~15 meV 1st shell) while
    # MoSe2 electrons and the MoSe2 probe hole experience no moire potential.
    v_e_moire_ha = (0.0 if v_e_mev is None else float(v_e_mev)) * MEV_TO_HA
    v_h_moire_ha = (15.0 if v_h_mev is None else float(v_h_mev)) * MEV_TO_HA
    phi_e_moire_rad = math.radians(0.0 if phi_e_deg is None else float(phi_e_deg))
    phi_h_moire_rad = math.radians(45.0 if phi_h_deg is None else float(phi_h_deg))

    is_intralayer = False
    le_kwargs = {
        'lattice': sim_lat,
        'moire_lattice': prim_lat,
        'mass_e': mass_e,
        'mass_h': m_h_inter,
        'mass_q3': m_h_intra,
        'interlayer_distance': float(d_bohr),
        'dielectric_constant': kappa,
        'v_e': float(v_e_moire_ha),
        'v_h': float(v_h_moire_ha),
        'v_q3': 0.0,
        'phi_e': float(phi_e_moire_rad),
        'phi_h': float(phi_h_moire_rad),
        'phi_q3': 0.0,
        'interaction_type': 'two_sheet_rk',
        'r_stars': built_r_stars_bohr,
        'rk_ewald_gmax': rk_ewald_gmax,
        'rk_rc_fraction': 0.45,
        'block_charges': (-1.0, 1.0, 1.0),
        'block_layers': (0, 1, 0),
        'include_capacitor': True,
    }
    jastrow_name = 'rytova_keldysh'
    jastrow_kwargs = {
        'masses': (mass_e, m_h_inter, m_h_intra),
        'charges': (-1.0, 1.0, 1.0),
        'layers': (0, 1, 0),
        'dielectric_constant': kappa,
        'screening_lengths': (float(r0_0_bohr), float(r0_1_bohr)),
        'include_eh_coalescence': True,
    }
    fl_kwargs = {
        'lattice': sim_lat,
        'primitive_lattice': prim_lat,
        'include_r_ae': False,
        'interlayer_distance': float(d_bohr),
        'distance_scale': float(a_m_bohr),
        'channel_layers': ch_layers,
        'smooth_coplanar_r_ee': 0.05 * min(float(r0_0_bohr), float(r0_1_bohr)),
    }
    if use_agp and use_agp_residual:
      inter_model = exciton_reference.ExcitonModel(
          name='two_sheet_inter',
          kernel='two_sheet_inter',
          d_nm=float(d_val_nm),
          kappa=kappa,
          r_star_nm=r_star_nm,
          r_star_other_nm=r_star_1_nm,
          mu=mu_inter,
      )
      intra_model = exciton_reference.ExcitonModel(
          name='two_sheet_intra',
          kernel='two_sheet_intra',
          d_nm=float(d_val_nm),
          kappa=kappa,
          r_star_nm=r_star_nm,
          r_star_other_nm=r_star_1_nm,
          mu=mu_intra,
      )
      fit_inter = _strip_fit_entry(
          exciton_reference.fit_stripped_1s_gaussians(
              inter_model, jastrow_type='rytova_keldysh', n_gaussians=n_gaussians
          )
      )
      r0_ref_bohr = 0.5 * (float(r0_0_bohr) + float(r0_1_bohr))
      fit_intra = _strip_fit_entry(
          exciton_reference.fit_stripped_1s_gaussians(
              intra_model,
              jastrow_type='rytova_keldysh',
              jastrow_gamma=1.0 / (r0_ref_bohr * r0_ref_bohr),
              n_gaussians=n_gaussians,
          )
      )
      if spin_polarized:
        pair_gaussians = {'0_1': fit_inter, '0_2': fit_intra}
      else:
        pair_gaussians = {
            '0_2': fit_inter,
            '0_3': fit_inter,
            '1_2': fit_inter,
            '1_3': fit_inter,
            '0_4': fit_intra,
            '0_5': fit_intra,
            '1_4': fit_intra,
            '1_5': fit_intra,
        }
      agp_residual = {
          'pair_gaussians': pair_gaussians,
          'init_amp': 1.0,
          'offdiag_spin_amp': 1.0,
          'neural_init_scale': 0.05,
          'trainable_amp': True,
          'trainable_widths': False,
      }
    r_sel_inter = max(2.5 * math.hypot(r0_0_bohr, d_bohr), 3.0 * NM_TO_BOHR)
    r_sel_intra = max(2.5 * r0_0_bohr, 2.0 * NM_TO_BOHR)
    auto_mcmc = {
        'move_width': 0.5 * NM_TO_BOHR,
        'rel_move_prob': 0.25,
        'com_move_prob': 0.30,
        'unpaired_move_prob': 0.20,
        'rel_move_width': 0.5 * NM_TO_BOHR,
        'com_move_width': 0.5 * a_m_bohr,
        'unpaired_move_width': 0.35 * a_m_bohr,
    }
    pair_select_radii = (
        (r_sel_inter, r_sel_intra)
        if spin_polarized
        else (r_sel_inter, r_sel_inter, r_sel_intra, r_sel_intra)
    )
    particle_masses = ch_masses

  auto_le_kwargs = dict(le_kwargs)
  auto_jastrow_kwargs = dict(jastrow_kwargs)
  auto_fl_kwargs = dict(fl_kwargs)
  auto_agp_residual_opts = (
      None
      if agp_residual is None
      else {k: v for k, v in agp_residual.items() if k != 'pair_gaussians'}
  )

  preset_changed = (
      is_initial_build
      or prev_snapshot is None
      or not _values_equal(params['preset'], prev_snapshot['preset'])
  )

  def _param_changed(key: str) -> bool:
    if preset_changed or prev_snapshot is None:
      return True
    return not _values_equal(params[key], prev_snapshot.get(key))

  synced_le_keys: list[str] = []
  synced_fl_keys: list[str] = []
  synced_jastrow_keys: list[str] = []
  if _param_changed('d_nm'):
    synced_le_keys.append('interlayer_distance')
    synced_fl_keys.append('interlayer_distance')
  if _param_changed('kappa'):
    synced_le_keys.append('dielectric_constant')
    synced_jastrow_keys.extend(
        ['dielectric_constant', 'screening_length', 'screening_lengths']
    )
  if _param_changed('r_star_nm') or _param_changed('r_star_other_nm'):
    synced_le_keys.extend(['r_star', 'r_stars'])
    synced_jastrow_keys.extend(['screening_length', 'screening_lengths'])
  if _param_changed('mass_e'):
    synced_le_keys.append('mass_e')
    synced_jastrow_keys.extend(['mass_e', 'masses'])
  if _param_changed('mass_h'):
    synced_le_keys.append('mass_h')
    synced_jastrow_keys.extend(['mass_h', 'masses'])
  if _param_changed('mass_h_intra'):
    synced_le_keys.append('mass_q3')
    synced_jastrow_keys.extend(['mass_q3', 'masses'])
  if _param_changed('rk_ewald_gmax'):
    synced_le_keys.append('rk_ewald_gmax')
  if _param_changed('v_e_mev'):
    synced_le_keys.append('v_e')
  if _param_changed('v_h_mev'):
    synced_le_keys.append('v_h')
  if _param_changed('phi_e_deg'):
    synced_le_keys.append('phi_e')
  if _param_changed('phi_h_deg'):
    synced_le_keys.append('phi_h')
  if (
      _param_changed('box_length_nm')
      or _param_changed('moire_period_nm')
      or _param_changed('supercell_matrix')
      or _param_changed('n_doped_electrons')
  ):
    synced_le_keys.extend(['lattice', 'moire_lattice'])
    synced_fl_keys.extend(['lattice', 'primitive_lattice'])

  with _mutable_cfg(cfg):
    cfg.system.intralayer = is_intralayer
    cfg.system.electrons = nspins
    cfg.system.lattice = sim_lat

    cur_le_kw = cfg.system.get('make_local_energy_kwargs', None)
    prev_auto_le = (
        None if prev_snapshot is None else prev_snapshot.get('_auto_le_kwargs')
    )
    cfg.system.make_local_energy_kwargs = _merge_preserving_overrides(
        cur_le_kw,
        prev_auto_le,
        auto_le_kwargs,
        force_replace=preset_changed,
        synced_keys=synced_le_keys,
    )

    if preset_changed or _values_equal(
        cfg.network.get('jastrow', None),
        None if prev_snapshot is None else prev_snapshot.get('_auto_jastrow'),
    ):
      cfg.network.jastrow = jastrow_name

    cur_j_kw = cfg.network.get('jastrow_kwargs', None)
    prev_auto_j = (
        None
        if prev_snapshot is None
        else prev_snapshot.get('_auto_jastrow_kwargs')
    )
    cfg.network.jastrow_kwargs = _merge_preserving_overrides(
        cur_j_kw,
        prev_auto_j,
        auto_jastrow_kwargs,
        force_replace=preset_changed,
        synced_keys=synced_jastrow_keys,
    )

    cur_fl_kw = cfg.network.get('make_feature_layer_kwargs', None)
    prev_auto_fl = (
        None if prev_snapshot is None else prev_snapshot.get('_auto_fl_kwargs')
    )
    cfg.network.make_feature_layer_kwargs = _merge_preserving_overrides(
        cur_fl_kw,
        prev_auto_fl,
        auto_fl_kwargs,
        force_replace=preset_changed,
        synced_keys=synced_fl_keys,
    )

    if preset_changed or _param_changed('use_agp'):
      cfg.network.ferminet.agp = use_agp

    cur_agp_res = cfg.network.ferminet.get('agp_geminal_residual', None)
    prev_auto_agp_opts = (
        None
        if prev_snapshot is None
        else prev_snapshot.get('_auto_agp_residual_opts')
    )
    if agp_residual is None:
      if preset_changed or _param_changed('use_agp') or _param_changed('use_agp_residual'):
        cfg.network.ferminet.agp_geminal_residual = None
    elif (
        not preset_changed
        and not _param_changed('use_agp')
        and not _param_changed('use_agp_residual')
        and cur_agp_res is None
        and prev_auto_agp_opts is not None
    ):
      # User explicitly disabled agp_geminal_residual = None directly.
      cfg.network.ferminet.agp_geminal_residual = None
    else:
      cur_agp_opts = (
          None
          if not isinstance(cur_agp_res, _MAPPING_TYPES)
          else {k: v for k, v in cur_agp_res.items() if k != 'pair_gaussians'}
      )
      merged_agp_opts = _merge_preserving_overrides(
          cur_agp_opts,
          prev_auto_agp_opts,
          auto_agp_residual_opts or {},
          force_replace=preset_changed,
      )
      merged_agp_res = {'pair_gaussians': agp_residual['pair_gaussians']}
      merged_agp_res.update(merged_agp_opts)
      cfg.network.ferminet.agp_geminal_residual = merged_agp_res

    # Preserve an explicit manual override of spatial_exchange_symmetrize unless
    # preset or enforce_singlet_symmetry changed (or this is the initial build).
    if is_initial_build or prev_snapshot is None:
      cfg.network.spatial_exchange_symmetrize = spatial_exch_mode
    else:
      preset_or_sym_changed = preset_changed or _param_changed(
          'enforce_singlet_symmetry'
      )
      prev_auto_sym = prev_snapshot.get('_auto_spatial_exchange_symmetrize')
      cur_sym = cfg.network.get('spatial_exchange_symmetrize', None)
      if preset_or_sym_changed or _values_equal(cur_sym, prev_auto_sym):
        cfg.network.spatial_exchange_symmetrize = spatial_exch_mode

    # Update MCMC proposal widths/probs on initial build or when unoverridden.
    prev_auto_mcmc = (
        None if prev_snapshot is None else prev_snapshot.get('_auto_mcmc')
    )
    for m_key in _AUTO_MCMC_KEYS:
      new_val = float(auto_mcmc[m_key])
      if is_initial_build or prev_auto_mcmc is None:
        cfg.mcmc[m_key] = new_val
      else:
        cur_val = cfg.mcmc.get(m_key, None)
        if cur_val is None or _values_equal(cur_val, prev_auto_mcmc.get(m_key)):
          cfg.mcmc[m_key] = new_val

    cfg.mcmc.pair_select_radius = float(pair_select_radius)
    cfg.mcmc.pair_select_radii = pair_select_radii
    cfg.mcmc.particle_masses = particle_masses

    # Persist normalized physical parameters and immutable auto-default snapshot
    # for O(1) no-op checks and repeated base_config.resolve(cfg) calls.
    for k in _EXCITON_PARAM_KEYS:
      ex[k] = params[k]
    ex._built_d_bohr = float(built_d_bohr)
    snapshot: Dict[str, Any] = dict(params)
    snapshot['_built_d_bohr'] = float(built_d_bohr)
    snapshot['_built_kappa'] = float(kappa)
    snapshot['_built_mass_e'] = float(mass_e)
    snapshot['_built_mass_h'] = float(mass_h)
    snapshot['_built_mass_q3'] = built_mass_q3
    snapshot['_built_r_star_bohr'] = built_r_star_bohr
    snapshot['_built_r_stars_bohr'] = built_r_stars_bohr
    snapshot['_built_rk_ewald_gmax'] = built_rk_ewald_gmax
    snapshot['_auto_jastrow'] = jastrow_name
    snapshot['_auto_spatial_exchange_symmetrize'] = spatial_exch_mode
    snapshot['_auto_mcmc'] = dict(auto_mcmc)
    snapshot['_auto_le_kwargs'] = _to_snapshot_value(auto_le_kwargs)
    snapshot['_auto_jastrow_kwargs'] = _to_snapshot_value(auto_jastrow_kwargs)
    snapshot['_auto_fl_kwargs'] = _to_snapshot_value(auto_fl_kwargs)
    snapshot['_auto_agp_residual_opts'] = _to_snapshot_value(
        auto_agp_residual_opts
    )
    ex._built_snapshot = ml_collections.ConfigDict(snapshot, type_safe=False)

  return cfg


def _check_exciton_consistency(cfg: ml_collections.ConfigDict):
  """Reject partial cell changes and cross-species exchange in exciton presets."""
  le = cfg.system.make_local_energy_kwargs
  fl = cfg.network.make_feature_layer_kwargs
  lat = moire_geometry.validate_lattice_2d(cfg.system.lattice)
  for key, kwargs in (('make_local_energy_kwargs', le),
                      ('make_feature_layer_kwargs', fl)):
    other = moire_geometry.validate_lattice_2d(kwargs.get('lattice', lat))
    if not np.allclose(lat, other, rtol=1e-7, atol=1e-9):
      raise ValueError(
          f'{key}.lattice differs from system.lattice. Set the box length '
          'or supercell through system.exciton and resolve the config.'
      )
  if fl.get('primitive_lattice') is not None:
    moire_geometry.validate_commensurate(fl['primitive_lattice'], lat)
  # These presets use (electrons, holes) in their two-channel encoding.
  mode = cfg.network.get('spatial_exchange_symmetrize')
  if len(cfg.system.electrons) == 2 and str(mode).strip().lower() != 'none':
    raise ValueError(
        'Two-channel exciton presets contain distinguishable electrons and '
        'holes. Spin exchange projection requires separate spin channels.'
    )
  mixed = cfg.system.exciton.preset.strip().lower() == 'two_sheet_mixed_probe'
  expected = (-1., 1., 1.) if mixed else (-1., 1.)
  layers = (0, 1, 0) if mixed else (0, 0)
  actual_charges, actual_layers = moire_geometry.resolve_carrier_block_electrostatics(
      cfg.system.electrons,
      block_charges=le.get('block_charges'),
      block_layers=le.get('block_layers'),
      interlayer_distance=le.get('interlayer_distance', 0.0),
      same_charge_valleys=le.get('same_charge_valleys', False),
      intralayer=le.get('intralayer', cfg.system.intralayer),
  )
  if actual_charges != expected or actual_layers != layers:
    raise ValueError('Block charges or sheets conflict with the exciton preset.')
  return cfg


def sync_exciton_config(
    cfg: ml_collections.ConfigDict,
) -> ml_collections.ConfigDict:
  """Synchronizes all exciton config blocks on every ``base_config.resolve(cfg)``.

  Invoked directly by ``base_config.resolve(cfg)`` whenever
  ``cfg.system.exciton`` is present (so repeated resolves after mutating
  ``cfg.system.exciton.*`` or ``cfg.system.make_local_energy_kwargs.*`` stay
  consistent while ``cfg`` remains serializable).

  Fast O(1) no-op when neither ``cfg.system.exciton`` nor synced Hamiltonian
  kwargs changed since the previous build/resolve. When a core physical
  parameter changes, regenerates dependent fields (Hamiltonian, Jastrow,
  feature layer, AGP 1s residual fit, spatial exchange projection, and MCMC
  radii/masses) using a 3-way merge that preserves explicit manual overrides
  on non-conflicting fields (such as ``v_h``, ``phi_h``, ``include_capacitor``,
  ``neural_init_scale``, ``batch_size``, ``optim.*``, ``log.*``, ``debug.*``,
  ``network.determinants``, ``network.ferminet.hidden_dims``, etc.).
  """
  if 'exciton' not in cfg.system or cfg.system.exciton is None:
    return cfg

  ex = cfg.system.exciton
  snap = ex.get('_built_snapshot', None)
  if snap is None:
    return _check_exciton_consistency(
        _apply_exciton_physics(cfg, is_initial_build=False)
    )

  le_kw = cfg.system.get('make_local_energy_kwargs', {})
  built_d_bohr = float(ex.get('_built_d_bohr', snap['_built_d_bohr']))

  with _mutable_cfg(cfg):
    # 1. Reconcile direct mutations to make_local_energy_kwargs into
    #    cfg.system.exciton whenever the corresponding exciton field was not
    #    itself mutated by the caller.
    if 'interlayer_distance' in le_kw and le_kw['interlayer_distance'] is not None:
      le_d_bohr = float(le_kw['interlayer_distance'])
      if (
          not _values_equal(le_d_bohr, built_d_bohr)
          and _values_equal(_norm_opt_float(ex['d_nm']), snap['d_nm'])
      ):
        ex.d_nm = le_d_bohr * BOHR_TO_NM

    if 'dielectric_constant' in le_kw and le_kw['dielectric_constant'] is not None:
      le_kappa = float(le_kw['dielectric_constant'])
      if (
          not _values_equal(le_kappa, snap['_built_kappa'])
          and _values_equal(float(ex['kappa']), snap['kappa'])
      ):
        ex.kappa = le_kappa

    if 'mass_e' in le_kw and le_kw['mass_e'] is not None:
      le_me = float(le_kw['mass_e'])
      if (
          not _values_equal(le_me, snap['_built_mass_e'])
          and _values_equal(float(ex['mass_e']), snap['mass_e'])
      ):
        ex.mass_e = le_me

    mass_h_reconciled = False
    if 'mass_h' in le_kw and le_kw['mass_h'] is not None:
      le_mh = float(le_kw['mass_h'])
      if (
          not _values_equal(le_mh, snap['_built_mass_h'])
          and _values_equal(float(ex['mass_h']), snap['mass_h'])
      ):
        ex.mass_h = le_mh
        mass_h_reconciled = True

    if (
        'mass_q3' in le_kw
        and le_kw['mass_q3'] is not None
        and snap.get('_built_mass_q3', None) is not None
    ):
      le_mq3 = float(le_kw['mass_q3'])
      ex_mq3_untouched = _values_equal(
          _norm_opt_float(ex['mass_h_intra']), snap['mass_h_intra']
      )
      if ex_mq3_untouched and (
          not _values_equal(le_mq3, snap['_built_mass_q3']) or mass_h_reconciled
      ):
        # Pin explicit mass_h_intra when mass_h was edited directly on le_kw so
        # an untouched mass_q3 does not silently follow mass_h.
        ex.mass_h_intra = le_mq3

    if (
        'r_star' in le_kw
        and le_kw['r_star'] is not None
        and snap.get('_built_r_star_bohr', None) is not None
    ):
      le_rs = float(le_kw['r_star'])
      if (
          not _values_equal(le_rs, snap['_built_r_star_bohr'])
          and _values_equal(float(ex['r_star_nm']), snap['r_star_nm'])
      ):
        ex.r_star_nm = le_rs * BOHR_TO_NM

    if (
        'r_stars' in le_kw
        and le_kw['r_stars'] is not None
        and snap.get('_built_r_stars_bohr', None) is not None
    ):
      le_rs0, le_rs1 = float(le_kw['r_stars'][0]), float(le_kw['r_stars'][1])
      b_rs0, b_rs1 = snap['_built_r_stars_bohr']
      if not _values_equal(le_rs0, b_rs0) or not _values_equal(le_rs1, b_rs1):
        # Materialize BOTH sheet screening lengths whenever r_stars was edited
        # directly on make_local_energy_kwargs so asymmetric edits such as
        # (6.0, 4.5) nm never fall back to symmetric (6.0, 6.0) nm.
        if _values_equal(float(ex['r_star_nm']), snap['r_star_nm']):
          ex.r_star_nm = le_rs0 * BOHR_TO_NM
        if _values_equal(
            _norm_opt_float(ex['r_star_other_nm']), snap['r_star_other_nm']
        ):
          ex.r_star_other_nm = le_rs1 * BOHR_TO_NM

    if (
        'rk_ewald_gmax' in le_kw
        and le_kw['rk_ewald_gmax'] is not None
        and snap.get('_built_rk_ewald_gmax', None) is not None
    ):
      le_gmax = moire_geometry.validate_nonnegative_int(
          le_kw['rk_ewald_gmax'], 'rk_ewald_gmax'
      )
      if (
          le_gmax != int(snap['_built_rk_ewald_gmax'])
          and int(ex['rk_ewald_gmax']) == int(snap['rk_ewald_gmax'])
      ):
        ex.rk_ewald_gmax = le_gmax

  # 2. Fast O(1) check: if nothing changed from the built snapshot, return
  #    immediately without re-solving radial Schrodinger equations.
  cur_params = _normalize_exciton_params(ex)
  changed = any(
      not _values_equal(cur_params[k], snap.get(k)) for k in _EXCITON_PARAM_KEYS
  )
  if not changed:
    return _check_exciton_consistency(cfg)

  # 3. Regenerate all dependent fields in place while preserving explicit
  #    non-conflicting user overrides via 3-way merge.
  prev_snap_dict = _to_snapshot_value(snap)
  _apply_exciton_physics(
      cfg, is_initial_build=False, prev_snapshot=prev_snap_dict
  )
  return _check_exciton_consistency(cfg)


_sync_exciton_config = sync_exciton_config


def build_preset_config(
    preset: str = 'rk_1e1h',
    *,
    batch_size: int = 1024,
    iterations: int = 50000,
    hidden_dims: Tuple[Tuple[int, int], ...] = (
        (128, 32),
        (128, 32),
        (128, 32),
    ),
    determinants: int = 8,
    use_agp: bool = True,
    use_agp_residual: bool = True,
    n_gaussians: int = 8,
    enforce_singlet_symmetry: bool = True,
    box_length_nm: Optional[float] = None,
    kappa: float = 4.5,
    r_star_nm: float = 4.5,
    r_star_other_nm: Optional[float] = None,
    mass_e: float = 0.5,
    mass_h: float = 0.5,
    mass_h_intra: Optional[float] = None,
    d_nm: Optional[float] = None,
    spin_polarized: bool = True,
    n_interlayer_pairs: int = 4,
    n_doped_electrons: int = 7,
    moire_period_nm: float = 8.0,
    supercell_matrix: Optional[Sequence[Sequence[int]]] = None,
    v_e_mev: Optional[float] = None,
    v_h_mev: Optional[float] = None,
    phi_e_deg: Optional[float] = None,
    phi_h_deg: Optional[float] = None,
    rk_ewald_gmax: int = 16,
    optimizer: str = 'kfac',
    laplacian: str = 'folx',
    burn_in: int = 50,
    mcmc_steps: int = 10,
) -> ml_collections.ConfigDict:
  """Constructs a validated intralayer or two-sheet mixed-probe ConfigDict.

  Args:
    preset: One of ``PRESET_NAMES``.
    batch_size: Total MCMC batch size.
    iterations: Number of VMC optimization steps.
    hidden_dims: FermiNet ``(one_e, two_e)`` layer widths.
    determinants: Number of AGP/Slater determinants.
    use_agp: Whether to use AGP FermiNet (recommended).
    use_agp_residual: Whether to initialize AGP around the Jastrow-stripped
      exact radial 1s exciton Gaussian mixture.
    n_gaussians: Number of radial Gaussians in the stripped 1s residual fit.
    enforce_singlet_symmetry: If ``True`` (default), enables exact spatial
      exchange singlet projection on few-body spin-singlet presets
      (``'e_singlet'`` for ``rk_trion_2e1h`` and ``'eh_singlet'`` for
      ``rk_biexciton_2e2h``; other presets keep ``None``). If ``False``, leaves
      ``cfg.network.spatial_exchange_symmetrize = None``.
    box_length_nm: Optional override for supercell side length in nm (for
      non-moire presets). Defaults to ``20.0`` nm for ``rk_1e1h``,
      ``rk_trion_2e1h``, and ``rk_biexciton_2e2h`` so exciton, single-carrier,
      trion, and biexciton energies share identical periodic cells.
    kappa: Environmental relative dielectric constant.
    r_star_nm: Sheet-0 2D polarizability length ``r_* = 2 * pi * chi_2D`` in nm.
    r_star_other_nm: Optional sheet-1 polarizability length in nm for
      ``two_sheet_mixed_probe`` (defaults to ``r_star_nm``).
    mass_e: Electron effective mass in units of ``m_0``.
    mass_h: Hole effective mass in units of ``m_0`` (interlayer hole mass in
      ``two_sheet_mixed_probe``).
    mass_h_intra: Probe intralayer hole effective mass in units of ``m_0`` for
      ``two_sheet_mixed_probe`` (defaults to ``mass_h``).
    d_nm: Interlayer separation in nm (used only by ``two_sheet_mixed_probe``;
      defaults to ``0.65`` nm).
    spin_polarized: For ``two_sheet_mixed_probe``, ``rk_ct_moire``, and
      ``rk_wigner_polaron``, selects spin-polarized vs spin-unpolarized
      occupancies.
    n_interlayer_pairs: Number of exciton pairs ``N`` for ``rk_ct_moire`` (must
      satisfy ``1 <= N <= |det(supercell_matrix)|``) or host interlayer exciton
      pairs for ``two_sheet_mixed_probe`` (total particles: ``2*N + 2``).
    n_doped_electrons: Number of doped background electrons ``N_doped`` for
      ``rk_wigner_polaron`` (total particles: ``N_doped + 2``). Defaults to
      ``7`` (commensurate sqrt(7) x sqrt(7) unstrained triangular Wigner
      crystal; ``7`` and ``9`` are commensurate unstrained counts on an
      equilateral triangular cell).
    moire_period_nm: Moire lattice constant ``a_M`` in nm for moire presets.
    supercell_matrix: Optional 2x2 integer supercell matrix for moire presets.
    v_e_mev: Optional 1st-shell electron moire amplitude in meV for moire
      presets (defaults to ``35.0`` in ``rk_ct_moire`` and ``0.0`` in
      ``two_sheet_mixed_probe``).
    v_h_mev: Optional 1st-shell hole moire amplitude in meV for moire presets
      (defaults to ``35.0`` in ``rk_ct_moire`` and ``15.0`` in
      ``two_sheet_mixed_probe``).
    phi_e_deg: Optional electron moire phase in degrees for moire presets
      (defaults to ``-60.0`` in ``rk_ct_moire`` and ``0.0`` in
      ``two_sheet_mixed_probe``).
    phi_h_deg: Optional hole moire phase in degrees for moire presets (defaults
      to ``+60.0`` in ``rk_ct_moire`` and ``45.0`` in ``two_sheet_mixed_probe``).
    rk_ewald_gmax: Reciprocal cutoff index for periodic Rytova-Keldysh Ewald.
    optimizer: Optimizer name (``'kfac'``, ``'adam'``, ``'lamb'``, ``'none'``).
    laplacian: Laplacian backend (``'folx'`` or ``'default'``).
    burn_in: Initial MCMC burn-in steps.
    mcmc_steps: MCMC sweeps per VMC iteration.

  Returns:
    Fully configured ``ml_collections.ConfigDict`` with centralized physical
    parameters in ``cfg.system.exciton`` synchronized automatically on every
    ``base_config.resolve(cfg)`` call.
  """
  preset_key = preset.strip().lower()
  if preset_key not in PRESET_NAMES:
    raise ValueError(
        f'Unknown preset {preset!r}. Expected one of {PRESET_NAMES}.'
    )

  cfg = base_config.default()
  cfg.batch_size = int(batch_size)
  cfg.optim.iterations = int(iterations)
  cfg.optim.optimizer = optimizer
  cfg.optim.laplacian = laplacian
  cfg.optim.lr.rate = 0.05 if optimizer == 'kfac' else 1.0e-3
  cfg.optim.lr.delay = 10000.0
  cfg.optim.lr.decay = 1.0
  cfg.optim.clip_local_energy = 5.0
  cfg.optim.center_at_clip = True

  # AGP does not use HF/UHF orbital pretraining.
  cfg.pretrain.method = None
  cfg.pretrain.iterations = 0

  cfg.system.ndim = 2
  cfg.system.units = 'bohr'
  cfg.system.molecule = [system.Atom('X', (0.0, 0.0))]
  cfg.system.make_local_energy_fn = 'ferminet.moire.hamiltonian.local_energy'

  cfg.network.network_type = 'ferminet'
  cfg.network.complex = False
  cfg.network.determinants = int(determinants)
  cfg.network.full_det = True
  cfg.network.bias_orbitals = False
  cfg.network.ferminet.hidden_dims = tuple(
      (int(a), int(b)) for a, b in hidden_dims
  )
  cfg.network.ferminet.use_last_layer = False
  cfg.network.ferminet.separate_spin_channels = False
  cfg.network.ferminet.agp = bool(use_agp)
  cfg.network.ferminet.agp_pairing = 'eh'
  cfg.network.ferminet.agp_use_two_electron_stream = True
  cfg.network.ferminet.agp_two_electron_symmetric = True

  cfg.network.make_feature_layer_fn = (
      'ferminet.pbc.feature_layer.make_pbc_feature_layer'
  )
  cfg.network.make_envelope_kwargs = {'distinct_kpoints_init': False}

  cfg.mcmc.burn_in = int(burn_in)
  cfg.mcmc.steps = int(mcmc_steps)
  cfg.mcmc.blocks = 1
  cfg.mcmc.adapt_frequency = 100
  cfg.mcmc.scale_by_nuclear_distance = False
  cfg.mcmc.pair_prob = 0.0
  cfg.mcmc.multiscale_pair_mcmc = True
  cfg.mcmc.unpaired_bias = 10.0

  resolved_d_nm = (
      (0.65 if d_nm is None else float(d_nm))
      if preset_key == 'two_sheet_mixed_probe'
      else (0.0 if d_nm is None else float(d_nm))
  )
  cfg.system.exciton = ml_collections.ConfigDict(
      {
          'preset': preset_key,
          'd_nm': resolved_d_nm,
          'kappa': float(kappa),
          'r_star_nm': float(r_star_nm),
          'r_star_other_nm': _norm_opt_float(r_star_other_nm),
          'mass_e': float(mass_e),
          'mass_h': float(mass_h),
          'mass_h_intra': _norm_opt_float(mass_h_intra),
          'box_length_nm': _norm_opt_float(box_length_nm),
          'moire_period_nm': float(moire_period_nm),
          'supercell_matrix': _norm_supercell_matrix(supercell_matrix),
          'v_e_mev': _norm_opt_float(v_e_mev),
          'v_h_mev': _norm_opt_float(v_h_mev),
          'phi_e_deg': _norm_opt_float(phi_e_deg),
          'phi_h_deg': _norm_opt_float(phi_h_deg),
          'spin_polarized': bool(spin_polarized),
          'n_interlayer_pairs': n_interlayer_pairs,
          'n_doped_electrons': n_doped_electrons,
          'use_agp': bool(use_agp),
          'use_agp_residual': bool(use_agp_residual),
          'n_gaussians': n_gaussians,
          'enforce_singlet_symmetry': bool(enforce_singlet_symmetry),
          'rk_ewald_gmax': rk_ewald_gmax,
          '_built_d_bohr': 0.0,
          '_built_snapshot': None,
      },
      type_safe=False,
  )

  _apply_exciton_physics(cfg, is_initial_build=True)
  return cfg


def get_config(config_str: str = 'rk_1e1h') -> ml_collections.ConfigDict:
  """Entry point for FermiNet CLI ``--config intralayer_exciton.py:<preset>``."""
  preset = config_str.strip() if config_str else 'rk_1e1h'
  cfg = build_preset_config(preset=preset)
  # Preserve None as the signal for dependent defaults, while exposing each
  # field's type to ml_collections.config_flags before CLI parsing.
  for key in ('box_length_nm', 'r_star_other_nm', 'mass_h_intra', 'v_e_mev',
              'v_h_mev', 'phi_e_deg', 'phi_h_deg', 'supercell_matrix'):
    if cfg.system.exciton[key] is None:
      dtype = tuple if key == 'supercell_matrix' else float
      cfg.system.exciton[key] = ml_collections.config_dict.placeholder(dtype)
  return cfg
