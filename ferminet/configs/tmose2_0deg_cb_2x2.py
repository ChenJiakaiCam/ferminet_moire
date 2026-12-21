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

"""Full 2x2 Fal'ko continuum FermiNet config for 0-deg P-MoSe2 CB Q-valleys.

Simulates the relaxed 2x2 layer-pseudospin Hamiltonian of Ferreira, Magorrian,
Enaldiev, Ruiz-Tijerina, & Fal'ko (Appl. Phys. Lett. 118, 241602, 2021;
arXiv:2103.06320v3, Eqs. S20-S21 & Table S6) directly using continuous-spin VMC
instead of taking the adiabatic lower eigenvalue ``V_eff(r)``:

  H_{Q_alpha}(r) = [ T_b(p - q_b) + H_{bb}(r) + V_z/2,     T_{bt}(r)             ]
                   [ T_{bt}^*(r),               T_t(p - q_t) + H_{tt}(r) - V_z/2 ]

with exact anisotropic 2x2 rotated effective mass tensors ``M_{Q_alpha}``,
periodic-gauge twist/heterostrain Q-valley momentum mismatch ``q_b = -Delta Q / 2``,
``q_t = +Delta Q / 2`` (cf. Magorrian et al., PRB 104, 125440, 2021, Eqs.
(35)-(36) & (40)), multi-harmonic 2D Fourier expansions of the relaxed
elasticity + corrugation + piezoelectric + ferroelectric + strain-deformation
matrix elements, single- or multi-valley (1-, 2-, or 3-valley Kramers pairs),
and optional finite interlayer separation ``d`` (e.g.
``interlayer_distance_nm = 0.67``) for dynamical layer-resolved Coulomb
interactions.

Notes on defaults and approximations:
  - The default geometry and dielectric environment follow the open-surface STM
    strained P-MoSe2 model in ``tmose2_continuum.py`` (whereas Ferreira et al.
    2021 considered unstrained hBN-encapsulated bilayers; set
    ``unstrained=True`` and ``dielectric_constant`` as desired to study the
    unstrained limit).
  - Both layers share the mean-frame rotated anisotropic mass tensor
    ``M_{Q_alpha}`` so the full shifted kinetic operator runs in a single
    second-derivative ``folx.forward_laplacian`` pass; the omitted
    layer-dependent mass-orientation splitting ``R_{+/- theta/2} M_Q R_{-/+ theta/2}``
    contributes only ~0.001 meV per electron at ``|theta| ~ 1 deg`` (compared
    to ~0.08-0.14 meV from the Q-valley momentum mismatch ``Delta Q``).

Example CLI overrides:
  --config=ferminet/configs/tmose2_0deg_cb_2x2.py \\
  --config.system.spinor_moire.nu=2 \\
  --config.system.spinor_moire.supercell_matrix="((2, 0), (0, 2))" \\
  --config.system.spinor_moire.interlayer_distance_nm=0.67
"""

from typing import Optional, Sequence, Tuple

from ferminet import base_config
from ferminet.moire import geometry
from ferminet.moire import tmd_homobilayer
from ferminet.moire import tmose2_continuum
from ferminet.utils import system
import ml_collections
from ml_collections import config_dict
import numpy as np


def _split_spin_counts(n_total: int, spin_polarized: bool) -> Tuple[int, int]:
  n_val = tmd_homobilayer.require_strict_int(n_total, 'n_total', min_value=0)
  if spin_polarized:
    return n_val, 0
  return n_val - (n_val // 2), n_val // 2


def _resolve_falko_nspins(
    scfg: ml_collections.ConfigDict,
    n_cells: int,
) -> Tuple[int, ...]:
  """Resolves 2-channel (1-valley), 4-channel (2-valley), or 6-channel (3-valley) nspins."""
  two_valley = bool(scfg.get('two_valley', False))
  three_valley = bool(scfg.get('three_valley', False))
  if two_valley and three_valley:
    raise ValueError(
        'Cannot enable both spinor_moire.two_valley and '
        'spinor_moire.three_valley simultaneously.'
    )
  spin_polarized = bool(scfg.get('spin_polarized', False))

  if scfg.get('electrons') is not None:
    elec = tuple(
        tmd_homobilayer.require_strict_int(
            x, f'spinor_moire.electrons[{i}]', min_value=0
        )
        for i, x in enumerate(scfg.electrons)
    )
    expected_len = 6 if three_valley else (4 if two_valley else 2)
    if len(elec) != expected_len or sum(elec) <= 0:
      raise ValueError(
          f'Expected length-{expected_len} positive electron tuple for '
          f'two_valley={two_valley}, three_valley={three_valley}, got {elec}.'
      )
    return elec

  nu = float(scfg.get('nu', 2.0))
  if not np.isfinite(nu) or nu <= 0.0:
    raise ValueError(f'spinor_moire.nu must be finite and positive, got {nu!r}.')
  raw_total = nu * float(n_cells)
  n_total = int(round(raw_total))
  if abs(raw_total - float(n_total)) > 1e-6 or n_total <= 0:
    raise ValueError(
        f'nu * n_cells must be a positive integer; got nu={nu} on '
        f'n_cells={n_cells} (product={raw_total}).'
    )

  if three_valley:
    q1_cap = scfg.get('q1_electrons_per_cell', None)
    q2_cap = scfg.get('q2_electrons_per_cell', None)
    if q1_cap is None or q2_cap is None:
      raise ValueError(
          'three_valley=True requires q1_electrons_per_cell and '
          'q2_electrons_per_cell (or explicit 6-channel spinor_moire.electrons).'
      )
    n_q1 = int(round(float(q1_cap) * float(n_cells)))
    n_q2 = int(round(float(q2_cap) * float(n_cells)))
    if (
        abs(float(q1_cap) * float(n_cells) - n_q1) > 1e-6
        or abs(float(q2_cap) * float(n_cells) - n_q2) > 1e-6
        or n_q1 < 0
        or n_q2 < 0
        or (n_q1 + n_q2) > n_total
    ):
      raise ValueError(
          f'Invalid valley fillings q1={q1_cap}, q2={q2_cap} for '
          f'n_total={n_total}, n_cells={n_cells}.'
      )
    n_q3 = n_total - n_q1 - n_q2
    return (
        *_split_spin_counts(n_q1, spin_polarized),
        *_split_spin_counts(n_q2, spin_polarized),
        *_split_spin_counts(n_q3, spin_polarized),
    )

  if two_valley:
    q1_cap = scfg.get('q1_electrons_per_cell', None)
    if q1_cap is None:
      n_q1 = n_total - (n_total // 2)
    else:
      n_q1 = int(round(float(q1_cap) * float(n_cells)))
      if (
          abs(float(q1_cap) * float(n_cells) - n_q1) > 1e-6
          or n_q1 < 0
          or n_q1 > n_total
      ):
        raise ValueError(
            f'Invalid q1_electrons_per_cell={q1_cap} for n_total={n_total}, '
            f'n_cells={n_cells}.'
        )
    n_q2 = n_total - n_q1
    return (
        *_split_spin_counts(n_q1, spin_polarized),
        *_split_spin_counts(n_q2, spin_polarized),
    )

  return _split_spin_counts(n_total, spin_polarized)


def _configure_tmose2_2x2(
    cfg: ml_collections.ConfigDict,
    *,
    resolve_chern: bool = True,
) -> ml_collections.ConfigDict:
  """Populates lattice, relaxed Fal'ko 2x2 Hamiltonian kwargs, and network."""
  scfg = cfg.system.spinor_moire
  unstrained = bool(scfg.get('unstrained', False))
  raw_a1 = scfg.get('a1_nm')
  raw_a2 = scfg.get('a2_nm')
  if unstrained:
    u_a1, u_a2 = tmose2_continuum.unstrained_moire_vectors_nm(
        twist_angle_deg=float(
            scfg.get('twist_angle_deg', tmose2_continuum.DEFAULT_TWIST_ANGLE_DEG)
        ),
        crystal_rotation_deg=float(
            scfg.get(
                'crystal_rotation_deg',
                tmose2_continuum.DEFAULT_CRYSTAL_ROTATION_DEG,
            )
        ),
    )
    a1_nm = u_a1 if raw_a1 is None else tuple(float(x) for x in raw_a1)
    a2_nm = u_a2 if raw_a2 is None else tuple(float(x) for x in raw_a2)
  else:
    a1_nm = (
        tmose2_continuum.STM_A1_NM
        if raw_a1 is None
        else tuple(float(x) for x in raw_a1)
    )
    a2_nm = (
        tmose2_continuum.STM_A2_NM
        if raw_a2 is None
        else tuple(float(x) for x in raw_a2)
    )

  base_prim_bohr = tmose2_continuum.moire_primitive_lattice_bohr(
      a1_nm=a1_nm, a2_nm=a2_nm
  )
  if bool(scfg.get('use_lll_primitive_cell', True)):
    prim_lattice = geometry.lll_reduced_basis(base_prim_bohr)
    if float(np.linalg.det(prim_lattice)) < 0.0:
      prim_lattice = prim_lattice.copy()
      prim_lattice[:, 1] = -prim_lattice[:, 1]
  else:
    prim_lattice = base_prim_bohr.copy()

  s_mat = tmd_homobilayer.validate_strict_int_matrix_2x2(
      scfg.supercell_matrix, name='spinor_moire.supercell_matrix'
  )
  n_cells = abs(int(round(np.linalg.det(s_mat))))
  if n_cells <= 0:
    raise ValueError(
        f'supercell_matrix must be non-singular, got {s_mat.tolist()}.'
    )
  sim_lattice = prim_lattice @ s_mat.astype(np.float64)

  nspins = _resolve_falko_nspins(scfg, n_cells)
  nu_eff = float(sum(nspins)) / float(n_cells)

  fourier_cutoff = tmd_homobilayer.require_strict_int(
      scfg.fourier_cutoff, 'spinor_moire.fourier_cutoff', min_value=1
  )
  grid_n = tmd_homobilayer.require_strict_int(
      scfg.grid_n, 'spinor_moire.grid_n', min_value=16
  )

  ez_use_cell_area = (
      unstrained
      if scfg.get('ez_use_cell_area') is None
      else bool(scfg.ez_use_cell_area)
  )
  det_valley_order = (
      unstrained
      if scfg.get('deterministic_valley_order') is None
      else bool(scfg.deterministic_valley_order)
  )
  model = tmose2_continuum.build_tmose2_continuum_model(
      nu_filling=nu_eff,
      eta_pinning=float(scfg.eta_pinning),
      ez_phys_mv_per_angstrom=scfg.ez_phys_mv_per_angstrom,
      ez_top_layer_fraction=float(scfg.ez_top_layer_fraction),
      ez_nu_offset=float(scfg.ez_nu_offset),
      fourier_cutoff=fourier_cutoff,
      mass_model=str(scfg.mass_model),
      deformation_model=str(scfg.deformation_model),
      include_heterostrain_deformation=bool(scfg.include_heterostrain_deformation),
      eps_homo_uniaxial=float(scfg.eps_homo_uniaxial),
      phi_homo_deg=float(scfg.phi_homo_deg),
      a1_nm=a1_nm,
      a2_nm=a2_nm,
      grid_n=grid_n,
      delta_t_mev=float(scfg.delta_t_mev),
      delta_t_q2_mev=float(scfg.delta_t_q2_mev),
      delta_t_q3_mev=float(scfg.delta_t_q3_mev),
      include_piezo=bool(scfg.include_piezo),
      include_ferroelectric=bool(scfg.include_ferroelectric),
      ez_use_cell_area=ez_use_cell_area,
      deterministic_valley_order=det_valley_order,
  )

  two_valley = bool(scfg.two_valley)
  three_valley = bool(scfg.three_valley)
  v1_idx = tmd_homobilayer.require_strict_int(
      scfg.valley_index, 'spinor_moire.valley_index', min_value=0
  )
  v2_idx = tmd_homobilayer.require_strict_int(
      scfg.valley_index_q2, 'spinor_moire.valley_index_q2', min_value=0
  )
  v3_idx = tmd_homobilayer.require_strict_int(
      scfg.valley_index_q3, 'spinor_moire.valley_index_q3', min_value=0
  )
  active_valley_indices = (
      (v1_idx, v2_idx, v3_idx)
      if three_valley
      else ((v1_idx, v2_idx) if two_valley else (v1_idx,))
  )
  for slot_name, v_idx in zip(
      ('valley_index', 'valley_index_q2', 'valley_index_q3'),
      active_valley_indices,
  ):
    if v_idx >= len(model.valleys):
      raise ValueError(
          f'spinor_moire.{slot_name} must be in [0, {len(model.valleys) - 1}], '
          f'got {v_idx}.'
      )
  if len(set(active_valley_indices)) != len(active_valley_indices):
    raise ValueError(
        'Physical valley indices must be distinct; got '
        f'{active_valley_indices}.'
    )
  resolved_ferreira_indices = tuple(
      int(model.valleys[i].ferreira_index) for i in active_valley_indices
  )
  if len(set(resolved_ferreira_indices)) != len(resolved_ferreira_indices):
    raise ValueError(
        'Physical Ferreira valley indices must be distinct; got '
        f'{resolved_ferreira_indices}.'
    )

  # Use a fixed common reference valley across all runs/permutations (matching
  # tmose2_0deg_cb_wigner.py's v_ref = model.valleys[0]), or an explicit
  # physical Ferreira valley index (1, 2, or 3) when specified.
  raw_ref_ferreira = scfg.get('reference_ferreira_index', None)
  if raw_ref_ferreira is None:
    ref_v_idx = 0
  else:
    ref_f = tmd_homobilayer.require_strict_int(
        raw_ref_ferreira, 'spinor_moire.reference_ferreira_index', min_value=1
    )
    matches = [
        i for i, v in enumerate(model.valleys) if int(v.ferreira_index) == ref_f
    ]
    if not matches:
      raise ValueError(
          'spinor_moire.reference_ferreira_index must be 1, 2, or 3, '
          f'got {ref_f}.'
      )
    ref_v_idx = matches[0]
  sub_ref = bool(scfg.subtract_reference_mean)
  tr_dn = bool(scfg.time_reversal_spin_down)
  include_q_mismatch = bool(scfg.get('include_q_momentum_mismatch', True))
  q_k_frac = float(
      scfg.get('q_valley_k_fraction', tmose2_continuum.DEFAULT_Q_VALLEY_K_FRACTION)
  )
  if not np.isfinite(q_k_frac) or q_k_frac < 0.0:
    raise ValueError(
        'spinor_moire.q_valley_k_fraction must be finite and >= 0, '
        f'got {scfg.q_valley_k_fraction!r}.'
    )

  per_channel_pots = []
  per_channel_mass_tensors = []
  per_channel_k_plus = []
  per_channel_k_minus = []
  for v_idx in active_valley_indices:
    pot_pos = tmose2_continuum.extract_falko_2x2_fourier_potential(
        model,
        valley_index=v_idx,
        fourier_cutoff=fourier_cutoff,
        subtract_reference_mean=sub_ref,
        reference_valley_index=ref_v_idx,
        conjugate_tunneling=False,
    )
    pot_neg = tmose2_continuum.extract_falko_2x2_fourier_potential(
        model,
        valley_index=v_idx,
        fourier_cutoff=fourier_cutoff,
        subtract_reference_mean=sub_ref,
        reference_valley_index=ref_v_idx,
        conjugate_tunneling=tr_dn,
    )
    mt = np.asarray(model.valleys[v_idx].mass_tensor_m0, dtype=np.float64)
    if include_q_mismatch and q_k_frac > 0.0:
      kp_pos, km_pos = tmose2_continuum.falko_q_valley_momentum_shifts_bohr_inv(
          model,
          valley_index=v_idx,
          q_valley_k_fraction=q_k_frac,
          time_reversal_partner=False,
      )
      kp_neg, km_neg = tmose2_continuum.falko_q_valley_momentum_shifts_bohr_inv(
          model,
          valley_index=v_idx,
          q_valley_k_fraction=q_k_frac,
          time_reversal_partner=tr_dn,
      )
    else:
      kp_pos = np.zeros(2, dtype=np.float64)
      km_pos = np.zeros(2, dtype=np.float64)
      kp_neg = np.zeros(2, dtype=np.float64)
      km_neg = np.zeros(2, dtype=np.float64)
    per_channel_pots.extend([pot_pos, pot_neg])
    per_channel_mass_tensors.extend([mt.copy(), mt.copy()])
    per_channel_k_plus.extend([kp_pos, kp_neg])
    per_channel_k_minus.extend([km_pos, km_neg])

  k_plus_arr = np.asarray(per_channel_k_plus, dtype=np.float64)
  k_minus_arr = np.asarray(per_channel_k_minus, dtype=np.float64)

  twist_flux = tuple(float(x) for x in scfg.twist_flux)
  if len(twist_flux) != 2:
    raise ValueError(f'twist_flux must have length 2, got {twist_flux!r}.')
  b_sim = 2.0 * np.pi * np.linalg.inv(sim_lattice)
  twist_momentum = twist_flux[0] * b_sim[0] + twist_flux[1] * b_sim[1]

  d_bohr = float(scfg.interlayer_distance_nm) * tmd_homobilayer.NM_TO_BOHR
  if not np.isfinite(d_bohr) or d_bohr < 0.0:
    raise ValueError(
        f'interlayer_distance_nm must be >= 0, got {scfg.interlayer_distance_nm}.'
    )

  le_kwargs = {
      'lattice': sim_lattice.copy(),
      'moire_lattice': prim_lattice.copy(),
      'mass_tensor': per_channel_mass_tensors,
      'k_plus': k_plus_arr,
      'k_minus': k_minus_arr,
      'twist_momentum': twist_momentum,
      'fourier_2x2_potentials': per_channel_pots,
      'displacement_field': float(scfg.displacement_field_mev) * tmd_homobilayer.MEV_TO_HARTREE,
      'dielectric_constant': float(scfg.dielectric_constant),
      'interlayer_distance': d_bohr,
      'ewald_gmax': tmd_homobilayer.require_strict_int(
          scfg.ewald_gmax, 'spinor_moire.ewald_gmax', min_value=1
      ),
      'nlatvec': tmd_homobilayer.require_strict_int(
          scfg.nlatvec, 'spinor_moire.nlatvec', min_value=0
      ),
      'ewald_alpha': scfg.ewald_alpha,
      'include_coulomb': bool(scfg.include_coulomb),
      'include_madelung': bool(scfg.include_madelung),
      'time_reversal_spin_down': tr_dn,
  }

  mbz_kpoints = tmd_homobilayer.make_supercell_mbz_kpoints(
      prim_lattice, sim_lattice
  )

  # Optional COM momentum symmetrization.
  com_idx = scfg.get('com_momentum_index', None)
  com_xy = scfg.get('com_momentum_xy', None)
  if com_idx is not None and com_xy is not None:
    raise ValueError(
        'Specify at most one of spinor_moire.com_momentum_index or '
        'spinor_moire.com_momentum_xy.'
    )
  com_momentum = None
  com_shifts = None
  if com_xy is not None:
    com_momentum = tmd_homobilayer.resolve_com_momentum_xy(
        prim_lattice, sim_lattice, com_xy
    )
    com_shifts = tmd_homobilayer.make_supercell_primitive_shifts(
        prim_lattice, sim_lattice
    )
  elif com_idx is not None:
    idx = tmd_homobilayer.require_strict_int(
        com_idx, 'spinor_moire.com_momentum_index', min_value=0
    )
    if idx >= len(mbz_kpoints):
      raise ValueError(
          f'com_momentum_index={idx} out of range [0, {len(mbz_kpoints)}).'
      )
    com_momentum = mbz_kpoints[idx].copy()
    com_shifts = tmd_homobilayer.make_supercell_primitive_shifts(
        prim_lattice, sim_lattice
    )

  use_prim_ae = bool(scfg.use_primitive_ae_features)
  env_type = str(scfg.envelope_type).strip().lower()
  if env_type == 'complex_pw_trainable':
    make_env_fn = 'ferminet.pbc.envelopes.make_complex_plane_wave_envelope'
    make_env_kwargs = {
        'kpoints': mbz_kpoints,
        'trainable': True,
        'init_mode': 'mixed' if (use_prim_ae and com_momentum is not None) else 'closed_shell',
    }
  elif env_type == 'complex_pw_fixed':
    if use_prim_ae and com_momentum is not None:
      raise ValueError(
          'use_primitive_ae_features=True with envelope_type=\'complex_pw_fixed\' '
          'and com_momentum risks annihilating orthogonal momentum sectors; '
          "use envelope_type='complex_pw_trainable' or use_primitive_ae_features=False."
      )
    make_env_fn = 'ferminet.pbc.envelopes.make_complex_plane_wave_envelope'
    make_env_kwargs = {
        'kpoints': mbz_kpoints,
        'trainable': False,
        'init_mode': 'closed_shell',
    }
  elif env_type == 'none':
    if use_prim_ae and com_momentum is not None:
      b_prim = 2.0 * np.pi * np.linalg.inv(prim_lattice)
      frac = com_momentum @ np.linalg.inv(b_prim)
      if not np.allclose(frac, np.rint(frac), atol=1e-7):
        raise ValueError(
            "Incompatible configuration: use_primitive_ae_features=True with "
            "envelope_type='none' has fixed COM momentum 0 and annihilates "
            'nonzero com_momentum sectors.'
        )
    make_env_fn = 'ferminet.envelopes.make_null_envelope'
    make_env_kwargs = {}
  else:
    raise ValueError(
        f"Unsupported envelope_type={scfg.envelope_type!r}; expected "
        "'complex_pw_trainable', 'complex_pw_fixed', or 'none'."
    )

  a_avg_bohr = geometry.average_lattice_period(prim_lattice)
  default_pos_width = float(scfg.move_width_fraction) * a_avg_bohr

  energy_units = str(scfg.energy_units).strip().lower()
  if bool(cfg.optim.get('scale_by_moire_energy', False)):
    energy_units = 'moire'
  if energy_units == 'mev':
    auto_energy_scale = tmd_homobilayer.MEV_TO_HARTREE
  elif energy_units == 'moire':
    m_avg = float(
        np.mean([
            geometry.effective_scalar_mass(mt)
            for mt in per_channel_mass_tensors
        ])
    )
    auto_energy_scale = float(1.0 / (2.0 * m_avg * (a_avg_bohr ** 2)))
  elif energy_units == 'hartree':
    auto_energy_scale = 1.0
  else:
    raise ValueError(
        f"Unsupported energy_units={scfg.energy_units!r}; expected "
        "'mev', 'moire', or 'hartree'."
    )

  with cfg.ignore_type():
    cfg.system.ndim = 2
    cfg.system.electrons = nspins
    cfg.system.molecule = [system.Atom('X', (0.0, 0.0))]
    cfg.system.lattice = sim_lattice.copy()
    cfg.system.make_local_energy_fn = (
        'ferminet.moire.spinor_hamiltonian.local_energy'
    )
    cfg.system.make_local_energy_kwargs = le_kwargs

    scfg.resolved_a1_nm = tuple(float(x) for x in a1_nm)
    scfg.resolved_a2_nm = tuple(float(x) for x in a2_nm)
    scfg.ez_resolved_mv_per_angstrom = float(model.ez_phys_mv_per_angstrom)
    scfg.resolved_ferreira_indices = resolved_ferreira_indices
    scfg.resolved_reference_valley_index = int(ref_v_idx)
    scfg.resolved_reference_ferreira_index = int(
        model.valleys[ref_v_idx].ferreira_index
    )
    scfg.reference_mean_energy_mev = (
        float(model.valleys[ref_v_idx].mean_energy_mev) if sub_ref else 0.0
    )
    scfg.reference_mean_energy_hartree = (
        float(model.valleys[ref_v_idx].mean_energy_hartree) if sub_ref else 0.0
    )
    scfg.valley_mean_energies_mev = tuple(
        float(model.valleys[i].mean_energy_mev) for i in active_valley_indices
    )
    scfg.resolved_k_plus_bohr_inv = tuple(
        tuple(float(x) for x in row) for row in k_plus_arr
    )
    scfg.resolved_k_minus_bohr_inv = tuple(
        tuple(float(x) for x in row) for row in k_minus_arr
    )

    cfg.network.complex = True
    cfg.network.continuous_spin = True
    cfg.network.com_momentum = com_momentum
    cfg.network.com_shifts = com_shifts
    cfg.network.make_feature_layer_fn = (
        'ferminet.pbc.feature_layer.make_pbc_feature_layer'
    )
    cfg.network.make_feature_layer_kwargs = {
        'lattice': sim_lattice.copy(),
        'primitive_lattice': (
            prim_lattice.copy() if use_prim_ae else sim_lattice.copy()
        ),
        'include_r_ae': False,
        'interlayer_distance': 0.0,
        'distance_scale': float(a_avg_bohr),
    }
    cfg.network.make_envelope_fn = make_env_fn
    cfg.network.make_envelope_kwargs = make_env_kwargs

    prev_auto_mw = scfg.get('_auto_move_width', None)
    if (
        cfg.mcmc.move_width is None
        or prev_auto_mw is None
        or np.isclose(float(cfg.mcmc.move_width), float(prev_auto_mw))
    ):
      cfg.mcmc.move_width = default_pos_width
      scfg._auto_move_width = default_pos_width

    prev_auto_es = scfg.get('_auto_energy_scale', None)
    if (
        cfg.optim.energy_scale is None
        or prev_auto_es is None
        or np.isclose(float(cfg.optim.energy_scale), float(prev_auto_es))
    ):
      cfg.optim.energy_scale = auto_energy_scale
      scfg._auto_energy_scale = auto_energy_scale

    if resolve_chern and cfg.observables.chern_polarization is None:
      cfg.observables.chern_polarization = (
          tmd_homobilayer.is_chern_polarization_well_defined(
              prim_lattice, sim_lattice, nspins
          )
      )

  return cfg


def finalize(cfg: ml_collections.ConfigDict) -> ml_collections.ConfigDict:
  """Idempotent finalizer registered as ``cfg.system.set_molecule``."""
  return _configure_tmose2_2x2(cfg, resolve_chern=True)


def get_config() -> ml_collections.ConfigDict:
  """Returns default full 2x2 Fal'ko P-MoSe2 CB Q-valley FermiNet config."""
  cfg = base_config.default()
  cfg.system.ndim = 2
  cfg.system.states = 0
  cfg.system.spinor_moire = ml_collections.ConfigDict(
      {
          'nu': 2.0,
          'supercell_matrix': ((2, 0), (0, 2)),
          'use_lll_primitive_cell': True,
          'unstrained': False,
          'twist_angle_deg': tmose2_continuum.DEFAULT_TWIST_ANGLE_DEG,
          'crystal_rotation_deg': tmose2_continuum.DEFAULT_CRYSTAL_ROTATION_DEG,
          'a1_nm': config_dict.placeholder(tuple),
          'a2_nm': config_dict.placeholder(tuple),
          'spin_polarized': False,
          'two_valley': False,
          'three_valley': False,
          'valley_index': 0,
          'valley_index_q2': 1,
          'valley_index_q3': 2,
          'q1_electrons_per_cell': config_dict.placeholder(float),
          'q2_electrons_per_cell': config_dict.placeholder(float),
          'electrons': config_dict.placeholder(tuple),
          'eta_pinning': 0.0,
          'ez_phys_mv_per_angstrom': config_dict.placeholder(float),
          'ez_top_layer_fraction': 0.5,
          'ez_nu_offset': 0.0,
          'ez_use_cell_area': config_dict.placeholder(bool),
          'fourier_cutoff': 12,
          'grid_n': 64,
          'mass_model': 'hse',
          'deformation_model': 'soc',
          'include_heterostrain_deformation': True,
          'eps_homo_uniaxial': 0.0,
          'phi_homo_deg': 167.256,
          'delta_t_mev': 0.0,
          'delta_t_q2_mev': 0.0,
          'delta_t_q3_mev': 0.0,
          'include_piezo': True,
          'include_ferroelectric': True,
          'deterministic_valley_order': config_dict.placeholder(bool),
          'subtract_reference_mean': True,
          'reference_ferreira_index': config_dict.placeholder(int),
          'include_q_momentum_mismatch': True,
          'q_valley_k_fraction': tmose2_continuum.DEFAULT_Q_VALLEY_K_FRACTION,
          'displacement_field_mev': 0.0,
          'dielectric_constant': tmose2_continuum.DEFAULT_DIELECTRIC_CONSTANT,
          # Set 0.0 for coplanar Coulomb or 0.67 for dynamical finite-d layer-resolved Coulomb.
          'interlayer_distance_nm': 0.0,
          'twist_flux': (0.0, 0.0),
          'include_coulomb': True,
          'include_madelung': True,
          'time_reversal_spin_down': True,
          'ewald_gmax': 100,
          'nlatvec': 1,
          'ewald_alpha': config_dict.placeholder(float),
          'envelope_type': 'complex_pw_trainable',
          'com_momentum_index': config_dict.placeholder(int),
          'com_momentum_xy': config_dict.placeholder(tuple),
          'use_primitive_ae_features': False,
          'move_width_fraction': 0.05,
          'energy_units': 'mev',
          '_auto_move_width': config_dict.placeholder(float),
          '_auto_energy_scale': config_dict.placeholder(float),
      },
      type_safe=False,
  )

  cfg.network.network_type = 'ferminet'
  cfg.network.complex = True
  cfg.network.continuous_spin = True
  cfg.network.determinants = 1
  cfg.network.full_det = False
  cfg.network.jastrow = 'none'
  cfg.network.ferminet.hidden_dims = ((256, 32), (256, 32), (256, 32), (256, 32))

  cfg.pretrain.method = None
  cfg.pretrain.iterations = 0

  cfg.batch_size = 4096
  cfg.optim.objective = 'vmc'
  cfg.optim.optimizer = 'kfac'
  cfg.optim.laplacian = 'folx'
  cfg.optim.iterations = 50000
  cfg.optim.lr.rate = 3.0e-3
  cfg.optim.lr.decay = 1.0
  cfg.optim.lr.delay = 10000.0
  cfg.optim.kfac.damping = 3.0e-4
  cfg.optim.kfac.norm_constraint = 1.0e-3
  cfg.optim.kfac.momentum = 0.0
  cfg.optim.clip_local_energy = 20.0
  cfg.optim.scale_by_moire_energy = False

  cfg.mcmc.burn_in = 1000
  cfg.mcmc.steps = 20
  cfg.mcmc.adapt_frequency = 100
  cfg.mcmc.spin_move_width = 0.5
  cfg.mcmc.spin_move_prob = 0.25
  cfg.mcmc.joint_move_prob = 0.25

  cfg.observables.s2 = False
  cfg.observables.dipole = False
  cfg.observables.density = False
  cfg.observables.layer_pseudospin = True
  with cfg.observables.ignore_type():
    cfg.observables.chern_polarization = config_dict.placeholder(bool)

  cfg.system.set_molecule = finalize
  cfg.config_module = '.tmose2_0deg_cb_2x2'
  return _configure_tmose2_2x2(cfg, resolve_chern=False)
