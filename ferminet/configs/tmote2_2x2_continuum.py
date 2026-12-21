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

"""FermiNet config for the 2x2 continuum model of twisted bilayer MoTe2.

Implements the exact continuum Hamiltonian, continuous-spin neural network,
complex plane-wave envelopes, center-of-mass momentum symmetrization, and
KFAC hyperparameters of:

  X. Li, Y. Chen, B. Li, H. Chen, F. Wu, J. Chen, and W. Ren,
  "Deep Learning Sheds Light on Integer and Fractional Topological Insulators",
  arXiv:2503.11756 (2025), Tables I-III.

Example CLI overrides:
  --config=ferminet/configs/tmote2_2x2_continuum.py \\
  --config.system.spinor_moire.theta_deg=2.0 \\
  --config.system.spinor_moire.cell_type=triangular \\
  --config.system.spinor_moire.supercell="(3, 4)" \\
  --config.system.spinor_moire.filling_num=2 \\
  --config.system.spinor_moire.filling_den=3 \\
  --config.system.spinor_moire.spin_polarized=True
"""

from typing import Optional, Sequence, Tuple

from ferminet import base_config
from ferminet.moire import tmd_homobilayer
from ferminet.utils import system
import ml_collections
from ml_collections import config_dict
import numpy as np


def _resolve_electrons(
    n_cells: int,
    electrons_override: Optional[Sequence[int]],
    filling_num: int,
    filling_den: int,
    spin_polarized: bool,
) -> Tuple[int, int]:
  """Resolves ``(N_up, N_dn)`` from explicit override or filling ``num/den``."""
  if electrons_override is not None:
    if len(electrons_override) != 2:
      raise ValueError(
          'spinor_moire.electrons must be a (N_up, N_dn) pair of integers, '
          f'got {electrons_override!r}.'
      )
    n_up = tmd_homobilayer.require_strict_int(
        electrons_override[0], 'spinor_moire.electrons[0]', min_value=0
    )
    n_dn = tmd_homobilayer.require_strict_int(
        electrons_override[1], 'spinor_moire.electrons[1]', min_value=0
    )
    if (n_up + n_dn) <= 0:
      raise ValueError(
          f'spinor_moire.electrons must have positive total count, got {(n_up, n_dn)}.'
      )
    return (n_up, n_dn)
  num = tmd_homobilayer.require_strict_int(
      filling_num, 'spinor_moire.filling_num', min_value=1
  )
  den = tmd_homobilayer.require_strict_int(
      filling_den, 'spinor_moire.filling_den', min_value=1
  )
  if (n_cells * num) % den != 0:
    raise ValueError(
        f'Filling {num}/{den} is not commensurate with {n_cells} moire cells.'
    )
  n_tot = (n_cells * num) // den
  if spin_polarized:
    return (n_tot, 0)
  if n_tot % 2 != 0:
    raise ValueError(
        f'Spin-unpolarized state (S_z=0) requires even particle count, got '
        f'N={n_tot} ({num}/{den} on {n_cells} moire cells).'
    )
  return (n_tot // 2, n_tot // 2)


def _fixed_envelope_determinant_momenta(
    mbz_kpoints: np.ndarray,
    nspins: Tuple[int, int],
    *,
    env_type: str,
    full_det: bool,
    determinants: int,
) -> list[np.ndarray]:
  """Computes the exact COM momentum of each determinant for a fixed/null envelope."""
  if env_type == 'none':
    return [np.zeros(2, dtype=np.float64)]
  nk = mbz_kpoints.shape[0]
  n_tot = sum(nspins)
  momenta = []
  for det_idx in range(determinants):
    if full_det:
      cols = np.arange(det_idx * n_tot, (det_idx + 1) * n_tot) % nk
      momenta.append(np.sum(mbz_kpoints[cols], axis=0))
    else:
      k_sum = np.zeros(2, dtype=np.float64)
      for n_ch in nspins:
        if n_ch > 0:
          cols = np.arange(det_idx * n_ch, (det_idx + 1) * n_ch) % nk
          k_sum = k_sum + np.sum(mbz_kpoints[cols], axis=0)
      momenta.append(k_sum)
  return momenta


def _configure_tmote2_2x2(
    cfg: ml_collections.ConfigDict,
    *,
    resolve_chern: bool = True,
) -> ml_collections.ConfigDict:
  """Populates lattice, 2x2 Hamiltonian kwargs, envelope, and features."""
  scfg = cfg.system.spinor_moire
  if len(scfg.supercell) != 2:
    raise ValueError(
        f'spinor_moire.supercell must be a pair of positive integers, got '
        f'{scfg.supercell!r}.'
    )
  supercell = (
      tmd_homobilayer.require_strict_int(
          scfg.supercell[0], 'spinor_moire.supercell[0]', min_value=1
      ),
      tmd_homobilayer.require_strict_int(
          scfg.supercell[1], 'spinor_moire.supercell[1]', min_value=1
      ),
  )
  twist_flux = tuple(float(x) for x in scfg.twist_flux)

  model = tmd_homobilayer.build_tmd_homobilayer_model(
      preset=str(scfg.preset),
      theta_deg=float(scfg.theta_deg),
      supercell=supercell,
      cell_type=str(scfg.cell_type),
      supercell_matrix=scfg.supercell_matrix,
      a0_nm=scfg.a0_nm,
      mass=scfg.mass,
      v_mev=scfg.v_mev,
      w_mev=scfg.w_mev,
      delta_deg=scfg.delta_deg,
      v2_mev=scfg.v2_mev,
      w2_mev=scfg.w2_mev,
      delta2_deg=scfg.delta2_deg,
      displacement_field_mev=float(scfg.displacement_field_mev),
      dielectric_constant=scfg.dielectric_constant,
      interlayer_distance_nm=float(scfg.interlayer_distance_nm),
      twist_flux=twist_flux,
  )

  nspins = _resolve_electrons(
      n_cells=model.num_moire_cells,
      electrons_override=scfg.electrons,
      filling_num=scfg.filling_num,
      filling_den=scfg.filling_den,
      spin_polarized=bool(scfg.spin_polarized),
  )

  le_kwargs = model.local_energy_kwargs(
      ewald_gmax=tmd_homobilayer.require_strict_int(
          scfg.ewald_gmax, 'spinor_moire.ewald_gmax', min_value=1
      ),
      nlatvec=tmd_homobilayer.require_strict_int(
          scfg.nlatvec, 'spinor_moire.nlatvec', min_value=0
      ),
      ewald_alpha=scfg.ewald_alpha,
      include_coulomb=bool(scfg.include_coulomb),
      include_madelung=bool(scfg.include_madelung),
      time_reversal_spin_down=bool(scfg.time_reversal_spin_down),
  )

  # Resolve supercell mBZ k-points for complex plane-wave envelopes.
  mbz_kpoints = tmd_homobilayer.make_supercell_mbz_kpoints(
      model.primitive_lattice_bohr, model.sim_lattice_bohr
  )

  # Optional k_p center-of-mass translation symmetrization (Li et al. Eq. (9)).
  # Accept at most one of:
  #   - com_momentum_xy = (kx, ky): unambiguous supercell momentum coordinates
  #     k = kx G_1 + ky G_2 folded into 1st mBZ (works on every supercell).
  #   - com_momentum_paper_index: Li et al. SI Fig. 2 & Tables VI-VII linear
  #     index k_paper = kx + N_1 * ky (for diagonal triangular N_1 x N_2 cells).
  #   - com_momentum_index: index into make_supercell_mbz_kpoints (sorted by
  #     ascending norm, then polar angle).
  com_idx = scfg.get('com_momentum_index', None)
  com_xy = scfg.get('com_momentum_xy', None)
  com_paper = scfg.get('com_momentum_paper_index', None)
  n_com_specs = sum(x is not None for x in (com_idx, com_xy, com_paper))
  if n_com_specs > 1:
    raise ValueError(
        'Specify at most one of spinor_moire.com_momentum_xy, '
        'spinor_moire.com_momentum_paper_index, or '
        'spinor_moire.com_momentum_index.'
    )

  com_momentum = None
  com_shifts = None
  if com_xy is not None:
    com_momentum = tmd_homobilayer.resolve_com_momentum_xy(
        model.primitive_lattice_bohr, model.sim_lattice_bohr, com_xy
    )
    com_shifts = tmd_homobilayer.make_supercell_primitive_shifts(
        model.primitive_lattice_bohr, model.sim_lattice_bohr
    )
  elif com_paper is not None:
    com_momentum, _ = tmd_homobilayer.resolve_com_momentum_paper_index(
        model.primitive_lattice_bohr, model.sim_lattice_bohr, com_paper
    )
    com_shifts = tmd_homobilayer.make_supercell_primitive_shifts(
        model.primitive_lattice_bohr, model.sim_lattice_bohr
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
        model.primitive_lattice_bohr, model.sim_lattice_bohr
    )

  use_prim_ae = bool(scfg.use_primitive_ae_features)
  env_type = str(scfg.envelope_type).strip().lower()
  if env_type == 'complex_pw_trainable':
    # When primitive-lattice features are combined with COM projection, a pure
    # closed-shell initial envelope has definite COM momentum K_0 and projects
    # to ~1e-16 in every other sector. Use 'mixed' initialization so all
    # momentum sectors carry O(1) initial amplitude.
    env_init_mode = (
        'mixed' if (use_prim_ae and com_momentum is not None) else 'closed_shell'
    )
    make_env_fn = 'ferminet.pbc.envelopes.make_complex_plane_wave_envelope'
    make_env_kwargs = {
        'kpoints': mbz_kpoints,
        'trainable': True,
        'init_mode': env_init_mode,
    }
  elif env_type in ('complex_pw_fixed', 'none'):
    if use_prim_ae and com_momentum is not None:
      # Primitive-lattice spatial features are invariant under simultaneous
      # primitive shifts, so a fixed/null envelope has rigid COM momentum K_0.
      # Reject projecting onto an orthogonal momentum sector (identically 0).
      b_prim = 2.0 * np.pi * np.linalg.inv(model.primitive_lattice_bohr)
      b_prim_inv = np.linalg.inv(b_prim)
      effective_full_det = bool(cfg.network.get('full_det', False)) or (
          str(cfg.network.get('network_type', 'ferminet')).lower() == 'psiformer'
      )
      num_dets = tmd_homobilayer.require_strict_int(
          cfg.network.get('determinants', 1), 'network.determinants', min_value=1
      )
      det_momenta = _fixed_envelope_determinant_momenta(
          mbz_kpoints,
          nspins,
          env_type=env_type,
          full_det=effective_full_det,
          determinants=num_dets,
      )
      matches_sector = any(
          np.allclose(
              (k0 - com_momentum) @ b_prim_inv,
              np.rint((k0 - com_momentum) @ b_prim_inv),
              atol=1e-7,
          )
          for k0 in det_momenta
      )
      if not matches_sector:
        raise ValueError(
            f'Incompatible configuration: use_primitive_ae_features=True with '
            f'envelope_type={env_type!r} fixes the unprojected wavefunction '
            'to a definite COM momentum that is orthogonal to the requested '
            'com_momentum sector, identically annihilating the projected '
            'wavefunction. Set use_primitive_ae_features=False (recommended, '
            "matching Li et al. 2025) or envelope_type='complex_pw_trainable'."
        )
    if env_type == 'complex_pw_fixed':
      make_env_fn = 'ferminet.pbc.envelopes.make_complex_plane_wave_envelope'
      make_env_kwargs = {
          'kpoints': mbz_kpoints,
          'trainable': False,
          'init_mode': 'closed_shell',
      }
    else:
      make_env_fn = 'ferminet.envelopes.make_null_envelope'
      make_env_kwargs = {}
  else:
    raise ValueError(
        f"Unsupported envelope_type={scfg.envelope_type!r}; expected "
        "'complex_pw_trainable', 'complex_pw_fixed', or 'none'."
    )

  # Scale MCMC spatial move width proportionally to a_M (default 0.05 * a_M;
  # Li et al. Table II uses 0.02 in fractional supercell units) unless the
  # user overrode cfg.mcmc.move_width.
  default_pos_width = float(scfg.move_width_fraction) * model.a_m_bohr

  # Energy scale: 'mev' logs loss directly in meV (matching Li et al. tables),
  # 'moire' uses hbar^2 / (2 m* a_M^2), 'hartree' uses 1.0 (unscaled).
  # If the user explicitly enabled cfg.optim.scale_by_moire_energy without
  # setting an explicit cfg.optim.energy_scale, use the moire energy scale.
  energy_units = str(scfg.energy_units).strip().lower()
  if bool(cfg.optim.get('scale_by_moire_energy', False)):
    energy_units = 'moire'
  if energy_units == 'mev':
    auto_energy_scale = tmd_homobilayer.MEV_TO_HARTREE
  elif energy_units == 'moire':
    auto_energy_scale = float(1.0 / (2.0 * model.mass * (model.a_m_bohr ** 2)))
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
    # Single zero-charge ghost atom at the origin -> uniform fractional cell
    # walker initialization and r_ae = r_i for periodic features & envelopes.
    cfg.system.molecule = [system.Atom('X', (0.0, 0.0))]
    cfg.system.lattice = model.sim_lattice_bohr.copy()
    cfg.system.make_local_energy_fn = (
        'ferminet.moire.spinor_hamiltonian.local_energy'
    )
    cfg.system.make_local_energy_kwargs = le_kwargs

    cfg.network.complex = True
    cfg.network.continuous_spin = True
    cfg.network.com_momentum = com_momentum
    cfg.network.com_shifts = com_shifts
    # Use supercell lattice for 1e and 2e periodic features (matching DeepSolid
    # supercell translational symmetry, Li et al. SI Sec. III Eq. (4)-(5)),
    # rescaled by a_M so periodic distances are O(1).
    cfg.network.make_feature_layer_fn = (
        'ferminet.pbc.feature_layer.make_pbc_feature_layer'
    )
    cfg.network.make_feature_layer_kwargs = {
        'lattice': model.sim_lattice_bohr.copy(),
        'primitive_lattice': (
            model.primitive_lattice_bohr.copy()
            if bool(scfg.use_primitive_ae_features)
            else model.sim_lattice_bohr.copy()
        ),
        'include_r_ae': False,
        'interlayer_distance': 0.0,
        'distance_scale': float(model.a_m_bohr),
    }
    cfg.network.make_envelope_fn = make_env_fn
    cfg.network.make_envelope_kwargs = make_env_kwargs

    # Preserve explicit user override of move_width across double-resolve.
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

    # Auto-resolve nullable cfg.observables.chern_polarization (None -> auto):
    # enabled ONLY for integer per-spin fillings (N_alpha % N_cell == 0) when
    # resolve_chern=True (during base_config.resolve / finalize). Any explicit
    # bool (True or False) set by the user is NEVER overwritten.
    if resolve_chern and cfg.observables.chern_polarization is None:
      cfg.observables.chern_polarization = (
          tmd_homobilayer.is_chern_polarization_well_defined(
              model.primitive_lattice_bohr, model.sim_lattice_bohr, nspins
          )
      )

  return cfg


def finalize(cfg: ml_collections.ConfigDict) -> ml_collections.ConfigDict:
  """Idempotent finalizer registered as ``cfg.system.set_molecule``."""
  return _configure_tmote2_2x2(cfg, resolve_chern=True)


def get_config() -> ml_collections.ConfigDict:
  """Returns default FermiNet config for 2x2 twisted bilayer MoTe2 (FCI n=-2/3)."""
  cfg = base_config.default()

  cfg.system.ndim = 2
  cfg.system.states = 0
  cfg.system.spinor_moire = ml_collections.ConfigDict(
      {
          'preset': 'tmote2_reddy2023',
          'theta_deg': 2.0,
          'cell_type': 'triangular',
          'supercell': (3, 4),
          'supercell_matrix': config_dict.placeholder(tuple),
          'filling_num': 2,
          'filling_den': 3,
          'spin_polarized': True,
          'electrons': config_dict.placeholder(tuple),
          'a0_nm': config_dict.placeholder(float),
          'mass': config_dict.placeholder(float),
          'v_mev': config_dict.placeholder(float),
          'w_mev': config_dict.placeholder(float),
          'delta_deg': config_dict.placeholder(float),
          'v2_mev': config_dict.placeholder(float),
          'w2_mev': config_dict.placeholder(float),
          'delta2_deg': config_dict.placeholder(float),
          'displacement_field_mev': 0.0,
          'dielectric_constant': config_dict.placeholder(float),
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
          'com_momentum_paper_index': config_dict.placeholder(int),
          'use_primitive_ae_features': False,
          'move_width_fraction': 0.05,
          'energy_units': 'mev',
          '_auto_move_width': config_dict.placeholder(float),
          '_auto_energy_scale': config_dict.placeholder(float),
      },
      type_safe=False,
  )

  # Network defaults matching Li et al. (arXiv:2503.11756) SI Table II.
  cfg.network.network_type = 'ferminet'
  cfg.network.complex = True
  cfg.network.continuous_spin = True
  cfg.network.determinants = 1
  cfg.network.full_det = False
  cfg.network.jastrow = 'none'
  cfg.network.ferminet.hidden_dims = ((256, 32), (256, 32), (256, 32), (256, 32))

  # Pretraining disabled (random init with uniform positions and continuous spins).
  cfg.pretrain.method = None
  cfg.pretrain.iterations = 0

  # Optimization defaults matching Li et al. SI Table II.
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

  # MCMC defaults matching Li et al. SI Table II, with independent pos-only
  # (50%), spin-only (25%), and joint (25%) sweeps so spatial and angular widths
  # adapt without spin rejection collapsing width_pos.
  cfg.mcmc.burn_in = 1000
  cfg.mcmc.steps = 20
  cfg.mcmc.adapt_frequency = 100
  cfg.mcmc.spin_move_width = 0.5
  cfg.mcmc.spin_move_prob = 0.25
  cfg.mcmc.joint_move_prob = 0.25

  # Observables: disable molecular observables, enable layer pseudospin.
  # Leave chern_polarization=None (automatic) until finalize()/resolve(), where
  # it resolves to True for integer per-spin fillings and False for fractional
  # per-spin fillings without ever overwriting an explicit user bool override.
  cfg.observables.s2 = False
  cfg.observables.dipole = False
  cfg.observables.density = False
  cfg.observables.layer_pseudospin = True
  with cfg.observables.ignore_type():
    cfg.observables.chern_polarization = config_dict.placeholder(bool)

  cfg.system.set_molecule = finalize
  cfg.config_module = '.tmote2_2x2_continuum'
  return _configure_tmote2_2x2(cfg, resolve_chern=False)


def build_preset_config(
    phase: str = 'fci_2_3',
    *,
    theta_deg: float = 2.0,
    spin_polarized: Optional[bool] = None,
    com_momentum_index: Optional[int] = None,
    com_momentum_xy: Optional[Tuple[int, int]] = None,
    com_momentum_paper_index: Optional[int] = None,
) -> ml_collections.ConfigDict:
  """Builds a ready-to-run config matching a specific setup in Li et al. (2025).

  Supported ``phase`` presets:
    - ``'n1_fm'`` / ``'n1_unpol'``: n = -1 on 3x3 rectangular cell (18 holes,
      Table III & IV; closed-shell fixed or trainable envelope).
    - ``'n2_z2'`` / ``'n2_fm'``: n = -2 on 3x3 triangular cell (18 holes,
      Table III & IV).
    - ``'fci_2_3'``: n = -2/3 FCI on 3x4 triangular cell (8 holes, Table VI;
      three FCI ground states sit at ``com_momentum_paper_index = 0, 1, 2``,
      equivalently ``com_momentum_xy = (0, 0), (1, 0), (2, 0)``).
    - ``'fci_3_5'``: n = -3/5 FCI on 3x5 triangular cell (9 holes, Table VII).
    - ``'cdw_1_3_27'``: n = -1/3 on 3sqrt(3)x3sqrt(3) cell (9 holes, Table VIII).
    - ``'cdw_1_3_36'``: n = -1/3 on 6x6 triangular cell (12 holes, Table IX).
  """
  cfg = get_config()
  scfg = cfg.system.spinor_moire
  key = phase.strip().lower()
  scfg.theta_deg = float(theta_deg)

  if key in ('n1_fm', 'n1_unpol'):
    scfg.cell_type = 'rectangular'
    scfg.supercell = (3, 3)
    scfg.filling_num = 1
    scfg.filling_den = 1
    scfg.spin_polarized = (key == 'n1_fm') if spin_polarized is None else bool(spin_polarized)
    # n1_fm has 18 orbitals filling all 18 mBZ k-points (closed shell), whereas
    # n1_unpol has 9 orbitals per spin out of 18 mBZ k-points (half-filled per
    # spin channel, so a trainable mBZ combination preserves inversion symmetry).
    scfg.envelope_type = (
        'complex_pw_fixed' if scfg.spin_polarized else 'complex_pw_trainable'
    )
  elif key in ('n2_z2', 'n2_fm'):
    scfg.cell_type = 'triangular'
    scfg.supercell = (3, 3)
    scfg.filling_num = 2
    scfg.filling_den = 1
    scfg.spin_polarized = (key == 'n2_fm') if spin_polarized is None else bool(spin_polarized)
    scfg.envelope_type = 'complex_pw_fixed'
  elif key == 'fci_2_3':
    scfg.cell_type = 'triangular'
    scfg.supercell = (3, 4)
    scfg.filling_num = 2
    scfg.filling_den = 3
    scfg.spin_polarized = True if spin_polarized is None else bool(spin_polarized)
    scfg.envelope_type = 'complex_pw_trainable'
  elif key == 'fci_3_5':
    scfg.cell_type = 'triangular'
    scfg.supercell = (3, 5)
    scfg.filling_num = 3
    scfg.filling_den = 5
    scfg.spin_polarized = True if spin_polarized is None else bool(spin_polarized)
    scfg.envelope_type = 'complex_pw_trainable'
  elif key == 'cdw_1_3_27':
    scfg.cell_type = 'sqrt3'
    scfg.supercell = (3, 3)
    scfg.filling_num = 1
    scfg.filling_den = 3
    scfg.spin_polarized = True if spin_polarized is None else bool(spin_polarized)
    scfg.envelope_type = 'complex_pw_trainable'
  elif key == 'cdw_1_3_36':
    scfg.cell_type = 'triangular'
    scfg.supercell = (6, 6)
    scfg.filling_num = 1
    scfg.filling_den = 3
    scfg.spin_polarized = True if spin_polarized is None else bool(spin_polarized)
    scfg.envelope_type = 'complex_pw_trainable'
  else:
    raise ValueError(
        f'Unknown phase preset {phase!r}; expected one of '
        "'n1_fm', 'n1_unpol', 'n2_z2', 'n2_fm', 'fci_2_3', 'fci_3_5', "
        "'cdw_1_3_27', 'cdw_1_3_36'."
    )

  if com_momentum_index is not None:
    scfg.com_momentum_index = tmd_homobilayer.require_strict_int(
        com_momentum_index, 'com_momentum_index', min_value=0
    )
  if com_momentum_xy is not None:
    if len(com_momentum_xy) != 2:
      raise ValueError(
          f'com_momentum_xy must be a (kx, ky) pair, got {com_momentum_xy!r}.'
      )
    scfg.com_momentum_xy = (
        tmd_homobilayer.require_strict_int(
            com_momentum_xy[0], 'com_momentum_xy[0]'
        ),
        tmd_homobilayer.require_strict_int(
            com_momentum_xy[1], 'com_momentum_xy[1]'
        ),
    )
  if com_momentum_paper_index is not None:
    scfg.com_momentum_paper_index = tmd_homobilayer.require_strict_int(
        com_momentum_paper_index, 'com_momentum_paper_index', min_value=0
    )
  return _configure_tmote2_2x2(cfg, resolve_chern=False)
