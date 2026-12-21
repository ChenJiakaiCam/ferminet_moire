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

"""Comprehensive tests for 2x2 layer-pseudospin moire Hamiltonians and continuous-spin VMC."""

import contextlib
import csv
import inspect
import itertools
import os
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
from ferminet import base_config
from ferminet import checkpoint
from ferminet import constants
from ferminet import envelopes
from ferminet import loss as qmc_loss
from ferminet import mcmc
from ferminet import networks
from ferminet import observables
from ferminet import psiformer
from ferminet import train
from ferminet.configs import tmose2_0deg_cb_2x2
from ferminet.configs import tmote2_2x2_continuum
from ferminet.moire import ewald
from ferminet.moire import geometry
from ferminet.moire import spinor_hamiltonian
from ferminet.moire import tmd_homobilayer
from ferminet.moire import tmose2_continuum
from ferminet.moire import uhf_pretrain
from ferminet.pbc import envelopes as pbc_envelopes
from ferminet.pbc import feature_layer as pbc_feature_layer
import jax
import jax.numpy as jnp
import numpy as np


@contextlib.contextmanager
def _enable_x64():
  prev = jax.config.jax_enable_x64
  jax.config.update('jax_enable_x64', True)
  try:
    yield
  finally:
    jax.config.update('jax_enable_x64', prev)


def _extract_discrete_spinor_amplitudes(signed_net, params, pos, atoms, charges, n):
  """Projects Psi(R, S) onto its exact 2^N discrete layer components Psi_tau(R).

  Also returns the maximum amplitude of any unphysical Fourier mode (k not in
  {+1, -1}) across all 4^N grid points s_i in {0, pi/2, pi, 3*pi/2} to verify
  strict membership in the physical spinor subspace span{e^{+is}, e^{-is}}.
  """
  grid_s = np.array([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi], dtype=np.float64)
  vals = np.zeros((4,) * n, dtype=np.complex128)
  for idx in itertools.product(range(4), repeat=n):
    s = jnp.asarray([grid_s[k] for k in idx], dtype=pos.dtype)
    ph, la = signed_net(params, pos, s, atoms, charges)
    vals[idx] = np.exp(float(la) + 1j * float(ph))

  # Exact 4-point DFT along every spin axis:
  # fftn(vals)[m] / 4^N = (1/4^N) sum f(s) e^{-i m.s}, so:
  #   m=1 extracts coeff of e^{+is} (bottom, tau=0),
  #   m=3 extracts coeff of e^{-is} (top, tau=1),
  #   m=0 and m=2 are unphysical Fourier modes!
  coeffs = np.fft.fftn(vals) / (4 ** n)
  psi_discrete = np.zeros((2,) * n, dtype=np.complex128)
  unphysical_max = 0.0
  for m_idx in itertools.product(range(4), repeat=n):
    amp = coeffs[m_idx]
    if all(m in (1, 3) for m in m_idx):
      tau_idx = tuple(0 if m == 1 else 1 for m in m_idx)
      psi_discrete[tau_idx] = amp
    else:
      unphysical_max = max(unphysical_max, abs(amp))
  return psi_discrete, unphysical_max


def _brute_force_discrete_local_energy(
    signed_net,
    params,
    pos,
    spins,
    atoms,
    charges,
    model: tmd_homobilayer.TMDHomobilayerModel,
    nspins,
    *,
    include_coulomb: bool = True,
    include_madelung: bool = True,
    ewald_gmax: int = 30,
    nlatvec: int = 1,
):
  """Evaluates <R, S | H | Psi> / <R, S | Psi> directly in the 2^N discrete basis."""
  n = sum(nspins)
  n_up = nspins[0]
  grid_s = np.array([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi], dtype=np.float64)

  # Build callable returning Psi_tau(R) for a fixed tau in {0, 1}^N via exact
  # 2-point projection:
  #   Psi_b = 0.5 * (Psi(s=0) - i Psi(s=pi/2))
  #   Psi_t = 0.5 * (Psi(s=0) + i Psi(s=pi/2))
  def _psi_component_re_im(p, tau_tuple):
    acc = 0.0 + 0.0j
    for bits in itertools.product((0, 1), repeat=n):
      s_vec = jnp.asarray([0.0 if b == 0 else 0.5 * jnp.pi for b in bits], dtype=p.dtype)
      ph, la = signed_net(params, p, s_vec, atoms, charges)
      val = jnp.exp(la) * (jnp.cos(ph) + 1.0j * jnp.sin(ph))
      weight = 1.0 + 0.0j
      for b, t in zip(bits, tau_tuple):
        if b == 0:
          weight = weight * 0.5
        else:
          weight = weight * (-0.5j if t == 0 else 0.5j)
      acc = acc + weight * val
    return acc

  psi_tau = {}
  h_psi_tau = {}
  coords_np = np.asarray(pos, dtype=np.float64).reshape(n, 2)
  g_all = model.g_first_shell_bohr_inv
  g_intra_1 = g_all[[0, 2, 4]]
  g_intra_2, g_tunnel_2 = tmd_homobilayer.moire_second_shell_gvectors(g_all)
  g_t1 = np.stack([np.zeros(2), g_all[1], g_all[2]], axis=0)

  # Single-particle potential arrays at coords_np.
  delta_b = np.full(n, 0.5 * model.displacement_field_hartree, dtype=np.float64)
  delta_t = np.full(n, -0.5 * model.displacement_field_hartree, dtype=np.float64)
  delta_b += -2.0 * model.v_hartree * np.sum(
      np.cos(coords_np @ g_intra_1.T + model.delta_rad), axis=-1
  )
  delta_t += -2.0 * model.v_hartree * np.sum(
      np.cos(coords_np @ g_intra_1.T - model.delta_rad), axis=-1
  )
  if model.v2_hartree != 0.0:
    delta_b += -2.0 * model.v2_hartree * np.sum(
        np.cos(coords_np @ g_intra_2.T + model.delta2_rad), axis=-1
    )
    delta_t += -2.0 * model.v2_hartree * np.sum(
        np.cos(coords_np @ g_intra_2.T - model.delta2_rad), axis=-1
    )

  delta_T = model.w_hartree * np.sum(np.exp(1j * (coords_np @ g_t1.T)), axis=-1)
  if model.w2_hartree != 0.0:
    delta_T += model.w2_hartree * np.sum(
        np.exp(1j * (coords_np @ g_tunnel_2.T)), axis=-1
    )
  for i in range(n_up, n):
    delta_T[i] = np.conj(delta_T[i])

  # Precompute coplanar Ewald and optional layer-resolved pair diff.
  if include_coulomb:
    ew_cop = ewald.BilayerEwaldSum(
        lattice=model.sim_lattice_bohr,
        nspins=(n, 0),
        interlayer_distance=0.0,
        dielectric_constant=model.dielectric_constant,
        ewald_gmax=ewald_gmax,
        nlatvec=nlatvec,
        include_capacitor=False,
        allow_charged_capacitor=True,
        same_charge_valleys=True,
    )
    u_cop = float(ew_cop.energy(pos))
    if not include_madelung:
      ew_1 = ewald.BilayerEwaldSum(
          lattice=model.sim_lattice_bohr,
          nspins=(1, 0),
          interlayer_distance=0.0,
          dielectric_constant=model.dielectric_constant,
          ewald_gmax=ewald_gmax,
          nlatvec=nlatvec,
          include_capacitor=False,
          allow_charged_capacitor=True,
          same_charge_valleys=True,
      )
      u_cop -= n * float(ew_1.energy(np.zeros(2)))
    if model.interlayer_distance_bohr > 0.0 and n > 1:
      dv_fn = spinor_hamiltonian._make_layer_resolved_coulomb_diff_fn(
          lattice=model.sim_lattice_bohr,
          interlayer_distance=model.interlayer_distance_bohr,
          dielectric_constant=model.dielectric_constant,
          ewald_gmax=ewald_gmax,
          nlatvec=nlatvec,
          ewald_alpha=None,
      )
      dv_mat = np.asarray(dv_fn(jnp.asarray(coords_np)), dtype=np.float64)
    else:
      dv_mat = None
  else:
    u_cop = 0.0
    dv_mat = None

  for tau in itertools.product((0, 1), repeat=n):
    re_fn = lambda p, _tau=tau: jnp.real(_psi_component_re_im(p, _tau))
    im_fn = lambda p, _tau=tau: jnp.imag(_psi_component_re_im(p, _tau))
    val = complex(re_fn(pos)) + 1j * complex(im_fn(pos))
    g = np.asarray(jax.grad(re_fn)(pos)) + 1j * np.asarray(jax.grad(im_fn)(pos))
    h = np.asarray(jax.hessian(re_fn)(pos)) + 1j * np.asarray(jax.hessian(im_fn)(pos))
    lap = np.trace(h)
    k_vec = []
    for i, t in enumerate(tau):
      sgn = 1.0 if i < n_up else -1.0
      k_l = sgn * (model.k_plus_bohr_inv if t == 0 else model.k_minus_bohr_inv)
      k_vec.append(k_l - model.twist_momentum_bohr_inv)
    k_flat = np.concatenate(k_vec)
    t_val = (-lap + 2j * np.dot(k_flat, g) + np.dot(k_flat, k_flat) * val) / (2.0 * model.mass)
    v_diag = sum(delta_b[i] if t == 0 else delta_t[i] for i, t in enumerate(tau))
    u_tau = u_cop
    if dv_mat is not None:
      for i in range(n):
        for j in range(i + 1, n):
          if tau[i] != tau[j]:
            u_tau += dv_mat[i, j]
    psi_tau[tau] = val
    h_psi_tau[tau] = t_val + (v_diag + u_tau) * val

  # Add off-diagonal interlayer tunneling.
  for tau in itertools.product((0, 1), repeat=n):
    for i, t in enumerate(tau):
      tau_flip = list(tau)
      tau_flip[i] = 1 - t
      tau_flip_t = tuple(tau_flip)
      hop = delta_T[i] if t == 0 else np.conj(delta_T[i])
      h_psi_tau[tau] += hop * psi_tau[tau_flip_t]

  # Contract with continuous-spin basis prod_i exp(+-i s_i).
  s_np = np.asarray(spins, dtype=np.float64)
  eb = np.exp(1j * s_np)
  et = np.exp(-1j * s_np)
  num = 0.0 + 0.0j
  den = 0.0 + 0.0j
  for tau in itertools.product((0, 1), repeat=n):
    w = 1.0 + 0.0j
    for i, t in enumerate(tau):
      w *= eb[i] if t == 0 else et[i]
    num += h_psi_tau[tau] * w
    den += psi_tau[tau] * w
  return num / den


class TMDHomobilayerModelTest(parameterized.TestCase):
  """Tests 2x2 continuum model geometry, band structure, Chern number, and Ewald."""

  def test_reciprocal_vectors_kpoints_and_second_shells(self):
    model = tmd_homobilayer.build_tmd_homobilayer_model(theta_deg=2.0)
    a_m = model.a_m_bohr
    g_expected = np.array([
        (4.0 * np.pi / (np.sqrt(3.0) * a_m))
        * np.array([np.cos(np.pi * i / 3.0), np.sin(np.pi * i / 3.0)])
        for i in range(6)
    ])
    np.testing.assert_allclose(model.g_first_shell_bohr_inv, g_expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        model.k_plus_bohr_inv,
        (g_expected[0] + g_expected[1]) / 3.0,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        model.k_minus_bohr_inv,
        (g_expected[0] + g_expected[5]) / 3.0,
        rtol=1e-13,
    )
    # Verify 2nd-shell C3 symmetry & exact norms.
    g_intra_2, g_tunnel_2 = tmd_homobilayer.moire_second_shell_gvectors(
        model.g_first_shell_bohr_inv
    )
    g1_norm = np.linalg.norm(g_expected[0])
    kp_norm = np.linalg.norm(model.k_plus_bohr_inv)
    np.testing.assert_allclose(np.sum(g_intra_2, axis=0), 0.0, atol=1e-13)
    np.testing.assert_allclose(
        np.linalg.norm(g_intra_2, axis=-1), np.sqrt(3.0) * g1_norm, rtol=1e-13
    )
    dk = model.k_plus_bohr_inv - model.k_minus_bohr_inv
    q2 = g_tunnel_2 - dk[None, :]
    np.testing.assert_allclose(np.sum(q2, axis=0), 0.0, atol=1e-13)
    np.testing.assert_allclose(
        np.linalg.norm(q2, axis=-1), 2.0 * kp_norm, rtol=1e-13
    )

  @parameterized.named_parameters(
      ('3x4_table_vi', 'triangular', (3, 4), -17.235714),
      ('3x5_table_vii', 'triangular', (3, 5), -15.10449),
      ('3sqrt3_table_viii', 'sqrt3', (3, 3), -11.57837),
      ('6x6_table_ix', 'triangular', (6, 6), -10.027165),
  )
  def test_madelung_constants_match_li2025_tables(
      self, cell_type, supercell, expected_vm_mev
  ):
    with _enable_x64():
      model = tmd_homobilayer.build_tmd_homobilayer_model(
          theta_deg=2.0, cell_type=cell_type, supercell=supercell
      )
      ew = ewald.BilayerEwaldSum(
          lattice=model.sim_lattice_bohr,
          nspins=(1, 0),
          interlayer_distance=0.0,
          dielectric_constant=model.dielectric_constant,
          ewald_gmax=100,
          nlatvec=2,
          include_capacitor=False,
          allow_charged_capacitor=True,
          same_charge_valleys=True,
      )
      vm_mev = 2.0 * float(ew.energy(jnp.zeros(2))) * tmd_homobilayer.HARTREE_TO_MEV
      self.assertAlmostEqual(vm_mev, expected_vm_mev, places=4)

  def test_single_particle_bands_time_reversal_and_chern_numbers(self):
    model = tmd_homobilayer.build_tmd_homobilayer_model(theta_deg=2.0)
    k_pts = np.stack(
        [
            np.zeros(2),
            model.k_plus_bohr_inv,
            0.5 * model.g_first_shell_bohr_inv[0],
            model.k_minus_bohr_inv,
        ],
        axis=0,
    )
    e_up, _, _ = tmd_homobilayer.solve_single_particle_bands(
        model, k_pts, spin='up', pw_cutoff=5, num_bands=4
    )
    e_dn, _, _ = tmd_homobilayer.solve_single_particle_bands(
        model, -k_pts, spin='down', pw_cutoff=5, num_bands=4
    )
    # Exact time-reversal symmetry E_up(k) == E_dn(-k).
    np.testing.assert_allclose(e_up, e_dn, rtol=1e-12, atol=1e-12)
    # Lowest band at theta=2 deg is flat (~1.8 meV bandwidth) around -27 meV.
    e_up_mev = e_up * tmd_homobilayer.HARTREE_TO_MEV
    self.assertLess(np.ptp(e_up_mev[:, 0]), 2.5)
    self.assertAlmostEqual(e_up_mev[0, 0], -25.929, places=2)
    self.assertAlmostEqual(e_up_mev[1, 0], -27.736, places=2)
    # Opposite quantized Chern numbers for spin-up and spin-down lowest band.
    c_up = tmd_homobilayer.compute_single_band_chern_number(
        model, spin='up', band_index=0, nk=10, pw_cutoff=4
    )
    c_dn = tmd_homobilayer.compute_single_band_chern_number(
        model, spin='down', band_index=0, nk=10, pw_cutoff=4
    )
    self.assertAlmostEqual(c_up, 1.0, places=5)
    self.assertAlmostEqual(c_dn, -1.0, places=5)

  def test_supercell_mbz_kpoints_and_primitive_shifts(self):
    for cell_type, supercell, expected_n in (
        ('triangular', (3, 4), 12),
        ('rectangular', (3, 3), 18),
        ('sqrt3', (3, 3), 27),
    ):
      model = tmd_homobilayer.build_tmd_homobilayer_model(
          theta_deg=2.0, cell_type=cell_type, supercell=supercell
      )
      self.assertEqual(model.num_moire_cells, expected_n)
      kpts = tmd_homobilayer.make_supercell_mbz_kpoints(
          model.primitive_lattice_bohr, model.sim_lattice_bohr
      )
      shifts = tmd_homobilayer.make_supercell_primitive_shifts(
          model.primitive_lattice_bohr, model.sim_lattice_bohr
      )
      self.assertEqual(kpts.shape, (expected_n, 2))
      self.assertEqual(shifts.shape, (expected_n, 2))
      # Every k in mBZ satisfies exp(i k . L) == 1 for supercell vectors L.
      kl = (kpts @ model.sim_lattice_bohr) / (2.0 * np.pi)
      np.testing.assert_allclose(kl, np.round(kl), atol=1e-10)
      # First shift is origin (0, 0).
      np.testing.assert_allclose(shifts[0], np.zeros(2), atol=1e-12)


class ExactZeroVarianceAndDiscreteEquivalenceTest(parameterized.TestCase):
  """Verifies exact local energy via zero-variance eigenstates and 2^N discrete spinors."""

  @parameterized.named_parameters(
      ('1p_up', (1, 0)),
      ('2p_polarized', (2, 0)),
      ('2p_unpolarized', (1, 1)),
      ('3p_mixed', (2, 1)),
  )
  def test_exact_noninteracting_slater_eigenstate_zero_variance(self, nspins):
    with _enable_x64():
      model = tmd_homobilayer.build_tmd_homobilayer_model(
          theta_deg=2.0,
          supercell=(2, 2),
          displacement_field_mev=3.2,
          twist_flux=(0.13, -0.27),
          v2_mev=1.1,
          w2_mev=-1.4,
          delta2_deg=25.0,
      )
      slater_fn, e_exact = tmd_homobilayer.make_exact_noninteracting_slater_fn(
          model, nspins, pw_cutoff=9
      )
      le_kwargs = model.local_energy_kwargs(include_coulomb=False)
      e_folx = spinor_hamiltonian.local_energy(
          slater_fn, jnp.zeros(1), nspins, laplacian_method='folx', **le_kwargs
      )
      e_def = spinor_hamiltonian.local_energy(
          slater_fn, jnp.zeros(1), nspins, laplacian_method='default', **le_kwargs
      )
      e_scan = spinor_hamiltonian.local_energy(
          slater_fn,
          jnp.zeros(1),
          nspins,
          laplacian_method='default',
          use_scan=True,
          **le_kwargs,
      )

      rng = np.random.default_rng(700 + sum(nspins))
      n = sum(nspins)
      for _ in range(3):
        frac = rng.uniform(0.05, 0.95, size=(n, 2))
        pos = jnp.asarray((frac @ model.sim_lattice_bohr.T).reshape(-1))
        spins = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=(n,)))
        data = networks.FermiNetData(
            positions=pos,
            spins=spins,
            atoms=jnp.zeros((1, 2)),
            charges=jnp.zeros(1),
        )
        val_folx, _ = e_folx({}, jax.random.PRNGKey(0), data)
        val_def, _ = e_def({}, jax.random.PRNGKey(0), data)
        val_scan, _ = e_scan({}, jax.random.PRNGKey(0), data)
        # folx, default, and scan agree to machine precision.
        np.testing.assert_allclose(val_folx, val_def, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(val_folx, val_scan, rtol=1e-12, atol=1e-12)
        # Zero-variance eigenstate energy (zero imaginary part, exact real part).
        self.assertLess(abs(complex(val_folx) - e_exact), 1e-10)

  @parameterized.named_parameters(
      ('ferminet_1det_pol_d0', 'ferminet', (2, 0), 1, False, 'trainable', False, 0.0),
      ('ferminet_all_spindown_d0', 'ferminet', (0, 2), 1, False, 'trainable', False, 0.0),
      ('ferminet_3det_unpol_d0', 'ferminet', (1, 1), 3, False, 'fixed', False, 0.0),
      ('ferminet_fulldet_unpol_d1nm', 'ferminet', (1, 1), 2, True, 'trainable', False, 0.7),
      ('ferminet_com_sym_d0', 'ferminet', (2, 0), 1, False, 'trainable', True, 0.0),
      ('psiformer_pol_d0', 'psiformer', (2, 0), 2, True, 'trainable', False, 0.0),
      ('psiformer_com_sym_d0', 'psiformer', (2, 0), 1, True, 'trainable', True, 0.0),
      ('psiformer_unpol_d0p7nm', 'psiformer', (1, 1), 1, True, 'none', False, 0.7),
  )
  def test_correlated_network_matches_exact_discrete_2N_spinor_hamiltonian(
      self,
      net_type,
      nspins,
      determinants,
      full_det,
      env_mode,
      use_com_sym,
      interlayer_d_nm,
  ):
    with _enable_x64():
      model = tmd_homobilayer.build_tmd_homobilayer_model(
          theta_deg=3.0,
          supercell=(2, 2),
          displacement_field_mev=2.0,
          twist_flux=(0.11, -0.07),
          v2_mev=0.8,
          w2_mev=-1.2,
          delta2_deg=15.0,
          interlayer_distance_nm=interlayer_d_nm,
      )
      mbz_kpts = tmd_homobilayer.make_supercell_mbz_kpoints(
          model.primitive_lattice_bohr, model.sim_lattice_bohr
      )
      shifts = tmd_homobilayer.make_supercell_primitive_shifts(
          model.primitive_lattice_bohr, model.sim_lattice_bohr
      )
      if env_mode == 'trainable':
        env = pbc_envelopes.make_complex_plane_wave_envelope(
            mbz_kpts, trainable=True, init_mode='closed_shell'
        )
      elif env_mode == 'fixed':
        env = pbc_envelopes.make_complex_plane_wave_envelope(
            mbz_kpts, trainable=False, init_mode='closed_shell'
        )
      else:
        env = envelopes.make_null_envelope()

      fl = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins,
          ndim=2,
          lattice=model.sim_lattice_bohr,
          primitive_lattice=model.sim_lattice_bohr,
          include_r_ae=False,
          distance_scale=model.a_m_bohr,
      )
      com_mom = mbz_kpts[1] if use_com_sym else None
      com_sh = shifts if use_com_sym else None
      charges = jnp.zeros(1)
      if net_type == 'ferminet':
        net = networks.make_fermi_net(
            nspins,
            charges,
            ndim=2,
            lattice=model.sim_lattice_bohr,
            determinants=determinants,
            envelope=env,
            feature_layer=fl,
            jastrow='none',
            complex_output=True,
            continuous_spin=True,
            com_momentum=com_mom,
            com_shifts=com_sh,
            full_det=full_det,
            hidden_dims=((12, 6), (12, 6)),
        )
      else:
        net = psiformer.make_fermi_net(
            nspins,
            charges,
            ndim=2,
            lattice=model.sim_lattice_bohr,
            determinants=determinants,
            envelope=env,
            feature_layer=fl,
            jastrow='none',
            complex_output=True,
            continuous_spin=True,
            com_momentum=com_mom,
            com_shifts=com_sh,
            num_layers=2,
            num_heads=2,
            heads_dim=8,
            mlp_hidden_dims=(16,),
            use_layer_norm=True,
            tf32=False,
        )

      params = net.init(jax.random.PRNGKey(17))
      # Perturb envelope pi_imag slightly so complex envelope weights are nontrivial.
      if env_mode == 'trainable':
        for i in range(len(params['envelope'])):
          params['envelope'][i]['pi_imag'] = (
              0.2 * jax.random.normal(
                  jax.random.PRNGKey(100 + i),
                  shape=params['envelope'][i]['pi_imag'].shape,
              )
          )

      n = sum(nspins)
      rng = np.random.default_rng(42)
      pos = jnp.asarray((rng.uniform(0.1, 0.9, size=(n, 2)) @ model.sim_lattice_bohr.T).reshape(-1))
      spins = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=(n,)))
      atoms = jnp.zeros((1, 2))

      # 1. Verify strict membership in physical spinor subspace span{e^{+-is}}.
      _, unphys_max = _extract_discrete_spinor_amplitudes(
          net.apply, params, pos, atoms, charges, n
      )
      self.assertLess(unphys_max, 1e-13)

      # 2. Verify folx == default == exact brute-force 2^N discrete local energy!
      le_kwargs = model.local_energy_kwargs(ewald_gmax=24, nlatvec=1)
      e_folx_fn = spinor_hamiltonian.local_energy(
          net.apply, charges, nspins, laplacian_method='folx', **le_kwargs
      )
      e_def_fn = spinor_hamiltonian.local_energy(
          net.apply, charges, nspins, laplacian_method='default', **le_kwargs
      )
      data = networks.FermiNetData(
          positions=pos, spins=spins, atoms=atoms, charges=charges
      )
      e_folx, _ = e_folx_fn(params, jax.random.PRNGKey(0), data)
      e_def, _ = e_def_fn(params, jax.random.PRNGKey(0), data)
      e_ref = _brute_force_discrete_local_energy(
          net.apply,
          params,
          pos,
          spins,
          atoms,
          charges,
          model,
          nspins,
          ewald_gmax=24,
          nlatvec=1,
      )
      np.testing.assert_allclose(e_folx, e_def, rtol=1e-11, atol=1e-11)
      np.testing.assert_allclose(e_folx, e_ref, rtol=1e-11, atol=1e-11)

  def test_madelung_toggle_matches_exact_shift(self):
    with _enable_x64():
      model = tmd_homobilayer.build_tmd_homobilayer_model(
          theta_deg=2.0, supercell=(2, 2)
      )
      nspins = (2, 0)
      slater_fn, _ = tmd_homobilayer.make_exact_noninteracting_slater_fn(
          model, nspins, pw_cutoff=4
      )
      kw_with = model.local_energy_kwargs(ewald_gmax=30, include_madelung=True)
      kw_without = model.local_energy_kwargs(ewald_gmax=30, include_madelung=False)
      e_with = spinor_hamiltonian.local_energy(slater_fn, jnp.zeros(1), nspins, **kw_with)
      e_without = spinor_hamiltonian.local_energy(slater_fn, jnp.zeros(1), nspins, **kw_without)
      ew1 = ewald.BilayerEwaldSum(
          lattice=model.sim_lattice_bohr,
          nspins=(1, 0),
          dielectric_constant=model.dielectric_constant,
          ewald_gmax=30,
          include_capacitor=False,
          allow_charged_capacitor=True,
          same_charge_valleys=True,
      )
      expected_shift = sum(nspins) * float(ew1.energy(jnp.zeros(2)))
      rng = np.random.default_rng(7)
      pos = jnp.asarray((rng.uniform(0.1, 0.9, size=(2, 2)) @ model.sim_lattice_bohr.T).reshape(-1))
      spins = jnp.asarray([0.5, 2.1])
      data = networks.FermiNetData(
          positions=pos, spins=spins, atoms=jnp.zeros((1, 2)), charges=jnp.zeros(1)
      )
      v1, _ = e_with({}, jax.random.PRNGKey(0), data)
      v2, _ = e_without({}, jax.random.PRNGKey(0), data)
      np.testing.assert_allclose(complex(v1) - complex(v2), expected_shift, rtol=1e-12, atol=1e-12)

  def test_finite_d_coulomb_diff_matches_direct_lattice_sum_and_is_alpha_independent(self):
    """Independently verifies Delta_v(r; d) against BilayerEwaldSum and direct sum."""
    with _enable_x64():
      model = tmd_homobilayer.build_tmd_homobilayer_model(
          theta_deg=3.0,
          supercell=(2, 2),
          interlayer_distance_nm=0.7,
      )
      lat = model.sim_lattice_bohr
      d = model.interlayer_distance_bohr
      eps = model.dielectric_constant
      area = float(abs(np.linalg.det(lat)))

      r1 = np.array([0.15, 0.25]) @ lat.T
      r2 = np.array([0.62, 0.71]) @ lat.T
      coords = jnp.asarray(np.stack([r1, r2], axis=0))

      # 1. Exact alpha-independence across 3 different Ewald splitting parameters.
      inv_lat = np.linalg.inv(lat)
      h_min = float(np.amin(1.0 / np.linalg.norm(inv_lat, axis=1)))
      base_alpha = 5.0 / h_min
      dv_vals = []
      for scale in (0.6, 1.0, 1.5):
        dv_fn = spinor_hamiltonian._make_layer_resolved_coulomb_diff_fn(
            lattice=lat,
            interlayer_distance=d,
            dielectric_constant=eps,
            ewald_gmax=80,
            nlatvec=3,
            ewald_alpha=scale * base_alpha,
        )
        dv_mat = np.asarray(dv_fn(coords), dtype=np.float64)
        self.assertEqual(dv_mat.shape, (2, 2))
        self.assertAlmostEqual(dv_mat[0, 0], 0.0, places=15)
        self.assertAlmostEqual(dv_mat[0, 1], dv_mat[1, 0], places=15)
        # Repulsive interlayer interaction is strictly weaker than intralayer.
        self.assertLess(dv_mat[0, 1], 0.0)
        dv_vals.append(dv_mat[0, 1])
      np.testing.assert_allclose(dv_vals[0], dv_vals[1], rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(dv_vals[1], dv_vals[2], rtol=1e-12, atol=1e-12)

      # 2. Exact match with BilayerEwaldSum(include_capacitor=True):
      #    U_coplanar(N=2) + Delta_v(r12; d) == U_bilayer(N_b=1, N_t=1; d).
      ew_cop = ewald.BilayerEwaldSum(
          lattice=lat,
          nspins=(2, 0),
          interlayer_distance=0.0,
          dielectric_constant=eps,
          ewald_gmax=80,
          nlatvec=3,
          include_capacitor=False,
          allow_charged_capacitor=True,
          same_charge_valleys=True,
      )
      ew_bi = ewald.BilayerEwaldSum(
          lattice=lat,
          nspins=(1, 1),
          interlayer_distance=d,
          dielectric_constant=eps,
          ewald_gmax=80,
          nlatvec=3,
          include_capacitor=True,
          allow_charged_capacitor=True,
          same_charge_valleys=True,
      )
      u_diff_ew = float(ew_bi.energy(coords.reshape(-1))) - float(
          ew_cop.energy(coords.reshape(-1))
      )
      np.testing.assert_allclose(dv_vals[1], u_diff_ew, rtol=1e-12, atol=1e-12)

      # 3. Completely independent direct real-space lattice sum (absolutely
      #    convergent in 2D as O(d^2 / L^3)) with analytic continuum tail
      #    -pi * d^2 / (eps * A * R_cut).
      dr = r1 - r2
      n_shell = 140
      idx = np.arange(-n_shell, n_shell + 1, dtype=np.float64)
      gx, gy = np.meshgrid(idx, idx, indexing='ij')
      l_vecs = np.stack([gx.ravel(), gy.ravel()], axis=-1) @ lat.T
      l_norms = np.linalg.norm(l_vecs, axis=-1)
      r_cut = float(np.min(np.linalg.norm(lat, axis=0))) * (n_shell - 1) * 0.85
      mask = l_norms <= r_cut
      disp = dr[None, :] + l_vecs[mask]
      r_in = np.linalg.norm(disp, axis=-1)
      r_out = np.sqrt(r_in ** 2 + d ** 2)
      direct_sum = float(np.sum(1.0 / r_out - 1.0 / r_in)) / eps
      tail = -np.pi * (d ** 2) / (eps * area * r_cut)
      np.testing.assert_allclose(
          dv_vals[1], direct_sum + tail, rtol=1e-5, atol=1e-9
      )


class SymmetryAndObservablesTest(parameterized.TestCase):
  """Tests antisymmetry, PBC, spin-angle periodicity, k_p symmetry, and observables."""

  def _make_test_net(self, nspins=(2, 1), use_com=False, net_type='ferminet'):
    model = tmd_homobilayer.build_tmd_homobilayer_model(
        theta_deg=2.5, supercell=(2, 2)
    )
    mbz_kpts = tmd_homobilayer.make_supercell_mbz_kpoints(
        model.primitive_lattice_bohr, model.sim_lattice_bohr
    )
    shifts = tmd_homobilayer.make_supercell_primitive_shifts(
        model.primitive_lattice_bohr, model.sim_lattice_bohr
    )
    env = pbc_envelopes.make_complex_plane_wave_envelope(
        mbz_kpts, trainable=True, init_mode='closed_shell'
    )
    fl = pbc_feature_layer.make_pbc_feature_layer(
        natoms=1,
        nspins=nspins,
        ndim=2,
        lattice=model.sim_lattice_bohr,
        primitive_lattice=model.sim_lattice_bohr,
        include_r_ae=False,
        distance_scale=model.a_m_bohr,
    )
    charges = jnp.zeros(1)
    if net_type == 'ferminet':
      net = networks.make_fermi_net(
          nspins,
          charges,
          ndim=2,
          lattice=model.sim_lattice_bohr,
          determinants=2,
          envelope=env,
          feature_layer=fl,
          jastrow='none',
          complex_output=True,
          continuous_spin=True,
          com_momentum=mbz_kpts[2] if use_com else None,
          com_shifts=shifts if use_com else None,
          full_det=False,
          hidden_dims=((16, 8), (16, 8)),
      )
    else:
      net = psiformer.make_fermi_net(
          nspins,
          charges,
          ndim=2,
          lattice=model.sim_lattice_bohr,
          determinants=2,
          envelope=env,
          feature_layer=fl,
          jastrow='none',
          complex_output=True,
          continuous_spin=True,
          com_momentum=mbz_kpts[2] if use_com else None,
          com_shifts=shifts if use_com else None,
          num_layers=2,
          num_heads=2,
          heads_dim=8,
          mlp_hidden_dims=(16,),
          use_layer_norm=True,
          tf32=False,
      )
    params = net.init(jax.random.PRNGKey(31))
    return model, mbz_kpts, shifts, net, params

  @parameterized.parameters('ferminet', 'psiformer')
  def test_antisymmetry_pbc_and_spin_periodicity(self, net_type):
    with _enable_x64():
      model, _, _, net, params = self._make_test_net(
          nspins=(2, 1), use_com=False, net_type=net_type
      )
      rng = np.random.default_rng(55)
      pos = jnp.asarray(
          (rng.uniform(0.1, 0.9, size=(3, 2)) @ model.sim_lattice_bohr.T).reshape(-1)
      )
      spins = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=(3,)))
      atoms = jnp.zeros((1, 2))
      charges = jnp.zeros(1)

      ph0, la0 = net.apply(params, pos, spins, atoms, charges)
      psi0 = np.exp(float(la0) + 1j * float(ph0))

      # 1. Fermionic antisymmetry under swapping (r_0, s_0) <-> (r_1, s_1).
      pos_swap = pos.reshape(3, 2)[jnp.array([1, 0, 2])].reshape(-1)
      spins_swap = spins[jnp.array([1, 0, 2])]
      ph_s, la_s = net.apply(params, pos_swap, spins_swap, atoms, charges)
      psi_swap = np.exp(float(la_s) + 1j * float(ph_s))
      np.testing.assert_allclose(psi_swap, -psi0, rtol=1e-11, atol=1e-11)

      # 2. Exact supercell periodicity under shifting any electron by L_1 or L_2.
      for col in (0, 1):
        shift = jnp.asarray(model.sim_lattice_bohr[:, col])
        pos_pbc = pos.reshape(3, 2).at[1].add(shift).reshape(-1)
        ph_p, la_p = net.apply(params, pos_pbc, spins, atoms, charges)
        psi_pbc = np.exp(float(la_p) + 1j * float(ph_p))
        np.testing.assert_allclose(psi_pbc, psi0, rtol=1e-11, atol=1e-11)

      # 3. Continuous-spin periodicity: s_i + 2pi -> +Psi, s_i + pi -> -Psi.
      spins_2pi = spins.at[0].add(2.0 * np.pi)
      ph_2, la_2 = net.apply(params, pos, spins_2pi, atoms, charges)
      np.testing.assert_allclose(
          np.exp(float(la_2) + 1j * float(ph_2)), psi0, rtol=1e-11, atol=1e-11
      )
      spins_pi = spins.at[0].add(np.pi)
      ph_1, la_1 = net.apply(params, pos, spins_pi, atoms, charges)
      np.testing.assert_allclose(
          np.exp(float(la_1) + 1j * float(ph_1)), -psi0, rtol=1e-11, atol=1e-11
      )

  def test_com_momentum_translation_eigenvalue(self):
    with _enable_x64():
      model, mbz_kpts, _, net, params = self._make_test_net(
          nspins=(2, 0), use_com=True, net_type='ferminet'
      )
      kp = mbz_kpts[2]
      rng = np.random.default_rng(77)
      pos = jnp.asarray(
          (rng.uniform(0.1, 0.9, size=(2, 2)) @ model.sim_lattice_bohr.T).reshape(-1)
      )
      spins = jnp.asarray([0.4, 2.7])
      atoms = jnp.zeros((1, 2))
      charges = jnp.zeros(1)

      ph0, la0 = net.apply(params, pos, spins, atoms, charges)
      psi0 = np.exp(float(la0) + 1j * float(ph0))

      # Simultaneous translation of all electrons by primitive lattice vector l_1, l_2.
      for col in (0, 1):
        l_vec = model.primitive_lattice_bohr[:, col]
        pos_sh = (pos.reshape(2, 2) + jnp.asarray(l_vec)[None, :]).reshape(-1)
        ph_sh, la_sh = net.apply(params, pos_sh, spins, atoms, charges)
        psi_sh = np.exp(float(la_sh) + 1j * float(ph_sh))
        expected = np.exp(1j * np.dot(kp, l_vec)) * psi0
        np.testing.assert_allclose(psi_sh, expected, rtol=1e-11, atol=1e-11)

  def test_layer_pseudospin_observable_matches_exact_discrete_expectation(self):
    with _enable_x64():
      model, _, _, net, params = self._make_test_net(nspins=(2, 0))
      rng = np.random.default_rng(88)
      pos = jnp.asarray(
          (rng.uniform(0.1, 0.9, size=(2, 2)) @ model.sim_lattice_bohr.T).reshape(-1)
      )
      atoms = jnp.zeros((1, 2))
      charges = jnp.zeros(1)

      # Exact discrete expectation <Psi | (1/N) sum_i sigma_i^a | Psi> / <Psi|Psi> at fixed R.
      psi_d, _ = _extract_discrete_spinor_amplitudes(
          net.apply, params, pos, atoms, charges, 2
      )
      norm = float(np.sum(np.abs(psi_d) ** 2))
      sx_mat = np.array([[0, 1], [1, 0]], dtype=np.complex128)
      sy_mat = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
      sz_mat = np.array([[1, 0], [0, -1]], dtype=np.complex128)
      expected = []
      for pauli in (sx_mat, sy_mat, sz_mat):
        val = 0.0 + 0.0j
        for i in range(2):
          # Apply pauli to axis i of psi_d.
          acted = np.tensordot(pauli, psi_d, axes=([1], [i]))
          acted = np.moveaxis(acted, 0, i)
          val += np.vdot(psi_d, acted)
        expected.append(float(np.real(val)) / (2.0 * norm))

      # Exact 4-point Gauss-Fourier quadrature over S in {0, pi/2, pi, 3pi/2}^2
      # (exact for degree-2 trig polynomials |Psi|^2).
      obs_fn = observables.make_layer_pseudospin(net.apply, (2, 0))
      grid_s = np.array([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi], dtype=np.float64)
      num = np.zeros(3, dtype=np.float64)
      den = 0.0
      for idx in itertools.product(range(4), repeat=2):
        s = jnp.asarray([grid_s[k] for k in idx])
        _, la = net.apply(params, pos, s, atoms, charges)
        w = float(np.exp(2.0 * float(la)))
        data = networks.FermiNetData(
            positions=pos, spins=s, atoms=atoms, charges=charges
        )
        num += w * np.asarray(obs_fn(params, data, None), dtype=np.float64)
        den += w
      np.testing.assert_allclose(num / den, expected, rtol=1e-12, atol=1e-12)

  def test_channel_layer_pseudospin_consistency(self):
    with _enable_x64():
      model, _, _, net, params = self._make_test_net(nspins=(2, 1))
      rng = np.random.default_rng(123)
      pos = jnp.asarray(
          (rng.uniform(0.1, 0.9, size=(3, 2)) @ model.sim_lattice_bohr.T).reshape(-1)
      )
      spins = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=(3,)))
      data = networks.FermiNetData(
          positions=pos,
          spins=spins,
          atoms=jnp.zeros((1, 2)),
          charges=jnp.zeros(1),
      )
      tot_fn = observables.make_layer_pseudospin(net.apply, (2, 1))
      ch_fn = observables.make_channel_layer_pseudospin(net.apply, (2, 1))
      tot = np.asarray(tot_fn(params, data, None), dtype=np.float64)
      ch = np.asarray(ch_fn(params, data, None), dtype=np.float64)
      self.assertEqual(ch.shape, (2, 3))
      np.testing.assert_allclose(
          (2.0 * ch[0] + 1.0 * ch[1]) / 3.0, tot, rtol=1e-12, atol=1e-12
      )

      # Spin-polarized (2, 0): spin-down channel is NaN, spin-up matches total.
      model_p, _, _, net_p, params_p = self._make_test_net(nspins=(2, 0))
      pos_p = jnp.asarray(
          (rng.uniform(0.1, 0.9, size=(2, 2)) @ model_p.sim_lattice_bohr.T).reshape(-1)
      )
      data_p = networks.FermiNetData(
          positions=pos_p,
          spins=jnp.asarray([0.3, 1.9]),
          atoms=jnp.zeros((1, 2)),
          charges=jnp.zeros(1),
      )
      tot_p = np.asarray(
          observables.make_layer_pseudospin(net_p.apply, (2, 0))(params_p, data_p, None),
          dtype=np.float64,
      )
      ch_p = np.asarray(
          observables.make_channel_layer_pseudospin(net_p.apply, (2, 0))(params_p, data_p, None),
          dtype=np.float64,
      )
      np.testing.assert_allclose(ch_p[0], tot_p, rtol=1e-12, atol=1e-12)
      np.testing.assert_array_equal(ch_p[1], np.zeros(3))

  def test_chern_polarization_observable_and_marker(self):
    with _enable_x64():
      model = tmd_homobilayer.build_tmd_homobilayer_model(
          theta_deg=2.0, supercell=(3, 3)
      )
      pol_fn = observables.make_chern_polarization(model.sim_lattice_bohr, (2, 0))
      pos = jnp.asarray(
          (np.array([[0.25, 0.3], [0.6, 0.15]]) @ model.sim_lattice_bohr.T).reshape(-1)
      )
      data = networks.FermiNetData(
          positions=pos,
          spins=jnp.zeros(2),
          atoms=jnp.zeros((1, 2)),
          charges=jnp.zeros(1),
      )
      z = np.asarray(pol_fn({}, data, None))
      self.assertEqual(z.shape, (2, 6))
      # Spin-down is unoccupied -> zeros and NaN marker.
      np.testing.assert_array_equal(z[1], np.zeros(6))
      # Single configuration has Z(G1+G2) == Z(G1) * Z(G2) -> rho == 1, Arg/pi == 0.
      rho, arg_pi = observables.chern_marker_from_polarizations(z)
      np.testing.assert_allclose(rho[0], 1.0 + 0.0j, atol=1e-12)
      np.testing.assert_allclose(arg_pi[0], 0.0, atol=1e-12)
      self.assertTrue(np.isnan(arg_pi[1]))
      # Test nontrivial phase: rho = -1 -> |Arg/pi| = 1.
      z_mock = np.array([
          [0.5, 0.0, 0.5, 0.0, -0.25, 0.0],
          [0.5, 0.0, 0.5, 0.0, 0.25, 0.0],
      ])
      _, arg_mock = observables.chern_marker_from_polarizations(z_mock)
      self.assertAlmostEqual(abs(arg_mock[0]), 1.0, places=12)
      self.assertAlmostEqual(arg_mock[1], 0.0, places=12)


class ContinuousSpinMCMCTest(parameterized.TestCase):
  """Tests continuous-spin MCMC wrapping, detailed balance, and width adaptation."""

  @parameterized.parameters(1, 2, 3)
  def test_mcmc_wraps_positions_and_spins_and_adapts_widths(self, blocks):
    lat = np.asarray(geometry.triangular_lattice(10.0), dtype=np.float32)

    def batch_logabs(params, pos, spins, atoms, charges):
      del params, atoms, charges
      # Smooth positive wavefunction depending on both r and s.
      r_sq = jnp.sum(jnp.sin(pos) ** 2, axis=-1)
      s_term = jnp.sum(jnp.cos(2.0 * spins), axis=-1)
      return -0.2 * r_sq + 0.5 * s_term

    batch = 32
    nelec = 4
    mcmc_step = mcmc.make_mcmc_step(
        batch_logabs,
        batch_per_device=batch,
        steps=8,
        ndim=2,
        blocks=blocks,
        lattice=jnp.asarray(lat),
        nspins=(nelec, 0),
        return_stats=True,
        continuous_spin=True,
        spin_move_prob=0.5,
    )
    key = jax.random.PRNGKey(99)
    pos = jnp.zeros((batch, nelec * 2), dtype=jnp.float32)
    spins = jnp.linspace(0.0, 6.0, batch * nelec, dtype=jnp.float32).reshape(
        batch, nelec
    )
    data = networks.FermiNetData(
        positions=pos,
        spins=spins,
        atoms=jnp.zeros((batch, 1, 2), dtype=jnp.float32),
        charges=jnp.zeros((batch, 1), dtype=jnp.float32),
    )
    width = mcmc.init_continuous_spin_mcmc_width(move_width=1.0, spin_move_width=0.4)
    adapt_state = mcmc.init_continuous_spin_adaptation_state(adapt_frequency=2)

    for t in range(4):
      key, subkey = jax.random.split(key)
      data, stats = mcmc_step({}, data, subkey, width)
      width, adapt_state = mcmc.update_continuous_spin_mcmc_widths(
          t, width, 2, stats, adapt_state
      )
      self.assertTrue(np.all(np.asarray(data.spins) >= 0.0))
      self.assertTrue(np.all(np.asarray(data.spins) < 2.0 * np.pi))
      # Positions lie inside [0, 1)^2 fractional coordinates of lat.
      frac = np.asarray(data.positions).reshape(-1, 2) @ np.linalg.inv(lat).T
      self.assertTrue(np.all(frac >= -1e-5))
      self.assertTrue(np.all(frac < 1.0 + 1e-5))
      self.assertTrue(np.isfinite(float(stats['pmove'])))
      self.assertTrue(np.isfinite(float(stats['pmove_pos'])))
      self.assertTrue(np.isfinite(float(stats['pmove_spin'])))
      self.assertTrue(np.isfinite(float(stats['pmove_joint'])))

  def test_spin_move_prob_zero_joint_sweeps_only(self):
    """Tests spin_move_prob=0.0: pos-only + joint sweeps, finite pmove_pos, NaN pmove_spin."""
    def batch_logabs(params, pos, spins, atoms, charges):
      del params, atoms, charges
      return -0.2 * jnp.sum(pos ** 2, axis=-1) + 0.5 * jnp.sum(
          jnp.cos(2.0 * spins), axis=-1
      )

    batch = 32
    mcmc_step = mcmc.make_mcmc_step(
        batch_logabs,
        batch_per_device=batch,
        steps=4,
        ndim=2,
        return_stats=True,
        continuous_spin=True,
        spin_move_prob=0.0,
        joint_move_prob=0.25,
    )
    init_spins = jnp.ones((batch, 2), dtype=jnp.float32)
    data = networks.FermiNetData(
        positions=jnp.zeros((batch, 4), dtype=jnp.float32),
        spins=init_spins,
        atoms=jnp.zeros((batch, 1, 2), dtype=jnp.float32),
        charges=jnp.zeros((batch, 1), dtype=jnp.float32),
    )
    width = mcmc.init_continuous_spin_mcmc_width(move_width=0.5, spin_move_width=0.6)
    adapt_state = mcmc.init_continuous_spin_adaptation_state(adapt_frequency=1)
    key = jax.random.PRNGKey(314)
    for t in range(3):
      key, subkey = jax.random.split(key)
      data, stats = mcmc_step({}, data, subkey, width)
      self.assertTrue(np.isfinite(float(stats['pmove_pos'])))
      self.assertTrue(np.isnan(float(stats['pmove_spin'])))
      self.assertTrue(np.isfinite(float(stats['pmove_joint'])))
      width, adapt_state = mcmc.update_continuous_spin_mcmc_widths(
          t, width, 1, stats, adapt_state
      )
      self.assertTrue(np.isfinite(float(width[0])))
      # Spin-only width remains unchanged (and finite) when no spin-only sweeps run.
      self.assertAlmostEqual(float(width[1]), 0.6, places=6)
    # Spins still moved during joint position+spin sweeps.
    self.assertGreater(float(jnp.max(jnp.abs(data.spins - init_spins))), 1e-3)

  def test_spatial_width_does_not_collapse_under_strong_spin_rejection(self):
    """Decoupled pos-only adaptation prevents spin rejection from collapsing width_pos."""
    # Analytic 8-particle target: smooth spatial Gaussian * sharp spin peak
    # prod_i cos(s_i)^2 (where spin proposals alone can reject >50% of moves).
    batch = 64
    nelec = 8

    def batch_logabs(params, pos, spins, atoms, charges):
      del params, atoms, charges
      r_term = -0.5 * jnp.sum(pos ** 2, axis=-1)
      # Sharp spin distribution in cos(s) (8 particles -> strong joint rejection).
      s_term = jnp.sum(jnp.log(jnp.maximum(jnp.abs(jnp.cos(spins)), 1e-12)), axis=-1)
      return r_term + s_term

    for spin_prob, joint_prob in ((0.25, 0.25), (0.0, 0.25)):
      mcmc_step = jax.jit(
          mcmc.make_mcmc_step(
              batch_logabs,
              batch_per_device=batch,
              steps=8,
              ndim=2,
              return_stats=True,
              continuous_spin=True,
              spin_move_prob=spin_prob,
              joint_move_prob=joint_prob,
          )
      )
      key = jax.random.PRNGKey(777)
      data = networks.FermiNetData(
          positions=0.2 * jax.random.normal(key, (batch, 2 * nelec)),
          spins=jnp.zeros((batch, nelec), dtype=jnp.float32),
          atoms=jnp.zeros((batch, 1, 2), dtype=jnp.float32),
          charges=jnp.zeros((batch, 1), dtype=jnp.float32),
      )
      # Start with small spatial width and large spin width (which would collapse
      # width_pos to ~1e-6 under coupled joint adaptation).
      width = mcmc.init_continuous_spin_mcmc_width(
          move_width=0.02, spin_move_width=1.2
      )
      adapt_state = mcmc.init_continuous_spin_adaptation_state(adapt_frequency=1)
      for t in range(40):
        key, subkey = jax.random.split(key)
        data, stats = mcmc_step({}, data, subkey, width)
        width, adapt_state = mcmc.update_continuous_spin_mcmc_widths(
            t, width, 1, stats, adapt_state
        )
      # Spatial width must grow toward its ~0.3-0.5 optimum, NOT collapse!
      self.assertGreater(float(width[0]), 0.15)
      self.assertLess(float(width[0]), 2.0)

  def test_non_divisible_blocks_have_no_empty_block_acceptance_inflation(self):
    """All blocks contain real electrons, so 100% rejection reports pmove=0."""
    def sharp_peak(params, pos, spins, atoms, charges):
      del params, spins, atoms, charges
      return -1.0e8 * jnp.sum(1.0 - jnp.cos(2.0 * jnp.pi * pos), axis=-1)

    for nelec, blocks in ((4, 3), (8, 5), (8, 1)):
      batch = 128
      data = networks.FermiNetData(
          positions=jnp.zeros((batch, 2 * nelec), dtype=jnp.float32),
          spins=jnp.zeros((batch, nelec), dtype=jnp.float32),
          atoms=jnp.zeros((batch, 1, 2), dtype=jnp.float32),
          charges=jnp.zeros((batch, 1), dtype=jnp.float32),
      )
      step = mcmc.make_mcmc_step(
          sharp_peak,
          batch_per_device=batch,
          steps=1,
          ndim=2,
          blocks=blocks,
          lattice=jnp.eye(2),
          nspins=(nelec, 0),
          return_stats=True,
          continuous_spin=True,
          spin_move_prob=0.0,
          joint_move_prob=1.0,
      )
      new_data, stats = step(
          {}, data, jax.random.PRNGKey(100), jnp.array([0.5, 0.5])
      )
      self.assertEqual(int(jnp.count_nonzero(new_data.positions)), 0)
      self.assertAlmostEqual(float(stats['pmove']), 0.0, places=6)
      self.assertAlmostEqual(float(stats['pmove_joint']), 0.0, places=6)

    # blocks > nelec must raise ValueError.
    with self.assertRaisesRegex(ValueError, 'blocks'):
      mcmc.make_mcmc_step(
          sharp_peak,
          batch_per_device=8,
          steps=1,
          ndim=2,
          blocks=5,
          lattice=jnp.eye(2),
          nspins=(4, 0),
          continuous_spin=True,
      )

  def test_degenerate_mcmc_probabilities_widths_and_unbiased_schedule(self):
    """Rejects frozen-coordinate settings and verifies unbiased stratified scheduling."""
    def dummy_logabs(params, pos, spins, atoms, charges):
      del params, spins, atoms, charges
      return jnp.zeros(pos.shape[0], dtype=pos.dtype)

    # Frozen spin angles (spin=0, joint=0) -> ValueError.
    with self.assertRaisesRegex(ValueError, 'spin_move_prob'):
      mcmc.make_mcmc_step(
          dummy_logabs,
          batch_per_device=4,
          steps=4,
          ndim=2,
          lattice=jnp.eye(2),
          nspins=(1, 0),
          continuous_spin=True,
          spin_move_prob=0.0,
          joint_move_prob=0.0,
      )
    # Frozen spatial positions (spin=1, joint=0) -> ValueError.
    with self.assertRaisesRegex(ValueError, 'pos_move_prob'):
      mcmc.make_mcmc_step(
          dummy_logabs,
          batch_per_device=4,
          steps=4,
          ndim=2,
          lattice=jnp.eye(2),
          nspins=(1, 0),
          continuous_spin=True,
          spin_move_prob=1.0,
          joint_move_prob=0.0,
      )
    # Zero MCMC steps -> ValueError.
    with self.assertRaisesRegex(ValueError, 'steps'):
      mcmc.make_mcmc_step(
          dummy_logabs,
          batch_per_device=4,
          steps=0,
          ndim=2,
          lattice=jnp.eye(2),
          nspins=(1, 0),
          continuous_spin=True,
      )
    # Non-positive proposal widths -> ValueError.
    with self.assertRaisesRegex(ValueError, 'move_width'):
      mcmc.init_continuous_spin_mcmc_width(0.0, 0.5)
    with self.assertRaisesRegex(ValueError, 'spin_move_width'):
      mcmc.init_continuous_spin_mcmc_width(0.5, -0.1)

    # Verify unbiased systematic stratified scheduling (exact fractions, no distortion).
    d1 = networks.FermiNetData(
        positions=jnp.zeros((1, 2)),
        spins=jnp.zeros((1, 1)),
        atoms=jnp.zeros((1, 1, 2)),
        charges=jnp.zeros((1, 1)),
    )
    keys = jax.random.split(jax.random.PRNGKey(7), 2048)
    width = jnp.array([0.25, 0.8])

    # steps=20, pos=0.5, spin=0.25, joint=0.25 -> exact counts 10, 5, 5 every call!
    step_20 = mcmc.make_mcmc_step(
        dummy_logabs, batch_per_device=1, steps=20, ndim=2, blocks=1,
        lattice=jnp.eye(2), nspins=(1, 0), return_stats=True,
        continuous_spin=True, spin_move_prob=0.25, joint_move_prob=0.25,
    )
    st_20 = jax.jit(jax.vmap(lambda k: step_20({}, d1, k, width)[1]))(keys)
    self.assertEqual(int(jnp.sum(st_20['n_try_pos'] == 0)), 0)
    self.assertEqual(int(jnp.sum(st_20['n_try_spin'] == 0)), 0)
    self.assertEqual(int(jnp.sum(st_20['n_try_joint'] == 0)), 0)
    self.assertAlmostEqual(float(jnp.mean(st_20['n_try_pos']) / 20.0), 0.5, places=6)
    self.assertAlmostEqual(float(jnp.mean(st_20['n_try_spin']) / 20.0), 0.25, places=6)
    self.assertAlmostEqual(float(jnp.mean(st_20['n_try_joint']) / 20.0), 0.25, places=6)

    # Rare joint moves (0.1%) must NOT be distorted up to 5%!
    step_rare = mcmc.make_mcmc_step(
        dummy_logabs, batch_per_device=1, steps=20, ndim=2, blocks=1,
        lattice=jnp.eye(2), nspins=(1, 0), return_stats=True,
        continuous_spin=True, spin_move_prob=0.25, joint_move_prob=0.001,
    )
    st_rare = jax.jit(jax.vmap(lambda k: step_rare({}, d1, k, width)[1]))(keys)
    self.assertAlmostEqual(float(jnp.mean(st_rare['n_try_joint']) / 20.0), 0.001, delta=0.001)
    self.assertAlmostEqual(float(jnp.mean(st_rare['n_try_spin']) / 20.0), 0.25, places=6)

  def test_periodic_nuclear_scaling_rejected_and_uniform_torus_unbiased(self):
    """Rejects atoms!=None under periodic continuous_spin and verifies uniform torus."""
    lat = jnp.asarray(geometry.triangular_lattice(1.0), dtype=jnp.float32)

    def uniform(params, pos, spins, atoms, charges):
      del params, spins, atoms, charges
      return jnp.zeros(pos.shape[0], dtype=pos.dtype)

    with self.assertRaisesRegex(ValueError, 'scale_by_nuclear_distance'):
      mcmc.make_mcmc_step(
          uniform,
          batch_per_device=16,
          steps=1,
          ndim=2,
          blocks=1,
          lattice=lat,
          nspins=(1, 0),
          atoms=jnp.zeros((1, 2)),
          continuous_spin=True,
      )
    with self.assertRaisesRegex(ValueError, 'detailed balance'):
      mcmc.mh_continuous_spin_update(
          {},
          uniform,
          networks.FermiNetData(
              positions=jnp.zeros((4, 2)),
              spins=jnp.zeros((4, 1)),
              atoms=jnp.zeros((4, 1, 2)),
              charges=jnp.zeros((4, 1)),
          ),
          jax.random.PRNGKey(0),
          jnp.zeros(4),
          0.0,
          atoms=jnp.zeros((1, 2)),
          periodic=True,
      )

    # Without nuclear scaling, uniform target on triangular torus stays unbiased.
    batch = 32768
    pos0 = jax.random.uniform(jax.random.PRNGKey(0), (batch, 2)) @ lat.T
    data = networks.FermiNetData(
        positions=pos0,
        spins=jnp.zeros((batch, 1), dtype=jnp.float32),
        atoms=jnp.zeros((batch, 1, 2), dtype=jnp.float32),
        charges=jnp.zeros((batch, 1), dtype=jnp.float32),
    )
    step = mcmc.make_mcmc_step(
        uniform,
        batch_per_device=batch,
        steps=2,
        ndim=2,
        blocks=1,
        lattice=lat,
        nspins=(1, 0),
        return_stats=True,
        continuous_spin=True,
        spin_move_prob=0.0,
        joint_move_prob=0.5,
    )
    new_data, _ = step({}, data, jax.random.PRNGKey(100), jnp.array([0.5, 0.5]))
    frac_mean = np.mean(np.asarray(new_data.positions) @ np.linalg.inv(np.asarray(lat)).T, axis=0)
    # SE ~ 0.2887 / sqrt(32768) ~ 0.0016 -> 5 sigma = 0.008.
    np.testing.assert_allclose(frac_mean, [0.5, 0.5], atol=0.008)

  def test_ferroelectric_state_clamps_spin_width_at_pi(self):
    """When |Psi|^2 is independent of s, width_spin clamps cleanly at pi."""
    def batch_logabs_ferro(params, pos, spins, atoms, charges):
      del params, spins, atoms, charges
      return -0.5 * jnp.sum(pos ** 2, axis=-1)

    batch = 16
    mcmc_step = mcmc.make_mcmc_step(
        batch_logabs_ferro,
        batch_per_device=batch,
        steps=6,
        ndim=2,
        return_stats=True,
        continuous_spin=True,
        spin_move_prob=0.5,
    )
    data = networks.FermiNetData(
        positions=jnp.zeros((batch, 4), dtype=jnp.float32),
        spins=jnp.ones((batch, 2), dtype=jnp.float32),
        atoms=jnp.zeros((batch, 1, 2), dtype=jnp.float32),
        charges=jnp.zeros((batch, 1), dtype=jnp.float32),
    )
    width = mcmc.init_continuous_spin_mcmc_width(move_width=0.5, spin_move_width=2.5)
    adapt_state = mcmc.init_continuous_spin_adaptation_state(adapt_frequency=1)
    key = jax.random.PRNGKey(12)
    for t in range(15):
      key, subkey = jax.random.split(key)
      data, stats = mcmc_step({}, data, subkey, width)
      width, adapt_state = mcmc.update_continuous_spin_mcmc_widths(
          t, width, 1, stats, adapt_state
      )
    self.assertAlmostEqual(float(width[1]), float(np.pi), places=5)
    self.assertTrue(np.isfinite(float(width[0])))

  def test_continuous_spin_mcmc_samples_exact_distribution(self):
    """Checks detailed balance on p(s) propto |a e^{is} + b e^{-is}|^2."""
    # Psi(s) = 1.0 * e^{is} + 0.6 * e^{i * 0.7} * e^{-is}
    # |Psi(s)|^2 = 1 + 0.36 + 1.2 * cos(2 s - 0.7)
    # Exact E[cos(2 s)] = (1.2 / 2) * cos(0.7) / 1.36
    # Exact E[sin(2 s)] = (1.2 / 2) * sin(0.7) / 1.36
    a = 1.0 + 0.0j
    b = 0.6 * np.exp(0.7j)
    norm = abs(a) ** 2 + abs(b) ** 2
    expected_cos2 = float(np.real(a * np.conj(b))) / norm
    expected_sin2 = float(-np.imag(a * np.conj(b))) / norm

    def batch_logabs(params, pos, spins, atoms, charges):
      del params, pos, atoms, charges
      s = spins[:, 0]
      psi = a * (jnp.cos(s) + 1.0j * jnp.sin(s)) + b * (
          jnp.cos(s) - 1.0j * jnp.sin(s)
      )
      return jnp.log(jnp.abs(psi))

    batch = 512
    mcmc_step = mcmc.make_mcmc_step(
        batch_logabs,
        batch_per_device=batch,
        steps=10,
        ndim=2,
        return_stats=False,
        continuous_spin=True,
        spin_move_prob=0.5,
    )
    key = jax.random.PRNGKey(2026)
    data = networks.FermiNetData(
        positions=jnp.zeros((batch, 2), dtype=jnp.float32),
        spins=jax.random.uniform(key, (batch, 1), minval=0.0, maxval=2.0 * np.pi),
        atoms=jnp.zeros((batch, 1, 2), dtype=jnp.float32),
        charges=jnp.zeros((batch, 1), dtype=jnp.float32),
    )
    width = mcmc.init_continuous_spin_mcmc_width(move_width=0.5, spin_move_width=0.8)
    for _ in range(15):
      key, subkey = jax.random.split(key)
      data, _ = mcmc_step({}, data, subkey, width)
    cos2_samples = []
    sin2_samples = []
    for _ in range(30):
      key, subkey = jax.random.split(key)
      data, _ = mcmc_step({}, data, subkey, width)
      s_np = np.asarray(data.spins)[:, 0]
      cos2_samples.append(np.mean(np.cos(2.0 * s_np)))
      sin2_samples.append(np.mean(np.sin(2.0 * s_np)))
    self.assertAlmostEqual(float(np.mean(cos2_samples)), expected_cos2, delta=0.025)
    self.assertAlmostEqual(float(np.mean(sin2_samples)), expected_sin2, delta=0.025)


class ConfigBackwardsCompatAndEndToEndTest(parameterized.TestCase):
  """Tests configs, negative guardrails, backwards compatibility, and E2E VMC."""

  @parameterized.named_parameters(
      ('n1_fm', 'n1_fm', (18, 0), True),
      ('n1_unpol', 'n1_unpol', (9, 9), False),
      ('n2_z2', 'n2_z2', (9, 9), True),
      ('n2_fm', 'n2_fm', (18, 0), True),
      ('fci_2_3', 'fci_2_3', (8, 0), False),
      ('fci_3_5', 'fci_3_5', (9, 0), False),
      ('cdw_1_3_27', 'cdw_1_3_27', (9, 0), False),
      ('cdw_1_3_36', 'cdw_1_3_36', (12, 0), False),
  )
  def test_preset_configs_and_double_resolve_idempotency(
      self, phase, expected_elec, expected_chern_enabled
  ):
    cfg = tmote2_2x2_continuum.build_preset_config(phase)
    self.assertEqual(tuple(cfg.system.electrons), expected_elec)
    self.assertIsNone(cfg.observables.chern_polarization)
    r1 = base_config.resolve(cfg)
    r2 = base_config.resolve(r1)
    self.assertEqual(tuple(r1.system.electrons), expected_elec)
    self.assertEqual(tuple(r2.system.electrons), expected_elec)
    self.assertEqual(
        bool(r1.observables.chern_polarization), expected_chern_enabled
    )
    self.assertEqual(
        bool(r2.observables.chern_polarization), expected_chern_enabled
    )
    np.testing.assert_allclose(r1.system.lattice, r2.system.lattice, atol=1e-12)
    self.assertAlmostEqual(float(r1.optim.energy_scale), float(r2.optim.energy_scale), places=14)
    self.assertAlmostEqual(float(r1.mcmc.move_width), float(r2.mcmc.move_width), places=14)

  def test_paper_momentum_indexing_and_com_projection_non_annihilation(self):
    """Tests Li et al. paper momentum indexing and COM projection safety."""
    # 1. Exact 3x4 paper-index <-> (kx, ky) <-> sorted PR-index mapping.
    model_3x4 = tmd_homobilayer.build_tmd_homobilayer_model(
        theta_deg=2.0, supercell=(3, 4)
    )
    kpts_3x4 = tmd_homobilayer.make_supercell_mbz_kpoints(
        model_3x4.primitive_lattice_bohr, model_3x4.sim_lattice_bohr
    )
    xy_3x4, paper_3x4 = tmd_homobilayer.mbz_kpoint_xy_and_paper_indices(
        model_3x4.primitive_lattice_bohr, model_3x4.sim_lattice_bohr, kpts_3x4
    )
    self.assertEqual(xy_3x4.shape, (12, 2))
    np.testing.assert_array_equal(np.sort(paper_3x4), np.arange(12))
    # FCI n=-2/3 three ground-state sectors: paper indices 0, 1, 2 == (0,0),(1,0),(2,0).
    for paper_idx, expected_xy in ((0, (0, 0)), (1, (1, 0)), (2, (2, 0))):
      c_paper = base_config.resolve(
          tmote2_2x2_continuum.build_preset_config(
              'fci_2_3', com_momentum_paper_index=paper_idx
          )
      )
      c_xy = base_config.resolve(
          tmote2_2x2_continuum.build_preset_config(
              'fci_2_3', com_momentum_xy=expected_xy
          )
      )
      pr_idx = int(np.where(paper_3x4 == paper_idx)[0][0])
      c_pr = base_config.resolve(
          tmote2_2x2_continuum.build_preset_config(
              'fci_2_3', com_momentum_index=pr_idx
          )
      )
      np.testing.assert_allclose(
          c_paper.network.com_momentum, c_xy.network.com_momentum, atol=1e-12
      )
      np.testing.assert_allclose(
          c_paper.network.com_momentum, c_pr.network.com_momentum, atol=1e-12
      )

    # Non-diagonal supercell supports com_momentum_xy but rejects paper_index.
    c_rect = tmote2_2x2_continuum.build_preset_config(
        'n1_fm', com_momentum_xy=(1, 2)
    )
    self.assertEqual(c_rect.network.com_momentum.shape, (2,))
    with self.assertRaisesRegex(ValueError, 'diagonal'):
      tmote2_2x2_continuum.build_preset_config(
          'n1_fm', com_momentum_paper_index=1
      )
    # Specifying more than one COM selector raises ValueError.
    with self.assertRaisesRegex(ValueError, 'at most one'):
      tmote2_2x2_continuum.build_preset_config(
          'fci_2_3', com_momentum_index=0, com_momentum_xy=(0, 0)
      )

    # 2. COM projection with primitive-lattice features must NOT annihilate sectors
    # when trainable envelope auto-selects init_mode='mixed', and MUST reject
    # incompatible fixed/null envelopes on orthogonal sectors.
    with _enable_x64():
      for use_prim in (False, True):
        c = tmote2_2x2_continuum.build_preset_config(
            'fci_2_3', com_momentum_paper_index=0
        )
        c.system.spinor_moire.use_primitive_ae_features = use_prim
        c = base_config.resolve(c)
        expected_init = 'mixed' if use_prim else 'closed_shell'
        self.assertEqual(
            c.network.make_envelope_kwargs['init_mode'], expected_init
        )
        fl = pbc_feature_layer.make_pbc_feature_layer(
            natoms=1,
            nspins=c.system.electrons,
            ndim=2,
            **c.network.make_feature_layer_kwargs,
        )
        env = pbc_envelopes.make_complex_plane_wave_envelope(
            **c.network.make_envelope_kwargs
        )
        net = networks.make_fermi_net(
            c.system.electrons,
            jnp.zeros(1),
            ndim=2,
            lattice=c.system.lattice,
            determinants=1,
            envelope=env,
            feature_layer=fl,
            jastrow='none',
            complex_output=True,
            continuous_spin=True,
            full_det=False,
            hidden_dims=((12, 4), (12, 4)),
        )
        params = net.init(jax.random.PRNGKey(17))
        rng = np.random.default_rng(82)
        pos = jnp.asarray(
            (rng.random((8, 2)) @ c.system.lattice.T).ravel(), dtype=jnp.float64
        )
        spins = jnp.asarray(rng.random(8) * 2.0 * np.pi, dtype=jnp.float64)
        shifts = c.network.com_shifts
        ks = c.network.make_envelope_kwargs['kpoints']

        def _base_apply(x):
          return net.apply(params, x, spins, jnp.zeros((1, 2)), jnp.zeros(1))

        def _proj(q):
          return networks.apply_com_symmetrization(_base_apply, pos, q, shifts, 2)

        _, logabs = jax.vmap(_proj)(jnp.asarray(ks))
        ratios = np.exp(np.asarray(logabs) - np.max(np.asarray(logabs)))
        self.assertGreater(float(np.min(ratios)), 1e-3)

    # Incompatible primitive features + fixed envelope + orthogonal sector -> ValueError.
    c_bad = tmote2_2x2_continuum.build_preset_config(
        'fci_2_3', com_momentum_paper_index=0
    )
    c_bad.system.spinor_moire.use_primitive_ae_features = True
    c_bad.system.spinor_moire.envelope_type = 'complex_pw_fixed'
    with self.assertRaisesRegex(ValueError, 'annihilat'):
      base_config.resolve(c_bad)

    # Primitive features + null envelope at Gamma (0, 0) is compatible -> succeeds.
    c_ok = tmote2_2x2_continuum.build_preset_config(
        'fci_2_3', com_momentum_xy=(0, 0)
    )
    c_ok.system.spinor_moire.use_primitive_ae_features = True
    c_ok.system.spinor_moire.envelope_type = 'none'
    r_ok = base_config.resolve(c_ok)
    np.testing.assert_allclose(r_ok.network.com_momentum, [0.0, 0.0], atol=1e-12)

  def test_init_position_and_continuous_spin_prng_independence(self):
    """Splitting parent key before init_electrons yields independent pos & spin draws."""
    cfg = tmote2_2x2_continuum.get_config()
    parent_key = jax.random.PRNGKey(19)
    pos_key, spin_key = jax.random.split(parent_key)
    batch = 512
    x, _ = train.init_electrons(
        pos_key,
        cfg.system.molecule,
        (8, 0),
        batch_size=batch,
        init_width=1.0,
        core_electrons={},
        ndim=2,
        lattice=jnp.eye(2),
    )
    s = jax.random.uniform(
        spin_key, shape=(batch, 8), minval=0.0, maxval=2.0 * jnp.pi
    )
    max_diff = float(jnp.max(jnp.abs(2.0 * jnp.pi * x[: batch // 2].ravel() - s.ravel())))
    self.assertGreater(max_diff, 1.0)
    corr = float(
        np.corrcoef(
            np.asarray(x[:, :8]).ravel(), np.asarray(s).ravel()
        )[0, 1]
    )
    self.assertLess(abs(corr), 0.1)

  def test_explicit_user_overrides_preserved_on_resolve(self):
    cfg = tmote2_2x2_continuum.get_config()
    self.assertIsNone(cfg.observables.chern_polarization)
    cfg.mcmc.move_width = 7.5
    cfg.optim.energy_scale = 1.23e-4
    cfg.observables.chern_polarization = True
    r = base_config.resolve(cfg)
    self.assertAlmostEqual(float(r.mcmc.move_width), 7.5, places=10)
    self.assertAlmostEqual(float(r.optim.energy_scale), 1.23e-4, places=12)
    self.assertTrue(r.observables.chern_polarization)

    # Explicit chern_polarization=False MUST survive even when switching filling
    # from fractional to integer before base_config.resolve().
    cfg_override_false = tmote2_2x2_continuum.get_config()
    cfg_override_false.system.spinor_moire.filling_num = 1
    cfg_override_false.system.spinor_moire.filling_den = 1
    cfg_override_false.observables.chern_polarization = False
    r_false = base_config.resolve(cfg_override_false)
    self.assertFalse(r_false.observables.chern_polarization)

    # Leaving chern_polarization=None auto-enables on integer filling 1/1.
    cfg_auto_true = tmote2_2x2_continuum.get_config()
    cfg_auto_true.system.spinor_moire.filling_num = 1
    cfg_auto_true.system.spinor_moire.filling_den = 1
    r_auto_true = base_config.resolve(cfg_auto_true)
    self.assertTrue(r_auto_true.observables.chern_polarization)

    # Explicit user override of chern_polarization=False on integer preset survives.
    cfg_int = tmote2_2x2_continuum.build_preset_config('n1_fm')
    cfg_int.observables.chern_polarization = False
    r_int = base_config.resolve(base_config.resolve(cfg_int))
    self.assertFalse(r_int.observables.chern_polarization)

    # When scale_by_moire_energy=True and energy_scale is unset, finalize sets
    # energy_scale to hbar^2 / (2 m* a_M^2), matching geometry.resolve_moire_energy_scale.
    cfg_scale = tmote2_2x2_continuum.get_config()
    cfg_scale.optim.scale_by_moire_energy = True
    r_scale = base_config.resolve(cfg_scale)
    expected_moire_scale = geometry.resolve_moire_energy_scale(r_scale)
    self.assertTrue(r_scale.optim.scale_by_moire_energy)
    self.assertAlmostEqual(
        float(r_scale.optim.energy_scale), expected_moire_scale, places=14
    )
    # Re-resolving and apply_moire_energy_scale_config remain idempotent.
    r_scale2 = base_config.resolve(r_scale)
    self.assertAlmostEqual(
        float(r_scale2.optim.energy_scale), expected_moire_scale, places=14
    )
    geometry.apply_moire_energy_scale_config(r_scale2)
    self.assertAlmostEqual(
        float(r_scale2.optim.energy_scale), expected_moire_scale, places=14
    )

  def test_negative_guardrails(self):
    charges = jnp.zeros(1)
    with self.assertRaisesRegex(ValueError, 'complex_output=True'):
      networks.make_fermi_net(
          (2, 0), charges, ndim=2, complex_output=False, continuous_spin=True
      )
    with self.assertRaisesRegex(ValueError, 'agp=True'):
      networks.make_fermi_net(
          (1, 1),
          charges,
          ndim=2,
          complex_output=True,
          continuous_spin=True,
          agp=True,
      )
    with self.assertRaisesRegex(ValueError, 'complex_output=True'):
      psiformer.make_fermi_net(
          (2, 0),
          charges,
          ndim=2,
          complex_output=False,
          continuous_spin=True,
          num_layers=1,
          num_heads=1,
          heads_dim=4,
          mlp_hidden_dims=(8,),
          use_layer_norm=True,
          tf32=False,
      )
    with self.assertRaisesRegex(ValueError, 'pair'):
      mcmc.make_mcmc_step(
          lambda *a: jnp.zeros(4),
          4,
          ndim=2,
          nspins=(2, 2),
          pair_prob=0.2,
          pair_radius=1.0,
          continuous_spin=True,
      )
    # Strict integer validation rejecting floats and booleans instead of truncating.
    with self.assertRaisesRegex(ValueError, 'integer'):
      tmd_homobilayer.build_tmd_homobilayer_model(
          supercell_matrix=np.array([[1.5, 0.0], [0.0, 2.0]])
      )
    with self.assertRaisesRegex(ValueError, 'integer'):
      tmd_homobilayer.build_tmd_homobilayer_model(
          supercell_matrix=((3, True), (0, 4))
      )
    with self.assertRaisesRegex(ValueError, 'integer'):
      tmd_homobilayer.build_tmd_homobilayer_model(
          supercell_matrix=((3.00002, 0), (0, 4))
      )
    with self.assertRaisesRegex(ValueError, 'integer'):
      tmd_homobilayer.build_tmd_homobilayer_model(supercell=(3.5, 4))
    with self.assertRaisesRegex(ValueError, 'integer'):
      tmd_homobilayer.build_tmd_homobilayer_model(supercell=(True, 4))
    cfg_bad_int = tmote2_2x2_continuum.get_config()
    cfg_bad_int.system.spinor_moire.electrons = (2.5, 0)
    with self.assertRaisesRegex(ValueError, 'integer'):
      base_config.resolve(cfg_bad_int)
    cfg_bad_fill = tmote2_2x2_continuum.get_config()
    cfg_bad_fill.system.spinor_moire.filling_num = 2.5
    with self.assertRaisesRegex(ValueError, 'integer'):
      base_config.resolve(cfg_bad_fill)
    with self.assertRaisesRegex(ValueError, 'integer'):
      observables.make_layer_pseudospin(lambda *a: (0.0, 0.0), (2.5, 0))
    # train.py guardrail for nuclear-distance scaling under periodic continuous_spin.
    cfg_nuc = tmote2_2x2_continuum.get_config()
    cfg_nuc.system.spinor_moire.supercell = (2, 2)
    cfg_nuc.system.spinor_moire.electrons = (2, 0)
    cfg_nuc.batch_size = 4
    cfg_nuc.mcmc.scale_by_nuclear_distance = True
    cfg_nuc = base_config.resolve(cfg_nuc)
    with self.assertRaisesRegex(ValueError, 'scale_by_nuclear_distance'):
      train.train(cfg_nuc)
    # UHF pretraining guardrail for spinor_hamiltonian.
    cfg = tmote2_2x2_continuum.get_config()
    cfg.system.spinor_moire.supercell = (2, 2)
    cfg.system.spinor_moire.electrons = (2, 0)
    cfg = base_config.resolve(cfg)
    with self.assertRaises(NotImplementedError):
      uhf_pretrain.solve_moire_plane_wave_uhf(cfg)
    # train.py guardrails for spin_energy > 0 and states > 0.
    cfg_se = tmote2_2x2_continuum.get_config()
    cfg_se.system.spinor_moire.supercell = (2, 2)
    cfg_se.system.spinor_moire.electrons = (2, 0)
    cfg_se.batch_size = 4
    cfg_se.optim.spin_energy = 0.5
    cfg_se = base_config.resolve(cfg_se)
    with self.assertRaisesRegex(ValueError, 'spin_energy'):
      train.train(cfg_se)
    cfg_st = tmote2_2x2_continuum.get_config()
    cfg_st.system.spinor_moire.supercell = (2, 2)
    cfg_st.system.spinor_moire.electrons = (2, 0)
    cfg_st.batch_size = 4
    cfg_st.system.states = 2
    cfg_st = base_config.resolve(cfg_st)
    with self.assertRaisesRegex(ValueError, 'states'):
      train.train(cfg_st)

  def test_backwards_compatibility_bit_for_bit_and_signatures(self):
    # Positional signature backwards compatibility.
    fn_sig = inspect.signature(networks.make_fermi_net)
    self.assertEqual(list(fn_sig.parameters.keys())[:2], ['nspins', 'charges'])
    self.assertFalse(fn_sig.parameters['continuous_spin'].default)

    mcmc_sig = inspect.signature(mcmc.make_mcmc_step)
    self.assertFalse(mcmc_sig.parameters['continuous_spin'].default)

    # Bit-for-bit identical FermiNet output when continuous_spin=False (default).
    lat = jnp.asarray(geometry.triangular_lattice(10.0), dtype=jnp.float32)
    fl = pbc_feature_layer.make_pbc_feature_layer(
        natoms=1, nspins=(2, 1), ndim=2, lattice=lat, include_r_ae=False
    )
    kpts = pbc_envelopes.make_kpoints(lat, (2, 1), ndim=2)
    env = pbc_envelopes.make_multiwave_envelope(kpts)
    net_default = networks.make_fermi_net(
        (2, 1),
        jnp.zeros(1),
        ndim=2,
        lattice=lat,
        determinants=2,
        envelope=env,
        feature_layer=fl,
        complex_output=True,
        hidden_dims=((8, 4),),
    )
    net_explicit = networks.make_fermi_net(
        (2, 1),
        jnp.zeros(1),
        ndim=2,
        lattice=lat,
        determinants=2,
        envelope=env,
        feature_layer=fl,
        complex_output=True,
        continuous_spin=False,
        hidden_dims=((8, 4),),
    )
    p1 = net_default.init(jax.random.PRNGKey(0))
    p2 = net_explicit.init(jax.random.PRNGKey(0))
    jax.tree_util.tree_map(np.testing.assert_array_equal, p1, p2)
    pos = jnp.linspace(0.1, 2.0, 6, dtype=jnp.float32)
    spins = jnp.array([1.0, 1.0, -1.0], dtype=jnp.float32)
    out1 = net_default.apply(p1, pos, spins, jnp.zeros((1, 2)), jnp.zeros(1))
    out2 = net_explicit.apply(p2, pos, spins, jnp.zeros((1, 2)), jnp.zeros(1))
    np.testing.assert_array_equal(out1[0], out2[0])
    np.testing.assert_array_equal(out1[1], out2[1])

  def test_gradient_health_all_leaves_nonzero_and_finite(self):
    cfg = tmote2_2x2_continuum.get_config()
    cfg.system.spinor_moire.supercell = (2, 2)
    cfg.system.spinor_moire.electrons = (2, 0)
    cfg.system.spinor_moire.ewald_gmax = 12
    cfg.network.ferminet.hidden_dims = ((12, 6), (12, 6))
    cfg.network.determinants = 1
    cfg = base_config.resolve(cfg)

    fl = pbc_feature_layer.make_pbc_feature_layer(
        natoms=1, nspins=cfg.system.electrons, ndim=2,
        **cfg.network.make_feature_layer_kwargs,
    )
    env = pbc_envelopes.make_complex_plane_wave_envelope(
        **cfg.network.make_envelope_kwargs
    )
    charges = jnp.zeros(1)
    net = networks.make_fermi_net(
        cfg.system.electrons,
        charges,
        ndim=2,
        lattice=cfg.system.lattice,
        determinants=cfg.network.determinants,
        envelope=env,
        feature_layer=fl,
        jastrow='none',
        complex_output=True,
        continuous_spin=True,
        full_det=False,
        hidden_dims=cfg.network.ferminet.hidden_dims,
    )
    params = net.init(jax.random.PRNGKey(5))

    def log_net(p, pos, spins, atoms, ch):
      ph, la = net.apply(p, pos, spins, atoms, ch)
      return la + 1.0j * ph

    le_fn = spinor_hamiltonian.local_energy(
        net.apply,
        charges,
        cfg.system.electrons,
        ndim=2,
        complex_output=True,
        laplacian_method='folx',
        **cfg.system.make_local_energy_kwargs,
    )
    loss_fn = qmc_loss.make_loss(
        log_net, le_fn, complex_output=True, energy_scale=cfg.optim.energy_scale
    )
    rng = np.random.default_rng(11)
    batch = 8
    pos = jnp.asarray(
        (rng.uniform(0.0, 1.0, size=(batch, 2, 2)) @ cfg.system.lattice.T).reshape(batch, -1),
        dtype=jnp.float32,
    )
    spins = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=(batch, 2)), dtype=jnp.float32)
    data = networks.FermiNetData(
        positions=pos,
        spins=spins,
        atoms=jnp.zeros((batch, 1, 2), dtype=jnp.float32),
        charges=jnp.zeros((batch, 1), dtype=jnp.float32),
    )
    # Run inside pmap over 1 device because loss.make_loss calls constants.pmean.
    val_and_grad = jax.pmap(
        jax.value_and_grad(loss_fn, argnums=0, has_aux=True),
        axis_name=constants.PMAP_AXIS_NAME,
    )
    params_rep = jax.tree_util.tree_map(lambda x: x[None], params)
    data_rep = jax.tree_util.tree_map(lambda x: x[None], data)
    (loss_val, _), grads = val_and_grad(
        params_rep, jax.random.PRNGKey(0)[None], data_rep
    )
    self.assertTrue(np.isfinite(float(loss_val[0])))
    for path, g in jax.tree_util.tree_leaves_with_path(grads):
      arr = np.asarray(g)
      self.assertTrue(np.all(np.isfinite(arr)), f'Non-finite grad at {path}')
      self.assertGreater(
          float(np.max(np.abs(arr))), 0.0, f'Zero grad at {path}'
      )

  @parameterized.named_parameters(
      ('ferminet_kfac_folx', 'ferminet', 'kfac', 'complex_pw_trainable', (2, 0)),
      ('psiformer_adam_folx', 'psiformer', 'adam', 'complex_pw_fixed', (0, 2)),
  )
  def test_end_to_end_training_and_checkpoint_roundtrip(
      self, net_type, optimizer_name, env_type, electrons
  ):
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = tmote2_2x2_continuum.get_config()
      # Use 2x1 supercell with 2 holes (integer per-spin filling nu=1) so
      # chern_polarization is physically well-defined and auto-enabled.
      cfg.system.spinor_moire.supercell = (2, 1)
      cfg.system.spinor_moire.electrons = electrons
      cfg.system.spinor_moire.ewald_gmax = 8
      cfg.system.spinor_moire.envelope_type = env_type
      cfg.network.network_type = net_type
      if net_type == 'ferminet':
        cfg.network.ferminet.hidden_dims = ((8, 4),)
      else:
        cfg.network.psiformer.num_layers = 1
        cfg.network.psiformer.num_heads = 2
        cfg.network.psiformer.heads_dim = 4
        cfg.network.psiformer.mlp_hidden_dims = (8,)
      cfg.network.determinants = 1
      cfg.batch_size = 8
      cfg.optim.optimizer = optimizer_name
      cfg.optim.iterations = 2
      cfg.optim.laplacian = 'folx'
      cfg.mcmc.burn_in = 1
      cfg.mcmc.steps = 8
      cfg.mcmc.spin_move_prob = 0.25
      cfg.mcmc.joint_move_prob = 0.25
      cfg.mcmc.adapt_frequency = 1
      cfg.debug.deterministic = True
      cfg.debug.check_nan = True
      cfg.log.save_path = tmpdir
      cfg.log.save_frequency = 0.0
      cfg.log.stats_frequency = 1
      cfg = base_config.resolve(cfg)
      self.assertTrue(cfg.observables.chern_polarization)

      train.train(cfg)

      stats_csv = os.path.join(tmpdir, 'train_stats.csv')
      self.assertTrue(os.path.exists(stats_csv))
      with open(stats_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
      self.assertEqual(len(rows), 2)
      active_chern_col = 'chern_arg_up' if electrons[0] > 0 else 'chern_arg_dn'
      for col in (
          'energy',
          'pmove',
          'pmove_pos',
          'pmove_spin',
          'pmove_joint',
          'width_pos',
          'width_spin',
          'sigma_z',
          active_chern_col,
      ):
        self.assertIn(col, rows[0])
        self.assertTrue(np.isfinite(float(rows[-1][col])))

      # Verify checkpoint restore preserves continuous spins and 2-element mcmc_width.
      ckpt_file = checkpoint.find_last_checkpoint(tmpdir)
      self.assertIsNotNone(ckpt_file)
      t_restored, data_r, _, _, width_r, _ = checkpoint.restore(
          ckpt_file, cfg.batch_size
      )
      self.assertEqual(t_restored, 2)
      self.assertEqual(width_r.shape[-1], 2)
      self.assertTrue(np.all(np.asarray(data_r.spins) >= 0.0))
      self.assertTrue(np.all(np.asarray(data_r.spins) < 2.0 * np.pi))

      # Resume for 1 more step from the saved checkpoint.
      cfg.optim.iterations = 3
      train.train(cfg)
      with open(stats_csv, 'r', encoding='utf-8') as f:
        rows_resumed = list(csv.DictReader(f))
      self.assertGreaterEqual(len(rows_resumed), 3)

      # Verify inference mode (optimizer='none', burn_in=0, adapt_frequency=0)
      # restoring from the trained checkpoint without errors.
      with tempfile.TemporaryDirectory() as inf_dir:
        cfg_inf = tmote2_2x2_continuum.get_config()
        cfg_inf.system.spinor_moire.supercell = (2, 1)
        cfg_inf.system.spinor_moire.electrons = electrons
        cfg_inf.system.spinor_moire.ewald_gmax = 8
        cfg_inf.system.spinor_moire.envelope_type = env_type
        cfg_inf.network.network_type = net_type
        if net_type == 'ferminet':
          cfg_inf.network.ferminet.hidden_dims = ((8, 4),)
        else:
          cfg_inf.network.psiformer.num_layers = 1
          cfg_inf.network.psiformer.num_heads = 2
          cfg_inf.network.psiformer.heads_dim = 4
          cfg_inf.network.psiformer.mlp_hidden_dims = (8,)
        cfg_inf.network.determinants = 1
        cfg_inf.batch_size = 8
        cfg_inf.optim.optimizer = 'none'
        cfg_inf.optim.iterations = 1
        cfg_inf.optim.laplacian = 'folx'
        cfg_inf.mcmc.burn_in = 0
        cfg_inf.mcmc.steps = 4
        cfg_inf.mcmc.spin_move_prob = 0.25
        cfg_inf.mcmc.joint_move_prob = 0.25
        cfg_inf.mcmc.adapt_frequency = 0
        cfg_inf.debug.deterministic = True
        cfg_inf.log.restore_path = tmpdir
        cfg_inf.log.save_path = inf_dir
        cfg_inf.log.save_frequency = 0.0
        cfg_inf.log.stats_frequency = 1
        cfg_inf = base_config.resolve(cfg_inf)
        train.train(cfg_inf)
        inf_csv = os.path.join(inf_dir, 'train_stats.csv')
        self.assertTrue(os.path.exists(inf_csv))
        with open(inf_csv, 'r', encoding='utf-8') as f:
          inf_rows = list(csv.DictReader(f))
        self.assertEqual(len(inf_rows), 1)
        self.assertTrue(np.isfinite(float(inf_rows[0]['energy'])))


class Falko2x2AnisotropicMultiValleyTest(parameterized.TestCase):
  """Tests anisotropic mass tensors, general Fourier 2x2 potentials, and Fal'ko Q-valleys."""

  def test_falko_2x2_grid_eigenvalues_weights_and_fourier_extraction(self):
    model = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=2.0, fourier_cutoff=12, grid_n=64
    )
    for v_idx in range(3):
      h_bb, h_tt, t_bt = tmose2_continuum.extract_falko_2x2_valley_grids_mev(
          model, valley_index=v_idx, subtract_reference_mean=True, reference_valley_index=0
      )
      valley = model.valleys[v_idx]
      ref_shift = model.valleys[0].mean_energy_mev
      # Lower eigenvalue of [[H_bb, T_bt], [T_bt*, H_tt]] equals v_eff - ref_shift identically.
      lam_minus = 0.5 * (h_bb + h_tt) - np.sqrt(
          np.abs(t_bt) ** 2 + 0.25 * (h_bb - h_tt) ** 2
      )
      np.testing.assert_allclose(
          lam_minus, valley.v_eff_mev - ref_shift, rtol=1e-12, atol=1e-12
      )
      # Fourier extraction matches the grid to sub-meV accuracy.
      pot = tmose2_continuum.extract_falko_2x2_fourier_potential(
          model, valley_index=v_idx, fourier_cutoff=12, reference_valley_index=0
      )
      self.assertLess(pot['fourier_rms_error_ha'] * tmose2_continuum.HARTREE_TO_MEV, 0.1)
      self.assertLess(pot['fourier_max_error_ha'] * tmose2_continuum.HARTREE_TO_MEV, 1.0)
      # Verify evaluation on a sample of real-space grid points matches FFT reconstruction.
      n_g = h_bb.shape[0]
      s_pts = np.array([[0.0, 0.0], [0.25, 0.5], [0.375, 0.125]])
      with _enable_x64():
        r_bohr = jnp.asarray(s_pts @ model.primitive_lattice_bohr.T, dtype=jnp.float64)
        eb, et, eo = spinor_hamiltonian.evaluate_fourier_2x2_potential(r_bohr, pot)
      for idx_pt, (f1, f2) in enumerate(s_pts):
        i1 = int(round(f1 * n_g)) % n_g
        i2 = int(round(f2 * n_g)) % n_g
        self.assertAlmostEqual(
            float(eb[idx_pt]) * tmose2_continuum.HARTREE_TO_MEV,
            float(h_bb[i1, i2]),
            delta=0.5,
        )
        self.assertAlmostEqual(
            float(et[idx_pt]) * tmose2_continuum.HARTREE_TO_MEV,
            float(h_tt[i1, i2]),
            delta=0.5,
        )
        self.assertLess(
            abs(complex(eo[idx_pt]) * tmose2_continuum.HARTREE_TO_MEV - complex(t_bt[i1, i2])),
            0.5,
        )

  def test_falko_2x2_gamma_band_matches_adiabatic_scalar_in_heavy_mass_limit(self):
    """Full 2x2 Fal'ko Q-valley Gamma energy agrees closely with adiabatic scalar."""
    model = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=2.0, fourier_cutoff=8, grid_n=64
    )
    pot = tmose2_continuum.extract_falko_2x2_fourier_potential(
        model, valley_index=0, fourier_cutoff=8, subtract_reference_mean=False
    )
    mt = np.asarray(model.valleys[0].mass_tensor_m0, dtype=np.float64)
    # 1. Physical HSE mass: 2x2 lowest Gamma band sits within ~1 meV of adiabatic scalar.
    e_2x2, _, _ = spinor_hamiltonian.solve_fourier_2x2_single_particle_bands(
        model.primitive_lattice_bohr,
        np.zeros((1, 2)),
        pot,
        mass_tensor=mt,
        pw_cutoff=7,
        num_bands=2,
    )
    e_2x2_mev = float(e_2x2[0, 0]) * tmose2_continuum.HARTREE_TO_MEV
    e_adiab_mev = float(model.valleys[0].gamma_energies_mev[0])
    # Non-adiabatic quantum-metric correction is small and positive for the ~350 meV gap.
    self.assertAlmostEqual(e_2x2_mev, e_adiab_mev, delta=1.5)
    self.assertGreaterEqual(e_2x2_mev, e_adiab_mev - 0.1)

    # 2. Heavy-mass limit (M -> 100*M): non-adiabatic O(1/m) term shrinks and both
    #    approach min_r V_eff(r).
    e_heavy, _, _ = spinor_hamiltonian.solve_fourier_2x2_single_particle_bands(
        model.primitive_lattice_bohr,
        np.zeros((1, 2)),
        pot,
        mass_tensor=100.0 * mt,
        pw_cutoff=7,
        num_bands=1,
    )
    e_adiab_heavy = tmose2_continuum._solve_gamma_miniband_energies_mev(
        model.valleys[0].v_eff_mev,
        2.0 * np.pi * np.linalg.inv(model.primitive_lattice_nm),
        tuple(tuple(row) for row in (100.0 * mt).tolist()),
        pw_cutoff=7,
        n_states=1,
    )[0]
    self.assertAlmostEqual(
        float(e_heavy[0, 0]) * tmose2_continuum.HARTREE_TO_MEV,
        float(e_adiab_heavy),
        delta=0.1,
    )

  @parameterized.named_parameters(
      ('1valley_pol', (2, 0), 1),
      ('1valley_unpol', (1, 1), 1),
      ('2valley_4ch', (1, 1, 1, 0), 2),
      ('3valley_6ch', (1, 0, 1, 0, 1, 0), 3),
  )
  def test_anisotropic_falko_2x2_multivalley_zero_variance_slater_eigenstates(
      self, nspins, n_valleys
  ):
    """Exact zero-variance eigenstates for anisotropic 2x2 Fal'ko multi-valley H."""
    with _enable_x64():
      model = tmose2_continuum.build_tmose2_continuum_model(
          nu_filling=2.0, fourier_cutoff=4, grid_n=32
      )
      prim = model.primitive_lattice_bohr
      sim = prim @ np.array([[2, 0], [0, 1]], dtype=np.float64)

      pots = []
      mts = []
      k_plus_ch = []
      k_minus_ch = []
      b_prim = 2.0 * np.pi * np.linalg.inv(prim)
      for v_idx in range(n_valleys):
        p_pos = tmose2_continuum.extract_falko_2x2_fourier_potential(
            model, valley_index=v_idx, fourier_cutoff=2, conjugate_tunneling=False
        )
        p_neg = tmose2_continuum.extract_falko_2x2_fourier_potential(
            model, valley_index=v_idx, fourier_cutoff=2, conjugate_tunneling=True
        )
        mt = np.asarray(model.valleys[v_idx].mass_tensor_m0, dtype=np.float64)
        kp = (0.15 + 0.05 * v_idx) * b_prim[0] - 0.07 * b_prim[1]
        km = -0.08 * b_prim[0] + (0.12 - 0.03 * v_idx) * b_prim[1]
        pots.extend([p_pos, p_neg])
        mts.extend([mt, mt])
        k_plus_ch.extend([kp, -kp])
        k_minus_ch.extend([km, -km])

      k_plus_arr = np.asarray(k_plus_ch, dtype=np.float64)
      k_minus_arr = np.asarray(k_minus_ch, dtype=np.float64)
      twist_k = 0.09 * b_prim[0] - 0.14 * b_prim[1]
      vz = 2.5 / tmose2_continuum.HARTREE_TO_MEV

      slater_fn, e_exact = spinor_hamiltonian.make_exact_noninteracting_fourier_2x2_slater_fn(
          prim,
          sim,
          nspins,
          pots,
          mass_tensor=mts,
          k_plus=k_plus_arr,
          k_minus=k_minus_arr,
          twist_momentum=twist_k,
          displacement_field=vz,
          pw_cutoff=12,
      )
      le_kwargs = dict(
          lattice=sim,
          moire_lattice=prim,
          mass_tensor=mts,
          k_plus=k_plus_arr,
          k_minus=k_minus_arr,
          twist_momentum=twist_k,
          fourier_2x2_potentials=pots,
          displacement_field=vz,
          include_coulomb=False,
      )
      e_folx = spinor_hamiltonian.local_energy(
          slater_fn, jnp.zeros(1), nspins, laplacian_method='folx', **le_kwargs
      )
      e_def = spinor_hamiltonian.local_energy(
          slater_fn, jnp.zeros(1), nspins, laplacian_method='default', **le_kwargs
      )
      e_scan = spinor_hamiltonian.local_energy(
          slater_fn,
          jnp.zeros(1),
          nspins,
          laplacian_method='default',
          use_scan=True,
          **le_kwargs,
      )
      rng = np.random.default_rng(900 + n_valleys + sum(nspins))
      n_tot = sum(nspins)
      pos = jnp.asarray((rng.uniform(0.1, 0.9, size=(n_tot, 2)) @ sim.T).reshape(-1))
      spins = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=(n_tot,)))
      data = networks.FermiNetData(
          positions=pos, spins=spins, atoms=jnp.zeros((1, 2)), charges=jnp.zeros(1)
      )
      v_folx, _ = e_folx({}, jax.random.PRNGKey(0), data)
      v_def, _ = e_def({}, jax.random.PRNGKey(0), data)
      v_scan, _ = e_scan({}, jax.random.PRNGKey(0), data)
      np.testing.assert_allclose(v_folx, v_def, rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(v_folx, v_scan, rtol=1e-12, atol=1e-12)
      self.assertLess(abs(complex(v_folx) - e_exact), 1e-10)

  def test_correlated_2valley_anisotropic_falko_finite_d_matches_discrete_2N(self):
    """Verifies correlated 4-channel anisotropic 2x2 FermiNet + finite-d vs 2^N discrete."""
    with _enable_x64():
      model = tmose2_continuum.build_tmose2_continuum_model(
          nu_filling=2.0, fourier_cutoff=4, grid_n=32
      )
      prim = model.primitive_lattice_bohr
      sim = prim.copy()
      nspins = (1, 1, 1, 0)
      n_tot = 3
      pots = [
          tmose2_continuum.extract_falko_2x2_fourier_potential(
              model, valley_index=0, fourier_cutoff=4, conjugate_tunneling=False
          ),
          tmose2_continuum.extract_falko_2x2_fourier_potential(
              model, valley_index=0, fourier_cutoff=4, conjugate_tunneling=True
          ),
          tmose2_continuum.extract_falko_2x2_fourier_potential(
              model, valley_index=1, fourier_cutoff=4, conjugate_tunneling=False
          ),
          tmose2_continuum.extract_falko_2x2_fourier_potential(
              model, valley_index=1, fourier_cutoff=4, conjugate_tunneling=True
          ),
      ]
      mt0 = np.asarray(model.valleys[0].mass_tensor_m0, dtype=np.float64)
      mt1 = np.asarray(model.valleys[1].mass_tensor_m0, dtype=np.float64)
      mts = [mt0, mt0, mt1, mt1]
      b_prim = 2.0 * np.pi * np.linalg.inv(prim)
      kp_arr = np.array([
          0.1 * b_prim[0], -0.1 * b_prim[0], 0.08 * b_prim[1], -0.08 * b_prim[1]
      ])
      km_arr = np.array([
          -0.06 * b_prim[1], 0.06 * b_prim[1], 0.05 * b_prim[0], -0.05 * b_prim[0]
      ])
      d_bohr = 0.67 * tmd_homobilayer.NM_TO_BOHR
      eps = tmose2_continuum.DEFAULT_DIELECTRIC_CONSTANT

      fl = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins,
          ndim=2,
          lattice=sim,
          primitive_lattice=sim,
          include_r_ae=False,
          distance_scale=geometry.average_lattice_period(prim),
      )
      mbz_kpts = tmd_homobilayer.make_supercell_mbz_kpoints(prim, sim)
      env = pbc_envelopes.make_complex_plane_wave_envelope(mbz_kpts, trainable=True)
      charges = jnp.zeros(1)
      net = networks.make_fermi_net(
          nspins,
          charges,
          ndim=2,
          lattice=sim,
          determinants=2,
          envelope=env,
          feature_layer=fl,
          jastrow='none',
          complex_output=True,
          continuous_spin=True,
          full_det=True,
          hidden_dims=((12, 6),),
      )
      params = net.init(jax.random.PRNGKey(29))
      rng = np.random.default_rng(404)
      pos = jnp.asarray((rng.uniform(0.1, 0.9, size=(n_tot, 2)) @ sim.T).reshape(-1))
      spins = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=(n_tot,)))
      atoms = jnp.zeros((1, 2))
      data = networks.FermiNetData(positions=pos, spins=spins, atoms=atoms, charges=charges)

      le_kwargs = dict(
          lattice=sim,
          moire_lattice=prim,
          mass_tensor=mts,
          k_plus=kp_arr,
          k_minus=km_arr,
          fourier_2x2_potentials=pots,
          dielectric_constant=eps,
          interlayer_distance=d_bohr,
          ewald_gmax=20,
          nlatvec=1,
          include_coulomb=True,
          include_madelung=True,
      )
      e_folx, _ = spinor_hamiltonian.local_energy(
          net.apply, charges, nspins, laplacian_method='folx', **le_kwargs
      )(params, jax.random.PRNGKey(0), data)
      e_def, _ = spinor_hamiltonian.local_energy(
          net.apply, charges, nspins, laplacian_method='default', **le_kwargs
      )(params, jax.random.PRNGKey(0), data)
      np.testing.assert_allclose(e_folx, e_def, rtol=1e-11, atol=1e-11)

      # Independent brute-force 2^N discrete spinor evaluation with anisotropic M_i^{-1}.
      def _psi_comp(p, tau_t):
        acc = 0.0 + 0.0j
        for bits in itertools.product((0, 1), repeat=n_tot):
          sv = jnp.asarray([0.0 if b == 0 else 0.5 * np.pi for b in bits], dtype=p.dtype)
          ph, la = net.apply(params, p, sv, atoms, charges)
          val = jnp.exp(la) * (jnp.cos(ph) + 1.0j * jnp.sin(ph))
          w = 1.0 + 0.0j
          for b, t in zip(bits, tau_t):
            w = w * (0.5 if b == 0 else (-0.5j if t == 0 else 0.5j))
          acc = acc + w * val
        return acc

      coords_np = np.asarray(pos).reshape(n_tot, 2)
      m_inv_list = [np.linalg.inv(mt0), np.linalg.inv(mt0), np.linalg.inv(mt1)]
      pot_p = [pots[0], pots[1], pots[2]]
      hb_p, ht_p, off_p = [], [], []
      for i in range(n_tot):
        b_i, t_i, o_i = spinor_hamiltonian.evaluate_fourier_2x2_potential(
            jnp.asarray(coords_np[i : i + 1]),
            spinor_hamiltonian._normalize_fourier_2x2_potential_dict(pot_p[i]),
        )
        hb_p.append(float(b_i[0]))
        ht_p.append(float(t_i[0]))
        off_p.append(complex(o_i[0]))

      ew_cop = ewald.BilayerEwaldSum(
          lattice=sim, nspins=(n_tot, 0), interlayer_distance=0.0,
          dielectric_constant=eps, ewald_gmax=20, nlatvec=1,
          include_capacitor=False, allow_charged_capacitor=True, same_charge_valleys=True,
      )
      u_cop = float(ew_cop.energy(pos))
      dv_mat = np.asarray(
          spinor_hamiltonian._make_layer_resolved_coulomb_diff_fn(
              sim, d_bohr, eps, 20, 1, None
          )(jnp.asarray(coords_np)),
          dtype=np.float64,
      )

      psi_tau, h_psi_tau = {}, {}
      for tau in itertools.product((0, 1), repeat=n_tot):
        re_fn = lambda p, _tau=tau: jnp.real(_psi_comp(p, _tau))
        im_fn = lambda p, _tau=tau: jnp.imag(_psi_comp(p, _tau))
        val = complex(re_fn(pos)) + 1j * complex(im_fn(pos))
        g = (np.asarray(jax.grad(re_fn)(pos)) + 1j * np.asarray(jax.grad(im_fn)(pos))).reshape(n_tot, 2)
        h = np.asarray(jax.hessian(re_fn)(pos)) + 1j * np.asarray(jax.hessian(im_fn)(pos))
        t_val = 0.0 + 0.0j
        v_diag = 0.0
        for i, t in enumerate(tau):
          h_ii = h[2 * i : 2 * i + 2, 2 * i : 2 * i + 2]
          m_inv = m_inv_list[i]
          k_l = kp_arr[i] if t == 0 else km_arr[i]
          t_val += 0.5 * (
              -np.sum(m_inv * h_ii)
              + 2j * (k_l @ m_inv @ g[i])
              + (k_l @ m_inv @ k_l) * val
          )
          v_diag += hb_p[i] if t == 0 else ht_p[i]
        u_tau = u_cop
        for i in range(n_tot):
          for j in range(i + 1, n_tot):
            if tau[i] != tau[j]:
              u_tau += dv_mat[i, j]
        psi_tau[tau] = val
        h_psi_tau[tau] = t_val + (v_diag + u_tau) * val
      for tau in itertools.product((0, 1), repeat=n_tot):
        for i, t in enumerate(tau):
          tf = list(tau)
          tf[i] = 1 - t
          hop = off_p[i] if t == 0 else np.conj(off_p[i])
          h_psi_tau[tau] += hop * psi_tau[tuple(tf)]
      s_np = np.asarray(spins)
      num = den = 0.0 + 0.0j
      for tau in itertools.product((0, 1), repeat=n_tot):
        w = 1.0 + 0.0j
        for i, t in enumerate(tau):
          w *= np.exp(1j * s_np[i]) if t == 0 else np.exp(-1j * s_np[i])
        num += h_psi_tau[tau] * w
        den += psi_tau[tau] * w
      np.testing.assert_allclose(e_folx, num / den, rtol=1e-11, atol=1e-11)

  def test_tmose2_0deg_cb_2x2_config_and_e2e_training(self):
    """Tests 1-, 2-, and 3-valley Fal'ko 2x2 P-MoSe2 config + E2E finite-d training."""
    # 1. Config resolution & idempotency across 1-, 2-, and 3-valley modes.
    for two_v, three_v, expected_elec in (
        (False, False, (4, 4)),
        (True, False, (2, 2, 2, 2)),
        (False, True, (2, 2, 1, 1, 1, 1)),
    ):
      c = tmose2_0deg_cb_2x2.get_config()
      c.system.spinor_moire.fourier_cutoff = 4
      c.system.spinor_moire.grid_n = 32
      c.system.spinor_moire.two_valley = two_v
      c.system.spinor_moire.three_valley = three_v
      if three_v:
        c.system.spinor_moire.q1_electrons_per_cell = 1.0
        c.system.spinor_moire.q2_electrons_per_cell = 0.5
      r1 = base_config.resolve(c)
      r2 = base_config.resolve(r1)
      self.assertEqual(tuple(r1.system.electrons), expected_elec)
      self.assertEqual(tuple(r2.system.electrons), expected_elec)
      np.testing.assert_allclose(r1.system.lattice, r2.system.lattice, atol=1e-12)
      self.assertAlmostEqual(
          float(r1.optim.energy_scale), float(r2.optim.energy_scale), places=14
      )

    # 2. scale_by_moire_energy=True works cleanly with anisotropic mass_tensor.
    c_sc = tmose2_0deg_cb_2x2.get_config()
    c_sc.system.spinor_moire.fourier_cutoff = 4
    c_sc.system.spinor_moire.grid_n = 32
    c_sc.optim.scale_by_moire_energy = True
    r_sc = base_config.resolve(c_sc)
    expected_scale = geometry.resolve_moire_energy_scale(r_sc)
    self.assertAlmostEqual(float(r_sc.optim.energy_scale), expected_scale, places=14)

    # 3. End-to-end 2-valley Fal'ko 2x2 finite-d KFAC + folx training roundtrip!
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = tmose2_0deg_cb_2x2.get_config()
      cfg.system.spinor_moire.supercell_matrix = ((1, 0), (0, 1))
      cfg.system.spinor_moire.two_valley = True
      cfg.system.spinor_moire.electrons = (1, 1, 1, 0)
      cfg.system.spinor_moire.fourier_cutoff = 4
      cfg.system.spinor_moire.grid_n = 32
      cfg.system.spinor_moire.interlayer_distance_nm = 0.67
      cfg.system.spinor_moire.ewald_gmax = 8
      cfg.network.ferminet.hidden_dims = ((8, 4),)
      cfg.network.determinants = 1
      cfg.batch_size = 4
      cfg.optim.optimizer = 'kfac'
      cfg.optim.iterations = 2
      cfg.optim.laplacian = 'folx'
      cfg.mcmc.burn_in = 1
      cfg.mcmc.steps = 4
      cfg.mcmc.adapt_frequency = 1
      cfg.debug.deterministic = True
      cfg.debug.check_nan = True
      cfg.log.save_path = tmpdir
      cfg.log.save_frequency = 0.0
      cfg.log.stats_frequency = 1
      cfg = base_config.resolve(cfg)
      train.train(cfg)
      stats_csv = os.path.join(tmpdir, 'train_stats.csv')
      with open(stats_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
      self.assertEqual(len(rows), 2)
      for col in ('energy', 'pmove', 'pmove_pos', 'pmove_spin', 'pmove_joint', 'sigma_z'):
        self.assertIn(col, rows[0])
        self.assertTrue(np.isfinite(float(rows[-1][col])))

  def test_falko_q_valley_momentum_mismatch_and_gauge_sign(self):
    """Tests periodic-gauge Q-valley momentum mismatch on unstrained and STM cells."""
    h2m = tmose2_continuum.HARTREE_TO_MEV
    # 1. Unstrained 1.009 deg: C3-equivalent norms, TR negation, and exact
    #    Magorrian Eq. (36) shift (~+0.102 meV) strictly below wrong-sign gauge.
    model_u = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=2.0,
        fourier_cutoff=8,
        grid_n=64,
        a1_nm=tmose2_continuum.UNSTRAINED_A1_NM,
        a2_nm=tmose2_continuum.UNSTRAINED_A2_NM,
        deterministic_valley_order=True,
    )
    norms_u = []
    for v_idx in range(3):
      kp, km = tmose2_continuum.falko_q_valley_momentum_shifts_bohr_inv(
          model_u, valley_index=v_idx, q_valley_k_fraction=0.5
      )
      kp_tr, km_tr = tmose2_continuum.falko_q_valley_momentum_shifts_bohr_inv(
          model_u,
          valley_index=v_idx,
          q_valley_k_fraction=0.5,
          time_reversal_partner=True,
      )
      np.testing.assert_allclose(kp, -km, atol=1e-14)
      np.testing.assert_allclose(kp_tr, -kp, atol=1e-14)
      np.testing.assert_allclose(km_tr, -km, atol=1e-14)
      norms_u.append(float(np.linalg.norm(kp)))
    np.testing.assert_allclose(norms_u, norms_u[0], rtol=1e-10)
    self.assertGreater(norms_u[0], 1e-3)

    pot_u = tmose2_continuum.extract_falko_2x2_fourier_potential(
        model_u, valley_index=0, fourier_cutoff=8, reference_valley_index=0
    )
    mt_u = np.asarray(model_u.valleys[0].mass_tensor_m0, dtype=np.float64)
    kp0, km0 = tmose2_continuum.falko_q_valley_momentum_shifts_bohr_inv(
        model_u, valley_index=0, q_valley_k_fraction=0.5
    )
    e_zero, _, _ = spinor_hamiltonian.solve_fourier_2x2_single_particle_bands(
        model_u.primitive_lattice_bohr, np.zeros((1, 2)), pot_u, mass_tensor=mt_u, pw_cutoff=7, num_bands=1
    )
    e_pos, _, _ = spinor_hamiltonian.solve_fourier_2x2_single_particle_bands(
        model_u.primitive_lattice_bohr,
        np.zeros((1, 2)),
        pot_u,
        mass_tensor=mt_u,
        k_plus=kp0,
        k_minus=km0,
        pw_cutoff=7,
        num_bands=1,
    )
    e_wrong, _, _ = spinor_hamiltonian.solve_fourier_2x2_single_particle_bands(
        model_u.primitive_lattice_bohr,
        np.zeros((1, 2)),
        pot_u,
        mass_tensor=mt_u,
        k_plus=-kp0,
        k_minus=-km0,
        pw_cutoff=7,
        num_bands=1,
    )
    shift_mev = (float(e_pos[0, 0]) - float(e_zero[0, 0])) * h2m
    self.assertAlmostEqual(shift_mev, 0.102, delta=0.005)
    # Consistent gauge (k_plus = +J_mat Q / 2) sits strictly below inverted sign.
    self.assertLess(float(e_pos[0, 0]), float(e_wrong[0, 0]) - 0.01 / h2m)

    # 2. Config wires nonzero per-channel (C, 2) shifts by default and zero when disabled.
    c_on = tmose2_0deg_cb_2x2.get_config()
    c_on.system.spinor_moire.fourier_cutoff = 4
    c_on.system.spinor_moire.grid_n = 32
    c_on.system.spinor_moire.three_valley = True
    c_on.system.spinor_moire.q1_electrons_per_cell = 1.0
    c_on.system.spinor_moire.q2_electrons_per_cell = 0.5
    r_on = base_config.resolve(c_on)
    kp_cfg = np.asarray(r_on.system.make_local_energy_kwargs['k_plus'])
    km_cfg = np.asarray(r_on.system.make_local_energy_kwargs['k_minus'])
    self.assertEqual(kp_cfg.shape, (6, 2))
    self.assertEqual(km_cfg.shape, (6, 2))
    np.testing.assert_allclose(kp_cfg, -km_cfg, atol=1e-14)
    # Kramers pairs have opposite shifts; STM heterostrain makes norms distinct across Q3/Q2/Q1.
    for v_i in range(3):
      np.testing.assert_allclose(kp_cfg[2 * v_i], -kp_cfg[2 * v_i + 1], atol=1e-14)
    stm_norms = [float(np.linalg.norm(kp_cfg[2 * i])) for i in range(3)]
    self.assertGreater(max(stm_norms) - min(stm_norms), 1e-4)

    c_off = tmose2_0deg_cb_2x2.get_config()
    c_off.system.spinor_moire.fourier_cutoff = 4
    c_off.system.spinor_moire.grid_n = 32
    c_off.system.spinor_moire.include_q_momentum_mismatch = False
    r_off = base_config.resolve(c_off)
    np.testing.assert_allclose(
        r_off.system.make_local_energy_kwargs['k_plus'], np.zeros((2, 2)), atol=0.0
    )
    np.testing.assert_allclose(
        r_off.system.make_local_energy_kwargs['k_minus'], np.zeros((2, 2)), atol=0.0
    )

  def test_falko_2x2_common_valley_reference_permutation_invariance_and_duplicate_guard(self):
    """Tests common valley reference, 3-valley permutation invariance, and duplicate rejection."""
    h2m = tmose2_continuum.HARTREE_TO_MEV
    # 1. Single-valley runs share one fixed energy zero (Q3 < Q2 < Q1 preserved!).
    gamma_mev = []
    refs_mev = []
    ferreira_ids = []
    for v_idx in (0, 1, 2):
      c = tmose2_0deg_cb_2x2.get_config()
      c.system.spinor_moire.valley_index = v_idx
      c.system.spinor_moire.fourier_cutoff = 6
      c.system.spinor_moire.grid_n = 32
      c.system.spinor_moire.include_q_momentum_mismatch = False
      r = base_config.resolve(c)
      refs_mev.append(float(r.system.spinor_moire.reference_mean_energy_mev))
      ferreira_ids.append(tuple(r.system.spinor_moire.resolved_ferreira_indices))
      kw = r.system.make_local_energy_kwargs
      ev, _, _ = spinor_hamiltonian.solve_fourier_2x2_single_particle_bands(
          kw['moire_lattice'],
          np.zeros((1, 2)),
          kw['fourier_2x2_potentials'][0],
          mass_tensor=kw['mass_tensor'][0],
          k_plus=kw['k_plus'][0],
          k_minus=kw['k_minus'][0],
          pw_cutoff=6,
          num_bands=1,
      )
      gamma_mev.append(float(ev[0, 0]) * h2m)
    self.assertEqual(ferreira_ids, [(3,), (2,), (1,)])
    np.testing.assert_allclose(refs_mev, refs_mev[0], atol=1e-12)
    # Physical valley ordering Q3 < Q2 < Q1 is preserved (not inverted by per-run shifts).
    self.assertLess(gamma_mev[0], gamma_mev[1] - 0.8)
    self.assertLess(gamma_mev[1], gamma_mev[2] - 0.5)

    # 2. Permuting equally occupied 3-valley 24-electron 2x2 runs preserves exact energy zero!
    perm_totals = []
    perm_refs = []
    for v1, v2, v3 in ((0, 1, 2), (2, 1, 0), (1, 2, 0)):
      c = tmose2_0deg_cb_2x2.get_config()
      c.system.spinor_moire.supercell_matrix = ((2, 0), (0, 2))
      c.system.spinor_moire.three_valley = True
      c.system.spinor_moire.nu = 6.0
      c.system.spinor_moire.q1_electrons_per_cell = 2.0
      c.system.spinor_moire.q2_electrons_per_cell = 2.0
      c.system.spinor_moire.valley_index = v1
      c.system.spinor_moire.valley_index_q2 = v2
      c.system.spinor_moire.valley_index_q3 = v3
      c.system.spinor_moire.fourier_cutoff = 4
      c.system.spinor_moire.grid_n = 32
      r = base_config.resolve(c)
      self.assertEqual(tuple(r.system.electrons), (4, 4, 4, 4, 4, 4))
      self.assertEqual(
          len(set(r.system.spinor_moire.resolved_ferreira_indices)), 3
      )
      perm_refs.append(float(r.system.spinor_moire.reference_mean_energy_mev))
      pots = r.system.make_local_energy_kwargs['fourier_2x2_potentials']
      # Sum of particle-weighted DC offsets across all 6 channels must be permutation-invariant.
      dc_sum = sum(
          n_ch * 0.5 * (p['h_bb_const'] + p['h_tt_const'])
          for n_ch, p in zip(r.system.electrons, pots)
      )
      perm_totals.append(dc_sum * h2m)
    np.testing.assert_allclose(perm_refs, perm_refs[0], atol=1e-12)
    np.testing.assert_allclose(perm_totals, perm_totals[0], atol=1e-12)

    # 3. Explicit reference_ferreira_index override works cleanly.
    c_ref = tmose2_0deg_cb_2x2.get_config()
    c_ref.system.spinor_moire.fourier_cutoff = 4
    c_ref.system.spinor_moire.grid_n = 32
    c_ref.system.spinor_moire.reference_ferreira_index = 1
    r_ref = base_config.resolve(c_ref)
    self.assertEqual(int(r_ref.system.spinor_moire.resolved_reference_ferreira_index), 1)

    # 4. Duplicate physical valley indices are strictly rejected in 2- and 3-valley modes.
    c_dup3 = tmose2_0deg_cb_2x2.get_config()
    c_dup3.system.spinor_moire.three_valley = True
    c_dup3.system.spinor_moire.nu = 6.0
    c_dup3.system.spinor_moire.q1_electrons_per_cell = 2.0
    c_dup3.system.spinor_moire.q2_electrons_per_cell = 2.0
    c_dup3.system.spinor_moire.valley_index = 2
    c_dup3.system.spinor_moire.valley_index_q2 = 1
    c_dup3.system.spinor_moire.valley_index_q3 = 2
    c_dup3.system.spinor_moire.fourier_cutoff = 4
    c_dup3.system.spinor_moire.grid_n = 32
    with self.assertRaisesRegex(ValueError, 'distinct'):
      base_config.resolve(c_dup3)

    c_dup2 = tmose2_0deg_cb_2x2.get_config()
    c_dup2.system.spinor_moire.two_valley = True
    c_dup2.system.spinor_moire.valley_index = 1
    c_dup2.system.spinor_moire.valley_index_q2 = 1
    c_dup2.system.spinor_moire.fourier_cutoff = 4
    c_dup2.system.spinor_moire.grid_n = 32
    with self.assertRaisesRegex(ValueError, 'distinct'):
      base_config.resolve(c_dup2)

  def test_fourier_truncation_error_respects_amp_tol_and_rejects_incommensurate_gvecs(self):
    """Tests amp_tol_ha truncation error reporting and non-commensurate G-vector rejection."""
    prim = np.array([[10.0, 0.0], [0.0, 10.0]], dtype=np.float64)
    b_prim = 2.0 * np.pi * np.linalg.inv(prim)
    n_g = 16
    s = np.arange(n_g, dtype=np.float64) / float(n_g)
    s1, s2 = np.meshgrid(s, s, indexing='ij')
    # Exact 1 meV cosine wave along b_1 (in Hartree).
    amp_ha = 1.0 / tmose2_continuum.HARTREE_TO_MEV
    h_bb = amp_ha * np.cos(2.0 * np.pi * s1)
    h_tt = np.zeros_like(h_bb)
    t_bt = np.zeros_like(h_bb, dtype=np.complex128)

    # Dropping the 1 meV cosine with amp_tol_ha = 2 meV must report exact 1 meV max error!
    pot_filtered = spinor_hamiltonian.extract_fourier_2x2_potential_from_grid(
        h_bb, h_tt, t_bt, prim, fourier_cutoff=4, amp_tol_ha=2.0 * amp_ha
    )
    self.assertEqual(pot_filtered['gvecs'].shape, (0, 2))
    self.assertAlmostEqual(pot_filtered['fourier_max_error_ha'], amp_ha, places=14)
    self.assertAlmostEqual(
        pot_filtered['fourier_rms_error_ha'], amp_ha / np.sqrt(2.0), places=14
    )

    # Non-commensurate gvec (0.5 * b_1) would flip sign under r -> r + a_1 and must be rejected.
    bad_pot = {
        'gvecs': np.array([0.5 * b_prim[0]], dtype=np.float64),
        'h_bb_const': 0.0,
        'h_tt_const': 0.0,
        't_bt_const_re': 0.0,
        't_bt_const_im': 0.0,
        'h_bb_cos': np.array([amp_ha], dtype=np.float64),
        'h_bb_sin': np.array([0.0], dtype=np.float64),
        'h_tt_cos': np.array([0.0], dtype=np.float64),
        'h_tt_sin': np.array([0.0], dtype=np.float64),
        't_bt_cos_re': np.array([0.0], dtype=np.float64),
        't_bt_cos_im': np.array([0.0], dtype=np.float64),
        't_bt_sin_re': np.array([0.0], dtype=np.float64),
        't_bt_sin_im': np.array([0.0], dtype=np.float64),
    }
    dummy_f = lambda params, pos, spins, atoms, charges: (jnp.array(0.0), jnp.array(0.0))
    with self.assertRaisesRegex(ValueError, 'not commensurate'):
      spinor_hamiltonian.local_energy(
          dummy_f,
          jnp.zeros(1),
          (1, 0),
          lattice=prim,
          moire_lattice=prim,
          fourier_2x2_potentials=bad_pot,
          include_coulomb=False,
      )
    with self.assertRaisesRegex(ValueError, 'not commensurate'):
      spinor_hamiltonian.solve_fourier_2x2_single_particle_bands(
          prim, np.zeros((1, 2)), bad_pot, pw_cutoff=2, num_bands=1
      )


if __name__ == '__main__':
  absltest.main()
