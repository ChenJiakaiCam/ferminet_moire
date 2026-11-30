"""Tests for 2D periodic plane-wave Unrestricted Hartree-Fock (UHF) pretraining."""

import os
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
from ferminet import base_config
from ferminet import networks
from ferminet import train
from ferminet.configs import tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_eta0p28_nokax
from ferminet.configs import tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_primlat_eta0p28_nokax
try:
  from ferminet.configs import tmose2_0deg_cb_wigner
except ImportError:
  tmose2_0deg_cb_wigner = (
      tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_primlat_eta0p28_nokax
  )
from ferminet.moire import geometry
from ferminet.moire import hamiltonian as moire_hamiltonian
from ferminet.moire import uhf_pretrain
from ferminet.pbc import envelopes as pbc_envelopes
from ferminet.pbc import feature_layer as pbc_feature_layer
from ferminet.utils import system
import jax
import jax.numpy as jnp
import numpy as np


class MoireUHFPretrainTest(parameterized.TestCase):

  def test_lowdin_pullback_gradient_matches_finite_differences(self):
    """Verifies exact analytical Lowdin S^{-1/2} pullback against central FD."""
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(3, 8, 8))
    weights = rng.normal(size=(3, 8, 8))
    d_area = 0.75

    psi, pb = uhf_pretrain._lowdin_orthonormalize_and_pullback(raw, d_area)
    overlap = (psi.reshape(3, -1) @ psi.reshape(3, -1).T) * d_area
    np.testing.assert_allclose(overlap, np.eye(3), atol=1e-13)

    g_psi = 2.0 * d_area * weights * psi
    grad_analytic = pb(g_psi)

    eps = 1.0e-6
    for idx in ((0, 2, 3), (1, 5, 1), (2, 7, 6)):
      rp = raw.copy()
      rm = raw.copy()
      rp[idx] += eps
      rm[idx] -= eps
      psip, _ = uhf_pretrain._lowdin_orthonormalize_and_pullback(rp, d_area)
      psim, _ = uhf_pretrain._lowdin_orthonormalize_and_pullback(rm, d_area)
      fp = float(np.sum(weights * (psip**2)) * d_area)
      fm = float(np.sum(weights * (psim**2)) * d_area)
      fd = (fp - fm) / (2.0 * eps)
      self.assertAlmostEqual(float(grad_analytic[idx]), fd, places=8)

  def test_nyquist_exclusion_exact_continuum_vs_solver_kinetic_and_overlap(self):
    """Checks T_solver == T_continuum and S_continuum == I on an 8x8 oblique anisotropic cell."""
    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      cfg = tmose2_0deg_cb_wigner.get_config()
      cfg.system.moire.supercell_matrix = ((1, 0), (0, 1))
      cfg.system.moire.nu = 2.0
      cfg.system.moire.spin_polarized = True  # (2, 0, 0, 0) tests multi-orbital overlap
      cfg.system.moire.fourier_cutoff = 3
      cfg.system.moire.ewald_gmax = 16
      cfg = base_config.resolve(cfg)

      uhf = uhf_pretrain.solve_moire_plane_wave_uhf(
          cfg, seed=5, grid_n=8, maxiter=200, fourier_norm_tol=0.0
      )
      self.assertEqual(uhf.grid_shape, (8, 8))

      # Analytical continuum overlap S_{ab} and kinetic energy T_continuum of
      # exported orbitals psi_a(r) = c0_a + sum_k [cc_{ka} cos(G_k.r) + cs_{ka} sin(G_k.r)]:
      omega = abs(float(np.linalg.det(uhf.sim_lattice_bohr)))
      mt = np.asarray(
          cfg.system.make_local_energy_kwargs['mass_tensor_e'], dtype=np.float64
      )
      w_inv = np.linalg.inv(mt)

      # Undo unit-RMS scale factors using det normalization or compute directly
      # from unscaled Fourier coefficients extracted via dense grid evaluation:
      gvecs = np.asarray(uhf.gvecs_bohr_inv, dtype=np.float64)
      c0_sc = np.asarray(uhf.const_coeffs_scaled[0], dtype=np.float64)  # (2,)
      cc_sc = np.asarray(uhf.cos_coeffs_scaled[0], dtype=np.float64)  # (M, 2)
      cs_sc = np.asarray(uhf.sin_coeffs_scaled[0], dtype=np.float64)  # (M, 2)

      # Continuum L2 norms of scaled orbitals recover scale_a = sqrt(norm_sq_scaled):
      s_scaled = omega * (
          np.outer(c0_sc, c0_sc) + 0.5 * (cc_sc.T @ cc_sc + cs_sc.T @ cs_sc)
      )
      diag_scales = np.sqrt(np.diag(s_scaled))
      self.assertAlmostEqual(
          float(np.sum(np.log(diag_scales))), uhf.log_scale_sum, places=12
      )
      s_unit = s_scaled / np.outer(diag_scales, diag_scales)
      np.testing.assert_allclose(s_unit, np.eye(2), atol=1e-13)

      cc_unit = cc_sc / diag_scales[None, :]
      cs_unit = cs_sc / diag_scales[None, :]
      t_modes = 0.5 * np.einsum('kd,de,ke->k', gvecs, w_inv, gvecs)
      t_continuum = float(
          0.5 * omega * np.sum(t_modes[:, None] * (cc_unit**2 + cs_unit**2))
      )
      self.assertAlmostEqual(
          t_continuum, uhf.kinetic_energy_hartree, places=13
      )
    finally:
      jax.config.update('jax_enable_x64', x64_prev)

  def test_harmonic_aware_rectangular_grid_selection_avoids_aliasing(self):
    """Checks auto grid sizing on 4x4, 6x4, and 8x2 resolves cutoff=12 harmonics."""
    for sc_mat, exp_min in (
        (((4, 0), (0, 4)), (112, 112)),
        (((6, 0), (0, 4)), (160, 112)),
        (((8, 0), (0, 2)), (208, 64)),
    ):
      cfg = tmose2_0deg_cb_wigner.get_config()
      cfg.system.moire.supercell_matrix = sc_mat
      cfg.system.moire.nu = 1.0
      cfg.system.moire.fourier_cutoff = 12
      cfg = base_config.resolve(cfg)
      spec = uhf_pretrain._extract_hamiltonian_spec_from_cfg(cfg)
      w1, w2 = uhf_pretrain._max_active_moire_windings(spec)
      n1, n2 = uhf_pretrain._normalize_or_select_grid_shape(spec, None)
      self.assertEqual((n1, n2), exp_min)
      self.assertLess(w1, n1 // 2)
      self.assertLess(w2, n2 // 2)

  def test_unconverged_maxiter_sets_converged_false_and_converged_sets_true(self):
    """Checks convergence status and residual gradient norm reporting."""
    cfg = tmose2_0deg_cb_wigner.get_config()
    cfg.system.moire.supercell_matrix = ((2, 0), (0, 1))
    cfg.system.moire.nu = 1.0
    cfg.system.moire.fourier_cutoff = 4
    cfg.system.moire.ewald_gmax = 12
    cfg = base_config.resolve(cfg)
    with cfg.ignore_type():
      cfg.network.make_feature_layer_kwargs['primitive_lattice'] = None

    uhf_short = uhf_pretrain.solve_moire_plane_wave_uhf(
        cfg, seed=3, grid_n=(32, 16), maxiter=1
    )
    self.assertFalse(uhf_short.converged)
    self.assertLessEqual(uhf_short.nit, 1)
    self.assertGreater(uhf_short.grad_norm_inf, 1.0e-7)

    uhf_conv = uhf_pretrain.solve_moire_plane_wave_uhf(
        cfg, seed=3, grid_n=(32, 16), maxiter=300
    )
    self.assertTrue(uhf_conv.converged)
    self.assertLessEqual(uhf_conv.grad_norm_inf, 1.0e-7)
    self.assertLessEqual(uhf_conv.uhf_energy_hartree, uhf_short.uhf_energy_hartree)

  def test_supercell_representability_guard_and_translation_sensitivity(self):
    """Checks [P1] guard on _primlat_ vs supercell sensitivity on sim-cell ae."""
    cfg_prim = base_config.resolve(
        tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_primlat_eta0p28_nokax.get_config()
    )
    with self.assertRaises(ValueError):
      uhf_pretrain.solve_and_broadcast_moire_uhf(cfg_prim, seed=0)

    cfg_sim = base_config.resolve(
        tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_eta0p28_nokax.get_config()
    )
    self.assertIsNone(
        cfg_sim.network.make_feature_layer_kwargs['primitive_lattice']
    )

    # Verify sim-cell ae (primitive_lattice=None) distinguishes primitive-cell
    # translations R -> R + A_1 at t=0 whereas _primlat_ is strictly invariant:
    prim_a1 = np.asarray(
        cfg_sim.system.make_local_energy_kwargs['moire_lattice'], dtype=np.float64
    )[:, 0]
    nspins = cfg_sim.system.electrons
    n_tot = sum(nspins)
    charges = jnp.zeros((1,))
    atoms = jnp.zeros((1, 2))
    spins = jnp.array([1.0] * nspins[0] + [-1.0] * nspins[1])
    rng = np.random.default_rng(99)
    pos0 = jnp.asarray(rng.normal(scale=80.0, size=(n_tot, 2)).reshape(-1))
    pos_shifted = (pos0.reshape(n_tot, 2) + jnp.asarray(prim_a1)[None, :]).reshape(-1)

    for fl_kwargs, expect_sensitive in (
        (cfg_prim.network.make_feature_layer_kwargs, False),
        (cfg_sim.network.make_feature_layer_kwargs, True),
    ):
      fl = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1, nspins=nspins, ndim=2, **fl_kwargs
      )
      env = pbc_envelopes.make_multiwave_envelope(
          pbc_envelopes.make_kpoints(cfg_sim.system.lattice, nspins, ndim=2)
      )
      net = networks.make_fermi_net(
          nspins,
          charges,
          ndim=2,
          lattice=cfg_sim.system.lattice,
          determinants=2,
          envelope=env,
          feature_layer=fl,
          jastrow='none',
          full_det=True,
          hidden_dims=((16, 4),),
      )
      params = net.init(jax.random.PRNGKey(7))
      orb0 = np.asarray(net.orbitals(params, pos0, spins, atoms, charges)[0])
      orb1 = np.asarray(net.orbitals(params, pos_shifted, spins, atoms, charges)[0])
      rel_diff = float(np.linalg.norm(orb1 - orb0) / np.linalg.norm(orb0))
      if expect_sensitive:
        self.assertGreater(rel_diff, 0.05)
      else:
        self.assertLess(rel_diff, 1.0e-5)

  def test_uhf_energy_matches_monte_carlo_local_energy_single_and_two_valley(self):
    """Checks E_UHF == <Phi_UHF | H_local_energy | Phi_UHF> on two-valley q1q2."""
    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      cfg = tmose2_0deg_cb_wigner.get_config()
      cfg.system.moire.supercell_matrix = ((1, 0), (0, 1))
      cfg.system.moire.nu = 4.0
      cfg.system.moire.two_valley = True
      cfg.system.moire.q1_electrons_per_cell = 3
      cfg.system.moire.valley_index = 2
      cfg.system.moire.valley_index_q2 = 1
      cfg.system.moire.delta_t_mev = 9.0
      cfg.system.moire.delta_t_q2_mev = 9.0
      cfg.system.moire.eta_pinning = 0.28
      cfg.system.moire.deformation_model = 'none'
      cfg.system.moire.include_heterostrain_deformation = False
      cfg.system.moire.fourier_cutoff = 8
      cfg.system.moire.ewald_gmax = 24
      cfg = base_config.resolve(cfg)
      self.assertEqual(tuple(cfg.system.electrons), (2, 1, 1, 0))

      uhf = uhf_pretrain.solve_moire_plane_wave_uhf(
          cfg, seed=7, grid_n=48, maxiter=250, fourier_norm_tol=1e-10
      )

      def slater_wf(params, pos, spins, atoms, charges):
        del params, spins, atoms, charges
        sign, logabs = uhf.eval_slater(pos[None, :])
        return sign[0], logabs[0]

      n_tot = sum(cfg.system.electrons)
      charges = jnp.zeros((1,), dtype=jnp.float64)
      atoms = jnp.zeros((1, 2), dtype=jnp.float64)
      spins = jnp.zeros((n_tot,), dtype=jnp.float64)
      le_fn = moire_hamiltonian.local_energy(
          f=slater_wf,
          charges=charges,
          nspins=cfg.system.electrons,
          use_scan=False,
          ndim=2,
          complex_output=False,
          laplacian_method='default',
          **cfg.system.make_local_energy_kwargs,
      )
      batch_el = jax.jit(
          jax.vmap(
              lambda p: le_fn(
                  {},
                  jax.random.PRNGKey(0),
                  networks.FermiNetData(
                      positions=p, spins=spins, atoms=atoms, charges=charges
                  ),
              )[0]
          )
      )
      walkers = uhf.sample_initial_positions(
          jax.random.PRNGKey(101), batch_size=2048, burn_in_steps=80
      )
      el_vals = np.asarray(batch_el(walkers), dtype=np.float64)
      mc_mean = float(np.mean(el_vals))
      mc_se = float(np.std(el_vals, ddof=1) / np.sqrt(el_vals.size))
      self.assertAlmostEqual(
          mc_mean,
          uhf.uhf_energy_hartree,
          delta=max(4.5 * mc_se, 8.0e-5),
      )
    finally:
      jax.config.update('jax_enable_x64', x64_prev)

  @parameterized.parameters(False, True)
  def test_uhf_energy_matches_electron_hole_bilayer_ewald(self, include_capacitor):
    """Checks E_UHF == <Phi_UHF | H | Phi_UHF> for d > 0 electron-hole bilayer."""
    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      cfg = base_config.default()
      lat = geometry.triangular_lattice(60.0)
      nspins = (1, 0, 1, 0)
      cfg.system.ndim = 2
      cfg.system.electrons = nspins
      cfg.system.molecule = [system.Atom('X', (0.0, 0.0))]
      cfg.system.lattice = lat
      cfg.system.make_local_energy_fn = 'ferminet.moire.hamiltonian.local_energy'
      cfg.system.make_local_energy_kwargs = {
          'lattice': lat,
          'moire_lattice': lat,
          'masses': (0.5, 0.6),
          'interlayer_distance': 10.0,
          'dielectric_constant': 4.0,
          'v_e': 0.002,
          'v_h': 0.002,
          'phi_e': 0.3,
          'phi_h': -0.3,
          'ewald_gmax': 24,
          'include_capacitor': include_capacitor,
          'allow_charged_capacitor': True,
      }

      uhf = uhf_pretrain.solve_moire_plane_wave_uhf(
          cfg, seed=19, grid_n=36, maxiter=200, fourier_norm_tol=1e-10
      )

      def slater_wf(params, pos, spins, atoms, charges):
        del params, spins, atoms, charges
        sign, logabs = uhf.eval_slater(pos[None, :])
        return sign[0], logabs[0]

      charges = jnp.zeros((1,), dtype=jnp.float64)
      atoms = jnp.zeros((1, 2), dtype=jnp.float64)
      spins = jnp.zeros((2,), dtype=jnp.float64)
      le_fn = moire_hamiltonian.local_energy(
          f=slater_wf,
          charges=charges,
          nspins=nspins,
          use_scan=False,
          ndim=2,
          complex_output=False,
          laplacian_method='default',
          **cfg.system.make_local_energy_kwargs,
      )
      batch_el = jax.jit(
          jax.vmap(
              lambda p: le_fn(
                  {},
                  jax.random.PRNGKey(0),
                  networks.FermiNetData(
                      positions=p, spins=spins, atoms=atoms, charges=charges
                  ),
              )[0]
          )
      )
      walkers = uhf.sample_initial_positions(
          jax.random.PRNGKey(202), batch_size=2048, burn_in_steps=80
      )
      el_vals = np.asarray(batch_el(walkers), dtype=np.float64)
      mc_mean = float(np.mean(el_vals))
      mc_se = float(np.std(el_vals, ddof=1) / np.sqrt(el_vals.size))
      self.assertAlmostEqual(
          mc_mean,
          uhf.uhf_energy_hartree,
          delta=max(4.5 * mc_se, 8.0e-5),
      )
    finally:
      jax.config.update('jax_enable_x64', x64_prev)

  @parameterized.parameters('auto', 'bloch')
  def test_nu1_4x4_eta0p28_nokax_breaks_symmetry_to_one_electron_per_cell(
      self, seed_mode
  ):
    """Checks 4x4 nu=1 UHF places 1 Wannier-localized orbital in each of the 16 moire cells."""
    cfg = base_config.resolve(
        tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_eta0p28_nokax.get_config()
    )
    uhf = uhf_pretrain.solve_moire_plane_wave_uhf(
        cfg, seed=11, grid_n=64, maxiter=150, seed_mode=seed_mode
    )
    self.assertTrue(uhf.converged)

    prim_lat = np.asarray(
        cfg.system.make_local_energy_kwargs['moire_lattice'], dtype=np.float64
    )
    inv_prim = np.linalg.inv(prim_lat)
    sim_lat = uhf.sim_lattice_bohr
    n1, n2 = uhf.grid_shape
    u1 = np.arange(n1, dtype=np.float64) / float(n1)
    u2 = np.arange(n2, dtype=np.float64) / float(n2)
    g1, g2 = np.meshgrid(u1, u2, indexing='ij')
    r_grid_flat = (
        g1[..., None] * sim_lat[:, 0] + g2[..., None] * sim_lat[:, 1]
    ).reshape(-1, 2)

    occupied_cells = set()
    for probs_ch in uhf.grid_probs:
      for alpha in range(probs_ch.shape[0]):
        pk_idx = int(np.argmax(probs_ch[alpha]))
        r_pk = r_grid_flat[pk_idx]
        f_prim = (r_pk @ inv_prim.T) % 4.0
        cell_ij = (int(np.floor(f_prim[0])) % 4, int(np.floor(f_prim[1])) % 4)
        occupied_cells.add(cell_ij)
    self.assertEqual(len(occupied_cells), 16)

  @parameterized.parameters(
      (True, False),
      (False, False),
      (True, True),
  )
  def test_end_to_end_multicell_2x2_train_with_uhf_pretraining(
      self, full_det, complex_net
  ):
    """Runs end-to-end UHF pretraining + VMC on a multi-cell 2x2 supercell."""
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_eta0p28_nokax.get_config()
      cfg.system.moire.supercell_matrix = ((2, 0), (0, 2))
      cfg.system.moire.fourier_cutoff = 4
      cfg.system.moire.ewald_gmax = 12
      cfg.network.ferminet.hidden_dims = ((32, 8), (32, 8))
      cfg.network.determinants = 2
      cfg.network.full_det = full_det
      cfg.network.complex = complex_net
      cfg.batch_size = 16
      cfg.pretrain.method = 'uhf'
      cfg.pretrain.iterations = 25
      cfg.pretrain.lr = 1.0e-3
      cfg.pretrain.grid_n = 32
      cfg.pretrain.uhf_maxiter = 80
      cfg.pretrain.mcmc_steps = 4
      cfg.pretrain.init_walker_burn_in = 10
      cfg.mcmc.burn_in = 2
      cfg.mcmc.steps = 2
      cfg.optim.iterations = 2
      cfg.debug.deterministic = True
      cfg.debug.check_nan = True
      cfg.log.save_path = tmpdir
      cfg = base_config.resolve(cfg)
      self.assertEqual(tuple(cfg.system.electrons), (2, 2, 0, 0))
      self.assertIsNone(
          cfg.network.make_feature_layer_kwargs['primitive_lattice']
      )

      train.train(cfg)
      stats_csv = os.path.join(tmpdir, 'train_stats.csv')
      self.assertTrue(os.path.exists(stats_csv))
      with open(stats_csv, 'r', encoding='utf-8') as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
      self.assertGreaterEqual(len(lines), 3)


if __name__ == '__main__':
  absltest.main()
