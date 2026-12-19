"""Tests for strained 0-deg tMoSe2 Q-valley continuum model, Fourier moire potential, and anisotropic kinetic energy."""

import inspect
import os
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
from ferminet import base_config
from ferminet import networks
from ferminet import train
from ferminet.configs import tmose2_0deg_cb_wigner
from ferminet.moire import fang_tmd_wannier
from ferminet.moire import geometry
from ferminet.moire import hamiltonian as moire_hamiltonian
from ferminet.moire import tmose2_continuum
from ferminet.pbc import envelopes as pbc_envelopes
from ferminet.pbc import feature_layer as pbc_feature_layer
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np


class TMoSe2QValleyMoireTest(parameterized.TestCase):

  def test_fang_22band_q_valley_deformation_potentials_and_fd_checks(self):
    """Verifies Fang 11/22-band Wannier Q-valley deformation potentials & FD."""
    # 1. Benchmark K_+ k.p parameters against Fang (2018) Table IV (p. 10):
    kp = fang_tmd_wannier.compute_mose2_k_valley_kp_parameters()
    self.assertAlmostEqual(kp['f0'], -4.586, delta=0.01)
    self.assertAlmostEqual(kp['f1'], 1.550, delta=0.01)
    self.assertAlmostEqual(kp['f2'], 0.880, delta=0.01)
    self.assertAlmostEqual(kp['f3'], -5.004, delta=0.01)
    self.assertAlmostEqual(kp['f4'], -2.277, delta=0.01)
    self.assertAlmostEqual(kp['f5'], 1.839, delta=0.01)

    # 2. Spinless 11-band (6-band M_1-even) Q-valley CBM & FD cross-checks:
    hf_sp = fang_tmd_wannier.compute_mose2_q_deformation_potentials_mev(
        include_soc=False, method='hellmann_feynman'
    )
    fd_sp = fang_tmd_wannier.compute_mose2_q_deformation_potentials_mev(
        include_soc=False, method='fixed_k_fd', fd_eps=1.0e-5
    )
    re_sp = fang_tmd_wannier.compute_mose2_q_deformation_potentials_mev(
        include_soc=False, method='reminimized_fd', fd_eps=1.0e-4
    )
    self.assertAlmostEqual(hf_sp.k_q_over_k, 0.578149, places=5)
    self.assertAlmostEqual(hf_sp.d_par_mev, 93.917461, delta=1.0e-3)
    self.assertAlmostEqual(hf_sp.d_perp_mev, -1204.205058, delta=1.0e-3)
    self.assertAlmostEqual(hf_sp.d_shear_mev, 0.0, delta=1.0e-9)
    self.assertAlmostEqual(fd_sp.d_par_mev, hf_sp.d_par_mev, delta=1.0e-5)
    self.assertAlmostEqual(fd_sp.d_perp_mev, hf_sp.d_perp_mev, delta=1.0e-5)
    self.assertAlmostEqual(re_sp.d_par_mev, hf_sp.d_par_mev, delta=5.0e-3)
    self.assertAlmostEqual(re_sp.d_perp_mev, hf_sp.d_perp_mev, delta=5.0e-3)

    # 3. 22-band Wannier + atomic SOC Q^(2) lower CBM: Hellmann-Feynman vs.
    #    fixed-k FD vs. 2D k-reminimized FD in crystal [r_0] and lab [(I+u)r_0]:
    hf_soc = fang_tmd_wannier.compute_mose2_q_deformation_potentials_mev(
        include_soc=True, method='hellmann_feynman'
    )
    fd_soc_1e5 = fang_tmd_wannier.compute_mose2_q_deformation_potentials_mev(
        include_soc=True, method='fixed_k_fd', fd_eps=1.0e-5
    )
    fd_soc_1e4 = fang_tmd_wannier.compute_mose2_q_deformation_potentials_mev(
        include_soc=True, method='fixed_k_fd', fd_eps=1.0e-4
    )
    re_soc_crys = fang_tmd_wannier.compute_mose2_q_deformation_potentials_mev(
        include_soc=True,
        method='reminimized_fd',
        fd_eps=1.0e-4,
        lab_frame_k=False,
    )
    re_soc_lab = fang_tmd_wannier.compute_mose2_q_deformation_potentials_mev(
        include_soc=True,
        method='reminimized_fd',
        fd_eps=1.0e-4,
        lab_frame_k=True,
    )
    self.assertAlmostEqual(hf_soc.k_q_over_k, 0.588016, places=5)
    self.assertAlmostEqual(
        hf_soc.spin_splitting_2delta_q_mev, 36.674, delta=0.01
    )
    self.assertAlmostEqual(hf_soc.d_par_mev, 64.208653, delta=1.0e-3)
    self.assertAlmostEqual(hf_soc.d_perp_mev, -1352.455453, delta=1.0e-3)
    self.assertAlmostEqual(hf_soc.d_shear_mev, 0.0, delta=1.0e-9)

    for chk in (fd_soc_1e5, fd_soc_1e4, re_soc_crys, re_soc_lab):
      self.assertAlmostEqual(chk.d_par_mev, hf_soc.d_par_mev, delta=5.0e-3)
      self.assertAlmostEqual(chk.d_perp_mev, hf_soc.d_perp_mev, delta=5.0e-3)
      self.assertAlmostEqual(chk.d_shear_mev, 0.0, delta=1.0e-6)

    # 4. C3-rotated valley k_{Q_2} = R_{2pi/3} k_{Q_1} under rotated principal
    #    strains (tests all 2*u_xy shear parameters beta_5..beta_8) and exact
    #    antiunitary M_yz*T invariance E_Q(+u_xy) == E_Q(-u_xy) at finite shear:
    k_q1 = np.array([hf_soc.k_q_ang_inv, 0.0])
    e_pos_sh = np.linalg.eigvalsh(
        fang_tmd_wannier.build_mose2_22band_hamiltonian(
            k_q1, uxx=0.01, uyy=-0.005, two_uxy=+0.04
        )
    )[14]
    e_neg_sh = np.linalg.eigvalsh(
        fang_tmd_wannier.build_mose2_22band_hamiltonian(
            k_q1, uxx=0.01, uyy=-0.005, two_uxy=-0.04
        )
    )[14]
    self.assertAlmostEqual(float(e_pos_sh), float(e_neg_sh), places=13)

    th_120 = 2.0 * np.pi / 3.0
    e_par = np.array([np.cos(th_120), np.sin(th_120)])
    e_perp = np.array([-np.sin(th_120), np.cos(th_120)])
    k_q2 = hf_soc.k_q_ang_inv * e_par
    eps_rot = 1.0e-5
    u_par_mat = np.outer(e_par, e_par)
    u_perp_mat = np.outer(e_perp, e_perp)
    d_par_q2 = (
        np.linalg.eigvalsh(
            fang_tmd_wannier.build_mose2_22band_hamiltonian(
                k_q2,
                uxx=eps_rot * u_par_mat[0, 0],
                uyy=eps_rot * u_par_mat[1, 1],
                two_uxy=2.0 * eps_rot * u_par_mat[0, 1],
            )
        )[14]
        - np.linalg.eigvalsh(
            fang_tmd_wannier.build_mose2_22band_hamiltonian(
                k_q2,
                uxx=-eps_rot * u_par_mat[0, 0],
                uyy=-eps_rot * u_par_mat[1, 1],
                two_uxy=-2.0 * eps_rot * u_par_mat[0, 1],
            )
        )[14]
    ) / (2.0 * eps_rot) * 1.0e3
    d_perp_q2 = (
        np.linalg.eigvalsh(
            fang_tmd_wannier.build_mose2_22band_hamiltonian(
                k_q2,
                uxx=eps_rot * u_perp_mat[0, 0],
                uyy=eps_rot * u_perp_mat[1, 1],
                two_uxy=2.0 * eps_rot * u_perp_mat[0, 1],
            )
        )[14]
        - np.linalg.eigvalsh(
            fang_tmd_wannier.build_mose2_22band_hamiltonian(
                k_q2,
                uxx=-eps_rot * u_perp_mat[0, 0],
                uyy=-eps_rot * u_perp_mat[1, 1],
                two_uxy=-2.0 * eps_rot * u_perp_mat[0, 1],
            )
        )[14]
    ) / (2.0 * eps_rot) * 1.0e3
    self.assertAlmostEqual(float(d_par_q2), hf_soc.d_par_mev, delta=1.0e-5)
    self.assertAlmostEqual(float(d_perp_q2), hf_soc.d_perp_mev, delta=1.0e-5)

    # 5. Continuum module dictionary matches exact 22-band and spinless solvers:
    np.testing.assert_allclose(
        tmose2_continuum.DEFORMATION_POTENTIALS_MEV['soc'],
        (hf_soc.d_par_mev, hf_soc.d_perp_mev),
        rtol=0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        tmose2_continuum.DEFORMATION_POTENTIALS_MEV['spinless'],
        (hf_sp.d_par_mev, hf_sp.d_perp_mev),
        rtol=0.0,
        atol=1.0e-12,
    )

  def test_tmose2_continuum_model_physics_and_fourier_convergence(self):
    """Checks corrugation, miniband valley ordering, Fourier cutoff 12, and spinors."""
    model = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=3.0,
        eta_pinning=0.0,
        fourier_cutoff=12,
        mass_model='hse',
        deformation_model='soc',
        grid_n=64,
    )
    # Signed out-of-plane corrugation Z(r) = d(r) - 6.70 A in [-0.225, +0.449] A:
    z_min = float(np.min(model.z_corrugation_angstrom))
    z_max = float(np.max(model.z_corrugation_angstrom))
    self.assertAlmostEqual(z_min, -0.225, delta=0.005)
    self.assertAlmostEqual(z_max, +0.449, delta=0.005)

    # At symmetric eta=0, common piezo potential ephi_plus vanishes identically:
    np.testing.assert_allclose(model.ephi_plus_piezo_mev, 0.0, atol=1e-14)
    np.testing.assert_allclose(
        model.ephi_top_piezo_mev, model.ephi_minus_piezo_mev, atol=1e-14
    )
    self.assertAlmostEqual(
        model.ez_phys_mv_per_angstrom, 0.4055 * 3.0, places=6
    )

    # Valleys are sorted unconditionally by lowest Gamma-point miniband energy:
    g0 = [v.gamma_energies_mev[0] for v in model.valleys]
    self.assertEqual(g0, sorted(g0))
    v0 = model.valleys[0]
    self.assertEqual(v0.ferreira_index, 3)
    self.assertAlmostEqual(v0.light_mass_angle_deg, 167.256, delta=0.02)

    mt0 = np.asarray(v0.mass_tensor_m0, dtype=np.float64)
    eigvals = np.linalg.eigvalsh(mt0)
    np.testing.assert_allclose(eigvals, (0.48, 1.08), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        mt0, ((0.5092, 0.1291), (0.1291, 1.0508)), atol=2e-4
    )

    # Site hierarchy at eta=0, nu=3: active DWs < MX' < XM' < DW_2 < XX':
    n = v0.v_eff_mev.shape[0]
    v_shift = v0.v_eff_mev - np.min(v0.v_eff_mev)
    e_dw1 = float(v_shift[n // 2, n // 2])
    e_dw3 = float(v_shift[n // 2, 0])
    e_mx = float(v_shift[(2 * n) // 3, (2 * n) // 3])
    e_xm = float(v_shift[n // 3, n // 3])
    e_dw2 = float(v_shift[0, n // 2])
    e_xx = float(v_shift[0, 0])
    self.assertLess(max(e_dw1, e_dw3), e_mx)
    self.assertLess(e_mx, e_xm)
    self.assertLess(e_xm, e_dw2)
    self.assertLess(e_dw2, e_xx)

    # 312 independent cosine modes for |m_1|, |m_2| <= 12 converge XX' barrier:
    self.assertEqual(v0.fourier_amps_hartree.shape, (312,))
    self.assertEqual(v0.fourier_gvectors_bohr_inv.shape, (312, 2))
    self.assertLess(v0.fourier_rms_error_mev, 0.05)
    self.assertLess(v0.fourier_max_error_mev, 0.55)

    # Layer spinor weights satisfy 0 <= w_top <= 1, w_top + w_bot == 1, and PBC:
    rng = np.random.default_rng(11)
    pts = rng.normal(scale=200.0, size=(10, 2))
    w_top, w_bot = tmose2_continuum.evaluate_layer_weights(model, pts)
    np.testing.assert_allclose(w_top + w_bot, np.ones(10), atol=1e-14)
    self.assertTrue(np.all((w_top >= 0.0) & (w_top <= 1.0)))
    w_top_shift, _ = tmose2_continuum.evaluate_layer_weights(
        model, pts + model.primitive_lattice_bohr[:, 0]
    )
    np.testing.assert_allclose(w_top, w_top_shift, atol=1e-12)
    r_xm_bohr = (
        model.primitive_lattice_bohr[:, 0] + model.primitive_lattice_bohr[:, 1]
    ) / 3.0
    r_mx_bohr = 2.0 * r_xm_bohr
    w_xm_mx, _ = tmose2_continuum.evaluate_layer_weights(
        model, np.stack([r_xm_bohr, r_mx_bohr], axis=0)
    )
    self.assertGreater(float(w_xm_mx[0]), 0.5)
    self.assertLess(float(w_xm_mx[1]), 0.5)

  def test_eta_pinning_and_heterostrain_self_consistency(self):
    """Checks consistent eta elasticity/piezo and homogeneous heterostrain."""
    m_eta0 = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=3.0, eta_pinning=0.0, fourier_cutoff=8, grid_n=64
    )
    m_eta1 = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=3.0, eta_pinning=1.0, fourier_cutoff=8, grid_n=64
    )
    # Stiffer (1 + eta^2 = 2) relaxation at eta=1 weakens domain reconstruction,
    # changing phi(r) and z_corrugation(r) relative to eta=0:
    self.assertGreater(
        float(
            np.max(
                np.abs(
                    m_eta1.z_corrugation_angstrom
                    - m_eta0.z_corrugation_angstrom
                )
            )
        ),
        0.01,
    )
    # At eta=1, bottom sheet is unstrained (rho_b = 0 => phi_t != -phi_b), so
    # symmetric piezo potential e*phi_+ = 0.5*e*(phi_t + phi_b) is substantial:
    rms_plus = float(np.sqrt(np.mean(m_eta1.ephi_plus_piezo_mev**2)))
    self.assertGreater(rms_plus, 25.0)

    # Including homogeneous heterostrain shifts both V_def^- and V_def^+:
    m_no_hom = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=3.0,
        eta_pinning=0.0,
        include_heterostrain_deformation=False,
        fourier_cutoff=8,
        grid_n=64,
    )
    diff_hom = np.max(
        np.abs(
            m_eta0.valleys[0].v_eff_mev - m_no_hom.valleys[0].v_eff_mev
        )
    )
    self.assertGreater(float(diff_hom), 0.1)

  def test_multi_harmonic_fourier_potential_pbc_offset_and_guard(self):
    """Checks Fourier potential PBC invariance, constant offset, and guard."""
    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      model = tmose2_continuum.build_tmose2_continuum_model(
          nu_filling=3.0, fourier_cutoff=8, grid_n=64
      )
      prim = model.primitive_lattice_bohr
      sim = geometry.supercell_lattice(prim, np.array([[2, 0], [0, 2]]))
      v1 = model.valleys[1]
      const_per_e = 1.25e-4

      pot_fn = moire_hamiltonian.make_moire_potential(
          nspins=(2, 1, 0, 0),
          simulation_lattice=sim,
          moire_lattice=prim,
          anisotropic=True,
          fourier_gvectors_e=v1.fourier_gvectors_bohr_inv,
          fourier_amps_e=v1.fourier_amps_hartree,
          fourier_phases_e=v1.fourier_phases_rad,
          fourier_const_e=const_per_e,
      )
      rng = np.random.default_rng(29)
      pos = rng.normal(scale=120.0, size=(3, 2))
      val0 = float(pot_fn(jnp.asarray(pos.reshape(-1), dtype=jnp.float64)))

      ref = 3.0 * const_per_e + np.sum(
          v1.fourier_amps_hartree[None, :]
          * np.cos(
              pos @ v1.fourier_gvectors_bohr_inv.T
              + v1.fourier_phases_rad[None, :]
          )
      )
      self.assertAlmostEqual(val0, float(ref), places=14)

      for shift in (prim[:, 0], prim[:, 1], sim[:, 0], sim[:, 1]):
        pos_s = pos.copy()
        pos_s[0] += shift
        pos_s[2] -= shift
        val_s = float(pot_fn(jnp.asarray(pos_s.reshape(-1), dtype=jnp.float64)))
        self.assertAlmostEqual(val0, val_s, places=13)

      # Incommensurate wavevector must raise ValueError:
      bad_g = v1.fourier_gvectors_bohr_inv.copy()
      bad_g[0, 0] *= 1.07
      with self.assertRaises(ValueError):
        moire_hamiltonian.make_moire_potential(
            nspins=(1, 0),
            simulation_lattice=sim,
            moire_lattice=prim,
            anisotropic=True,
            fourier_gvectors_e=bad_g,
            fourier_amps_e=v1.fourier_amps_hartree,
        )
    finally:
      jax.config.update('jax_enable_x64', x64_prev)

  @parameterized.parameters(False, True)
  def test_anisotropic_mass_tensor_matches_exact_hessian(self, complex_output):
    """Checks rotated 2x2 mass_tensor_e across folx, default, and exact Hessian."""
    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      model = tmose2_continuum.build_tmose2_continuum_model(nu_filling=3.0)
      prim = model.primitive_lattice_bohr
      sim = geometry.supercell_lattice(prim, np.array([[2, 0], [0, 1]]))
      mt_e = np.asarray(model.valleys[0].mass_tensor_m0, dtype=np.float64)

      nspins = (1, 1, 0, 0)
      charges = jnp.zeros((1,), dtype=jnp.float64)
      atoms = jnp.zeros((1, 2), dtype=jnp.float64)
      fl = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins,
          ndim=2,
          lattice=sim,
          include_r_ae=False,
          interlayer_distance=0.0,
          distance_scale=geometry.average_lattice_period(prim),
      )
      env = pbc_envelopes.make_multiwave_envelope(
          pbc_envelopes.make_kpoints(sim, nspins, ndim=2)
      )
      net = networks.make_fermi_net(
          nspins,
          charges,
          ndim=2,
          lattice=sim,
          determinants=2,
          envelope=env,
          feature_layer=fl,
          jastrow='none',
          full_det=True,
          complex_output=complex_output,
          hidden_dims=((12, 4), (12, 4)),
      )
      key = jax.random.PRNGKey(77)
      k1, k2 = jax.random.split(key)
      params = net.init(k1)
      pos = jax.random.normal(k2, (4,), dtype=jnp.float64) * 40.0
      spins = jnp.array([1.0, -1.0], dtype=jnp.float64)
      data = networks.FermiNetData(
          positions=pos, spins=spins, atoms=atoms, charges=charges
      )

      ke_folx = moire_hamiltonian.local_kinetic_energy(
          net.apply,
          nspins=nspins,
          masses=(0.78, 0.78),
          ndim=2,
          complex_output=complex_output,
          laplacian_method='folx',
          mass_tensor_e=mt_e,
      )(params, data)
      ke_def = moire_hamiltonian.local_kinetic_energy(
          net.apply,
          nspins=nspins,
          masses=(0.78, 0.78),
          ndim=2,
          use_scan=False,
          complex_output=complex_output,
          laplacian_method='default',
          mass_tensor_e=mt_e,
      )(params, data)

      w_e = np.linalg.inv(mt_e)
      logabs_fn = lambda r: net.apply(params, r, spins, atoms, charges)[1]
      grad_u = jax.grad(logabs_fn)(pos)
      hess_u = jax.hessian(logabs_fn)(pos)
      if complex_output:
        phase_fn = lambda r: net.apply(params, r, spins, atoms, charges)[0]
        grad_c = grad_u + 1.0j * jax.grad(phase_fn)(pos)
        hess_c = hess_u + 1.0j * jax.hessian(phase_fn)(pos)
      else:
        grad_c, hess_c = grad_u, hess_u

      ref = 0.0j if complex_output else 0.0
      for p in range(2):
        sl = slice(2 * p, 2 * p + 2)
        g_p = grad_c[sl]
        h_p = hess_c[sl, sl]
        ref -= 0.5 * (np.sum(w_e * h_p) + g_p @ w_e @ g_p)

      np.testing.assert_allclose(ke_folx, ref, rtol=1e-11, atol=1e-12)
      np.testing.assert_allclose(ke_def, ref, rtol=1e-11, atol=1e-12)
    finally:
      jax.config.update('jax_enable_x64', x64_prev)

  def test_config_filling_resolution_energy_scale_and_valley_offsets(self):
    """Checks explicit particle counts, fresh energy_scale, and valley offsets."""
    cfg3 = base_config.resolve(tmose2_0deg_cb_wigner.get_config())
    self.assertEqual(tuple(cfg3.system.electrons), (6, 6, 0, 0))
    self.assertEqual(cfg3.network.jastrow, 'none')
    le3 = cfg3.system.make_local_energy_kwargs
    self.assertEqual(len(le3['fourier_amps_e']), 312)
    self.assertAlmostEqual(float(le3['fourier_const_e']), 0.0, places=15)
    self.assertAlmostEqual(
        float(cfg3.optim.energy_scale), 2.535306e-6, delta=5e-11
    )

    # 1. Explicit electron count updates physical filling and E_z electrostatics:
    cfg_ne4 = tmose2_0deg_cb_wigner.get_config()
    cfg_ne4.system.moire.n_electrons = 4
    cfg_ne4 = base_config.resolve(cfg_ne4)
    self.assertEqual(tuple(cfg_ne4.system.electrons), (2, 2, 0, 0))
    self.assertAlmostEqual(float(cfg_ne4.system.moire.effective_nu), 1.0)
    self.assertAlmostEqual(
        float(cfg_ne4.system.moire.ez_resolved_mv_per_angstrom),
        0.4055,
        places=6,
    )

    # Conflicting explicit n_electrons and explicit nu raises ValueError:
    cfg_conflict = tmose2_0deg_cb_wigner.get_config()
    cfg_conflict.system.moire.n_electrons = 4
    cfg_conflict.system.moire.nu = 2.0
    with self.assertRaises(ValueError):
      base_config.resolve(cfg_conflict)

    # High filling nu > 4 in single valley raises ValueError unless opted in:
    cfg_nu7 = tmose2_0deg_cb_wigner.get_config()
    cfg_nu7.system.moire.nu = 7.0
    with self.assertRaises(ValueError):
      base_config.resolve(cfg_nu7)

    # 2. Automatic energy_scale (pre-populated in get_config()) refreshes after
    #    mass, lattice, or disable overrides:
    cfg_pbe = tmose2_0deg_cb_wigner.get_config()
    self.assertAlmostEqual(
        float(cfg_pbe.optim.energy_scale), 2.535306e-6, delta=5e-11
    )
    cfg_pbe.system.moire.mass_model = 'pbe'
    cfg_pbe = base_config.resolve(cfg_pbe)
    self.assertAlmostEqual(
        float(cfg_pbe.optim.energy_scale), 2.4566e-6, delta=5e-10
    )

    cfg_lat = tmose2_0deg_cb_wigner.get_config()
    cfg_lat.system.moire.a1_nm = tuple(
        1.1 * x for x in tmose2_continuum.STM_A1_NM
    )
    cfg_lat.system.moire.a2_nm = tuple(
        1.1 * x for x in tmose2_continuum.STM_A2_NM
    )
    cfg_lat = base_config.resolve(cfg_lat)
    self.assertAlmostEqual(
        float(cfg_lat.optim.energy_scale), 2.0953e-6, delta=5e-10
    )

    cfg_noscale = tmose2_0deg_cb_wigner.get_config()
    cfg_noscale.optim.scale_by_moire_energy = False
    cfg_noscale = base_config.resolve(cfg_noscale)
    self.assertIsNone(cfg_noscale.optim.energy_scale)
    self.assertEqual(geometry.resolve_moire_energy_scale(cfg_noscale), 1.0)

    cfg_manual_es = tmose2_0deg_cb_wigner.get_config()
    cfg_manual_es.optim.energy_scale = 5.0e-5
    cfg_manual_es = base_config.resolve(cfg_manual_es)
    self.assertAlmostEqual(float(cfg_manual_es.optim.energy_scale), 5.0e-5)
    self.assertAlmostEqual(
        geometry.resolve_moire_energy_scale(cfg_manual_es), 5.0e-5
    )

    # 3. Secondary valley_index=1 preserves relative mean offset (bar_V_1 - bar_V_0):
    cfg_v1 = tmose2_0deg_cb_wigner.get_config()
    cfg_v1.system.moire.valley_index = 1
    cfg_v1 = base_config.resolve(cfg_v1)
    fc_v1 = float(cfg_v1.system.make_local_energy_kwargs['fourier_const_e'])
    self.assertNotAlmostEqual(fc_v1, 0.0, places=9)
    self.assertAlmostEqual(
        fc_v1,
        float(cfg_v1.system.moire.valley_relative_offset_hartree),
        places=15,
    )

  def test_delta_t_unstrained_geometry_and_preset_configs(self):
    """Checks delta_t_mev=+9 meV, unstrained 60-deg geometry, and nu=1..4 presets."""
    import importlib

    # 1. Strained delta_t_mev = +9 meV on +-Q_1 (valley_index=2, Ferreira idx 1):
    m_str_dt9 = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=3.0, delta_t_mev=9.0, grid_n=64
    )
    self.assertEqual(
        tuple(v.ferreira_index for v in m_str_dt9.valleys), (3, 2, 1)
    )
    vq1_str = m_str_dt9.valleys[2]
    n = vq1_str.v_eff_mev.shape[0]
    v_str_shift = vq1_str.v_eff_mev - np.min(vq1_str.v_eff_mev)
    self.assertLess(
        float(v_str_shift[n // 2, n // 2]),
        float(v_str_shift[n // 2, 0]) - 20.0,
    )

    # 2. Unstrained equilateral 60-deg geometry (epsilon_het = 0%, L_M = 18.6709 nm):
    m_unstr = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=3.0,
        deformation_model='none',
        include_heterostrain_deformation=False,
        phi_homo_deg=0.0,
        a1_nm=tmose2_continuum.UNSTRAINED_A1_NM,
        a2_nm=tmose2_continuum.UNSTRAINED_A2_NM,
        delta_t_mev=9.0,
        ez_use_cell_area=True,
        deterministic_valley_order=True,
        grid_n=64,
    )
    np.testing.assert_allclose(m_unstr.eps_tb_hom_lab, 0.0, atol=1e-15)
    self.assertAlmostEqual(
        m_unstr.ez_phys_mv_per_angstrom, 1.233267, places=5
    )
    vq1_unstr = m_unstr.valleys[2]
    np.testing.assert_allclose(
        vq1_unstr.mass_tensor_m0,
        ((1.08, 0.0), (0.0, 0.48)),
        rtol=0.0,
        atol=1e-15,
    )
    v_unstr_shift = vq1_unstr.v_eff_mev - np.min(vq1_unstr.v_eff_mev)
    e_dw1 = float(v_unstr_shift[n // 2, n // 2])
    e_mx = float(v_unstr_shift[(2 * n) // 3, (2 * n) // 3])
    e_xm = float(v_unstr_shift[n // 3, n // 3])
    e_dw3 = float(v_unstr_shift[n // 2, 0])
    self.assertAlmostEqual(e_dw1, 0.0, places=9)
    self.assertLess(e_dw1, e_mx)
    self.assertLess(e_mx, e_xm)
    self.assertLess(e_xm, e_dw3)

    # 3. All 22 strained, unstrained, _primlat_eta0p28_nokax, and sim-cell eta0p28_nokax presets resolve cleanly:
    expected = (
        ('tmose2_0deg_cb_nu1_unpol_4x4', (8, 8, 0, 0), False, 0, 0.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu1_unpol_4x4_valley2', (8, 8, 0, 0), False, 2, 0.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu2_unpol_3x3_valley2', (9, 9, 0, 0), False, 2, 0.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu3_unpol_3x3_valley2_dt9', (14, 13, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9', (8, 8, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu2_unpol_3x3_valley2_dt9', (9, 9, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu3_unpol_2x3_valley2_dt9', (9, 9, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu4_unpol_2x3_valley2_dt9', (12, 12, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_unstrained', (8, 8, 0, 0), True, 2, 9.0, 7.35e-5, True, 0.003, False, True),
        ('tmose2_0deg_cb_nu2_unpol_3x3_valley2_dt9_unstrained', (9, 9, 0, 0), True, 2, 9.0, 7.35e-5, True, 0.003, False, True),
        ('tmose2_0deg_cb_nu3_unpol_2x3_valley2_dt9_unstrained', (9, 9, 0, 0), True, 2, 9.0, 7.35e-5, True, 0.003, False, True),
        ('tmose2_0deg_cb_nu4_unpol_2x3_valley2_dt9_unstrained', (12, 12, 0, 0), True, 2, 9.0, 7.35e-5, True, 0.003, False, True),
        ('tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_primlat_eta0p28_nokax', (8, 8, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu2_unpol_3x3_valley2_dt9_primlat_eta0p28_nokax', (9, 9, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu3_unpol_2x3_valley2_dt9_primlat_eta0p28_nokax', (9, 9, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, True),
        ('tmose2_0deg_cb_nu4_unpol_2x2_q1q2_dt9_primlat_eta0p28_nokax', (6, 6, 2, 2), False, 2, 9.0, 2.535306e-6, False, 0.001, True, True),
        ('tmose2_0deg_cb_nu5_unpol_2x2_q1q2_dt9_primlat_eta0p28_nokax', (6, 6, 4, 4), False, 2, 9.0, 2.535306e-6, False, 0.001, True, True),
        ('tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_eta0p28_nokax', (8, 8, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, False),
        ('tmose2_0deg_cb_nu2_unpol_3x3_valley2_dt9_eta0p28_nokax', (9, 9, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, False),
        ('tmose2_0deg_cb_nu3_unpol_2x3_valley2_dt9_eta0p28_nokax', (9, 9, 0, 0), False, 2, 9.0, 2.535306e-6, False, 0.001, False, False),
        ('tmose2_0deg_cb_nu4_unpol_2x2_q1q2_dt9_eta0p28_nokax', (6, 6, 2, 2), False, 2, 9.0, 2.535306e-6, False, 0.001, True, False),
        ('tmose2_0deg_cb_nu5_unpol_2x2_q1q2_dt9_eta0p28_nokax', (6, 6, 4, 4), False, 2, 9.0, 2.535306e-6, False, 0.001, True, False),
    )
    for (
        mod_stem,
        nspins_exp,
        is_unstr,
        v_idx,
        dt_exp,
        es_exp,
        clip_med_exp,
        damp_exp,
        two_val_exp,
        prim_ae_exp,
    ) in expected:
      mod = importlib.import_module(f'ferminet.configs.{mod_stem}')
      cfg = base_config.resolve(mod.get_config())
      self.assertEqual(tuple(cfg.system.electrons), nspins_exp)
      self.assertEqual(bool(cfg.system.moire.unstrained), is_unstr)
      self.assertEqual(int(cfg.system.moire.valley_index), v_idx)
      self.assertAlmostEqual(float(cfg.system.moire.delta_t_mev), dt_exp)
      self.assertAlmostEqual(float(cfg.optim.energy_scale), es_exp, delta=5e-11)
      self.assertEqual(bool(cfg.optim.clip_median), clip_med_exp)
      self.assertAlmostEqual(float(cfg.optim.kfac.damping), damp_exp)
      fl_kw = cfg.network.make_feature_layer_kwargs
      if prim_ae_exp:
        self.assertIsNotNone(fl_kw['primitive_lattice'])
        np.testing.assert_allclose(
            fl_kw['primitive_lattice'],
            cfg.system.make_local_energy_kwargs['moire_lattice'],
        )
      else:
        self.assertIsNone(fl_kw['primitive_lattice'])
      le_kw = cfg.system.make_local_energy_kwargs
      self.assertEqual(len(le_kw['fourier_amps_e']), 312)
      if two_val_exp:
        self.assertTrue(bool(le_kw['same_charge_valleys']))
        self.assertEqual(len(le_kw['fourier_amps_q2']), 312)
        self.assertIsNotNone(le_kw['mass_tensor_q2'])

  def test_two_valley_same_charge_ewald_and_dual_mass_tensor_local_energy(self):
    """Checks same_charge_valleys Ewald repulsion and two-valley mass tensors."""
    from ferminet.moire import ewald as moire_ewald

    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      model = tmose2_continuum.build_tmose2_continuum_model(
          nu_filling=4.0,
          eta_pinning=0.28,
          deformation_model='none',
          include_heterostrain_deformation=False,
          delta_t_mev=9.0,
          delta_t_q2_mev=9.0,
          fourier_cutoff=8,
          grid_n=64,
      )
      prim = model.primitive_lattice_bohr
      sim = geometry.supercell_lattice(prim, np.array([[2, 0], [0, 1]]))
      vq1 = model.valleys[2]
      vq2 = model.valleys[1]

      rng = np.random.default_rng(123)
      pos = jnp.asarray(rng.normal(scale=90.0, size=(8,)), dtype=jnp.float64)

      ew_two_val = moire_ewald.BilayerEwaldSum(
          lattice=sim,
          nspins=(1, 1, 1, 1),
          interlayer_distance=0.0,
          dielectric_constant=3.73,
          ewald_gmax=24,
          include_capacitor=False,
          allow_charged_capacitor=True,
          same_charge_valleys=True,
      )
      ew_single = moire_ewald.BilayerEwaldSum(
          lattice=sim,
          nspins=(4, 0, 0, 0),
          interlayer_distance=0.0,
          dielectric_constant=3.73,
          ewald_gmax=24,
          include_capacitor=False,
          allow_charged_capacitor=True,
      )
      e_tot_2v = float(ew_two_val.energy(pos))
      e_tot_1v = float(ew_single.energy(pos))
      u_ee, u_hh, u_eh = ew_two_val.components(
          pos.reshape(4, 2)[:2], pos.reshape(4, 2)[2:]
      )
      self.assertAlmostEqual(e_tot_2v, e_tot_1v, places=14)
      self.assertAlmostEqual(
          float(u_ee + u_hh + u_eh), e_tot_1v, places=14
      )

      # Dual-valley anisotropic local_energy matches folx vs default:
      nspins = (1, 1, 1, 1)
      charges = jnp.zeros((1,), dtype=jnp.float64)
      atoms = jnp.zeros((1, 2), dtype=jnp.float64)
      fl = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins,
          ndim=2,
          lattice=sim,
          include_r_ae=False,
          interlayer_distance=0.0,
          distance_scale=geometry.average_lattice_period(prim),
      )
      env = pbc_envelopes.make_multiwave_envelope(
          pbc_envelopes.make_kpoints(sim, nspins, ndim=2)
      )
      net = networks.make_fermi_net(
          nspins,
          charges,
          ndim=2,
          lattice=sim,
          determinants=2,
          envelope=env,
          feature_layer=fl,
          jastrow='none',
          full_det=True,
          hidden_dims=((12, 4),),
      )
      params = net.init(jax.random.PRNGKey(5))
      spins = jnp.array([1.0, -1.0, 1.0, -1.0], dtype=jnp.float64)
      data = networks.FermiNetData(
          positions=pos, spins=spins, atoms=atoms, charges=charges
      )
      common_kw = dict(
          f=net.apply,
          charges=charges,
          nspins=nspins,
          ndim=2,
          lattice=sim,
          moire_lattice=prim,
          masses=(0.78, 0.78),
          dielectric_constant=3.73,
          ewald_gmax=24,
          include_capacitor=False,
          allow_charged_capacitor=True,
          anisotropic=True,
          mass_tensor_e=vq1.mass_tensor_m0,
          mass_tensor_q2=vq2.mass_tensor_m0,
          fourier_gvectors_e=vq1.fourier_gvectors_bohr_inv,
          fourier_amps_e=vq1.fourier_amps_hartree,
          fourier_phases_e=vq1.fourier_phases_rad,
          fourier_const_e=0.0,
          fourier_gvectors_q2=vq2.fourier_gvectors_bohr_inv,
          fourier_amps_q2=vq2.fourier_amps_hartree,
          fourier_phases_q2=vq2.fourier_phases_rad,
          fourier_const_q2=float(
              vq2.mean_energy_hartree - vq1.mean_energy_hartree
          ),
          same_charge_valleys=True,
      )
      el_folx, _ = moire_hamiltonian.local_energy(
          laplacian_method='folx', **common_kw
      )(params, jax.random.PRNGKey(0), data)
      el_def, _ = moire_hamiltonian.local_energy(
          laplacian_method='default', **common_kw
      )(params, jax.random.PRNGKey(0), data)
      self.assertAlmostEqual(float(el_folx), float(el_def), places=12)
    finally:
      jax.config.update('jax_enable_x64', x64_prev)

  def test_tmose2_end_to_end_train_step(self):
    """Runs end-to-end VMC step (nu=2 on 1x1 LLL cell, jastrow='none')."""
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg_run = tmose2_0deg_cb_wigner.get_config()
      cfg_run.system.moire.nu = 2.0
      cfg_run.system.moire.fourier_cutoff = 8
      cfg_run.system.moire.supercell_matrix = ((1, 0), (0, 1))
      cfg_run.system.moire.use_lll_primitive_cell = True
      cfg_run.system.moire.ewald_gmax = 8
      cfg_run.network.ferminet.hidden_dims = ((8, 4),)
      cfg_run.network.determinants = 1
      cfg_run.batch_size = 8
      cfg_run.mcmc.burn_in = 1
      cfg_run.mcmc.steps = 2
      cfg_run.optim.iterations = 1
      cfg_run.debug.deterministic = True
      cfg_run.debug.check_nan = True
      cfg_run.log.save_path = tmpdir
      cfg_run = base_config.resolve(cfg_run)
      self.assertEqual(tuple(cfg_run.system.electrons), (1, 1, 0, 0))
      train.train(cfg_run)
      self.assertTrue(os.path.exists(os.path.join(tmpdir, 'train_stats.csv')))

  def test_three_valley_continuum_delta_t_q3_and_config_resolution(self):
    """Checks delta_t_q3_mev, 3-valley config resolution, overrides, and guards."""
    # 1. Continuum model delta_t_q3_mev=9.0 triggers deterministic (3, 2, 1)
    #    ordering and modifies only Ferreira 3 (valleys[0]):
    m_q3 = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=3.0,
        delta_t_mev=0.0,
        delta_t_q2_mev=0.0,
        delta_t_q3_mev=9.0,
        fourier_cutoff=6,
        grid_n=64,
    )
    m_det0 = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=3.0,
        delta_t_mev=0.0,
        delta_t_q2_mev=0.0,
        delta_t_q3_mev=0.0,
        deterministic_valley_order=True,
        fourier_cutoff=6,
        grid_n=64,
    )
    self.assertEqual(
        tuple(v.ferreira_index for v in m_q3.valleys), (3, 2, 1)
    )
    self.assertEqual(
        tuple(v.ferreira_index for v in m_det0.valleys), (3, 2, 1)
    )
    self.assertNotAlmostEqual(
        m_q3.valleys[0].min_energy_mev,
        m_det0.valleys[0].min_energy_mev,
        places=3,
    )
    self.assertNotAlmostEqual(
        m_q3.valleys[0].mean_energy_hartree,
        m_det0.valleys[0].mean_energy_hartree,
        places=8,
    )
    self.assertGreater(
        float(
            np.max(
                np.abs(
                    m_q3.valleys[0].fourier_amps_hartree
                    - m_det0.valleys[0].fourier_amps_hartree
                )
            )
        ),
        1.0e-6,
    )
    for untouched_idx in (1, 2):
      self.assertAlmostEqual(
          m_q3.valleys[untouched_idx].min_energy_mev,
          m_det0.valleys[untouched_idx].min_energy_mev,
          places=14,
      )
      self.assertAlmostEqual(
          m_q3.valleys[untouched_idx].mean_energy_hartree,
          m_det0.valleys[untouched_idx].mean_energy_hartree,
          places=15,
      )
      np.testing.assert_allclose(
          m_q3.valleys[untouched_idx].fourier_amps_hartree,
          m_det0.valleys[untouched_idx].fourier_amps_hartree,
          rtol=0.0,
          atol=1.0e-15,
      )
      np.testing.assert_allclose(
          m_q3.valleys[untouched_idx].v_eff_mev,
          m_det0.valleys[untouched_idx].v_eff_mev,
          rtol=0.0,
          atol=1.0e-13,
      )

    for bad_dt in (float('nan'), float('inf'), float('-inf')):
      with self.assertRaises(ValueError):
        tmose2_continuum.build_tmose2_continuum_model(delta_t_q3_mev=bad_dt)

    # 2. 3-valley build_preset_config resolution, auto Q3 selection, offsets,
    #    and double-resolve idempotency:
    preset_kw = dict(
        nu=6.0,
        supercell_matrix=((2, 0), (0, 2)),
        config_module='.test_3v',
        three_valley=True,
        q1_electrons_per_cell=3,
        q2_electrons_per_cell=2,
        delta_t_mev=9.0,
        delta_t_q2_mev=9.0,
        delta_t_q3_mev=4.0,
        q1_band_offset_mev=1.5,
        q2_band_offset_mev=-2.0,
        q3_band_offset_mev=3.0,
        dielectric_constant=5.5,
        eta_pinning=0.28,
        deformation_model='none',
        include_heterostrain_deformation=False,
    )
    cfg = tmose2_0deg_cb_wigner.build_preset_config(**preset_kw)
    cfg.system.moire.fourier_cutoff = 6
    cfg = base_config.resolve(cfg)

    ref_model = tmose2_continuum.build_tmose2_continuum_model(
        nu_filling=6.0,
        eta_pinning=0.28,
        fourier_cutoff=6,
        mass_model='hse',
        deformation_model='none',
        include_heterostrain_deformation=False,
        delta_t_mev=9.0,
        delta_t_q2_mev=9.0,
        delta_t_q3_mev=4.0,
        grid_n=64,
    )
    v_ref = ref_model.valleys[0]
    v_q1 = ref_model.valleys[2]
    v_q2 = ref_model.valleys[1]
    v_q3 = ref_model.valleys[0]
    self.assertEqual(v_q3.ferreira_index, 3)

    self.assertEqual(tuple(cfg.system.electrons), (6, 6, 4, 4, 2, 2))
    self.assertIsNone(cfg.system.moire.valley_index_q3)
    le_kw = cfg.system.make_local_energy_kwargs
    self.assertTrue(bool(le_kw['same_charge_valleys']))
    self.assertAlmostEqual(float(le_kw['dielectric_constant']), 5.5)
    self.assertEqual(len(le_kw['masses']), 3)
    self.assertEqual(tuple(le_kw['offset_q3']), (0.0, 0.0))
    self.assertAlmostEqual(
        float(cfg.system.moire.valley_ref_mean_energy_hartree),
        float(v_ref.mean_energy_hartree),
        places=15,
    )

    mt_e = np.asarray(le_kw['mass_tensor_e'], dtype=np.float64)
    mt_q2 = np.asarray(le_kw['mass_tensor_q2'], dtype=np.float64)
    mt_q3 = np.asarray(le_kw['mass_tensor_q3'], dtype=np.float64)
    for mt in (mt_e, mt_q2, mt_q3):
      self.assertEqual(mt.shape, (2, 2))
      np.testing.assert_allclose(mt, mt.T, atol=1.0e-15)
      self.assertTrue(np.all(np.linalg.eigvalsh(mt) > 0.0))
    self.assertFalse(np.allclose(mt_e, mt_q2))
    self.assertFalse(np.allclose(mt_e, mt_q3))
    self.assertFalse(np.allclose(mt_q2, mt_q3))
    np.testing.assert_allclose(mt_e, v_q1.mass_tensor_m0, atol=1.0e-14)
    np.testing.assert_allclose(mt_q2, v_q2.mass_tensor_m0, atol=1.0e-14)
    np.testing.assert_allclose(mt_q3, v_q3.mass_tensor_m0, atol=1.0e-14)

    for suffix, valley in (('e', v_q1), ('q2', v_q2), ('q3', v_q3)):
      np.testing.assert_allclose(
          le_kw[f'fourier_gvectors_{suffix}'],
          valley.fourier_gvectors_bohr_inv,
          rtol=0.0,
          atol=1.0e-14,
      )
      np.testing.assert_allclose(
          le_kw[f'fourier_amps_{suffix}'],
          valley.fourier_amps_hartree,
          rtol=0.0,
          atol=1.0e-15,
      )
      np.testing.assert_allclose(
          le_kw[f'fourier_phases_{suffix}'],
          valley.fourier_phases_rad,
          rtol=0.0,
          atol=1.0e-14,
      )

    exp_fc_e = (
        float(v_q1.mean_energy_hartree - v_ref.mean_energy_hartree)
        + 1.5 / tmose2_continuum.HARTREE_TO_MEV
    )
    exp_fc_q2 = (
        float(v_q2.mean_energy_hartree - v_ref.mean_energy_hartree)
        - 2.0 / tmose2_continuum.HARTREE_TO_MEV
    )
    exp_fc_q3 = (
        float(v_q3.mean_energy_hartree - v_ref.mean_energy_hartree)
        + 3.0 / tmose2_continuum.HARTREE_TO_MEV
    )
    self.assertAlmostEqual(float(le_kw['fourier_const_e']), exp_fc_e, places=15)
    self.assertAlmostEqual(
        float(le_kw['fourier_const_q2']), exp_fc_q2, places=15
    )
    self.assertAlmostEqual(
        float(le_kw['fourier_const_q3']), exp_fc_q3, places=15
    )

    # Double base_config.resolve(cfg) is idempotent:
    cfg_double = base_config.resolve(cfg)
    le_double = cfg_double.system.make_local_energy_kwargs
    self.assertEqual(
        tuple(cfg_double.system.electrons), tuple(cfg.system.electrons)
    )
    np.testing.assert_allclose(
        le_double['masses'], le_kw['masses'], rtol=0.0, atol=1.0e-15
    )
    for k in ('mass_tensor_e', 'mass_tensor_q2', 'mass_tensor_q3'):
      np.testing.assert_allclose(le_double[k], le_kw[k], rtol=0.0, atol=1.0e-15)
    for k in ('fourier_const_e', 'fourier_const_q2', 'fourier_const_q3'):
      self.assertAlmostEqual(float(le_double[k]), float(le_kw[k]), places=15)
    self.assertAlmostEqual(
        float(cfg_double.optim.energy_scale),
        float(cfg.optim.energy_scale),
        places=15,
    )
    self.assertAlmostEqual(
        float(cfg_double.system.moire.valley_ref_mean_energy_hartree),
        float(cfg.system.moire.valley_ref_mean_energy_hartree),
        places=15,
    )

    # Spin-polarized 3-valley filling:
    cfg_pol = tmose2_0deg_cb_wigner.build_preset_config(
        **{**preset_kw, 'spin_polarized': True}
    )
    cfg_pol.system.moire.fourier_cutoff = 6
    cfg_pol = base_config.resolve(cfg_pol)
    self.assertEqual(tuple(cfg_pol.system.electrons), (12, 0, 8, 0, 4, 0))

    # Explicit 6-channel mcfg.nspins:
    cfg_nsp = tmose2_0deg_cb_wigner.get_config()
    cfg_nsp.system.moire.fourier_cutoff = 6
    cfg_nsp.system.moire.three_valley = True
    cfg_nsp.system.moire.nspins = (5, 5, 4, 4, 3, 3)
    cfg_nsp = base_config.resolve(cfg_nsp)
    self.assertEqual(tuple(cfg_nsp.system.electrons), (5, 5, 4, 4, 3, 3))

    # Fractional q1/q2_electrons_per_cell on 2x2 (must not truncate to int):
    cfg_frac = tmose2_0deg_cb_wigner.build_preset_config(
        nu=4.0,
        supercell_matrix=((2, 0), (0, 2)),
        config_module='.test_3v_frac',
        three_valley=True,
        q1_electrons_per_cell=1.5,
        q2_electrons_per_cell=1.5,
        delta_t_mev=9.0,
        delta_t_q2_mev=9.0,
        delta_t_q3_mev=4.0,
        deformation_model='none',
        include_heterostrain_deformation=False,
    )
    cfg_frac.system.moire.fourier_cutoff = 6
    cfg_frac = base_config.resolve(cfg_frac)
    self.assertAlmostEqual(
        float(cfg_frac.system.moire.q1_electrons_per_cell), 1.5
    )
    self.assertAlmostEqual(
        float(cfg_frac.system.moire.q2_electrons_per_cell), 1.5
    )
    self.assertEqual(tuple(cfg_frac.system.electrons), (3, 3, 3, 3, 2, 2))

    # 3. valley_index_q3=None with valley_index=0, valley_index_q2=1 selects 2:
    cfg_auto2 = tmose2_0deg_cb_wigner.build_preset_config(
        **{
            **preset_kw,
            'valley_index': 0,
            'valley_index_q2': 1,
            'valley_index_q3': None,
        }
    )
    cfg_auto2.system.moire.fourier_cutoff = 6
    cfg_auto2 = base_config.resolve(cfg_auto2)
    le_auto2 = cfg_auto2.system.make_local_energy_kwargs
    np.testing.assert_allclose(
        le_auto2['mass_tensor_e'], ref_model.valleys[0].mass_tensor_m0, atol=1e-14
    )
    np.testing.assert_allclose(
        le_auto2['mass_tensor_q2'],
        ref_model.valleys[1].mass_tensor_m0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        le_auto2['mass_tensor_q3'],
        ref_model.valleys[2].mass_tensor_m0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        le_auto2['fourier_amps_q3'],
        ref_model.valleys[2].fourier_amps_hartree,
        rtol=0.0,
        atol=1e-15,
    )
    self.assertFalse(
        np.allclose(
            le_auto2['mass_tensor_q3'], ref_model.valleys[0].mass_tensor_m0
        )
    )

    # 4. User overrides: mass_tensor_q3, offset_q3, and mass_model='isotropic':
    cfg_ovr = tmose2_0deg_cb_wigner.build_preset_config(**preset_kw)
    cfg_ovr.system.moire.fourier_cutoff = 6
    custom_mt_q3 = ((0.62, 0.08), (0.08, 1.18))
    cfg_ovr.system.moire.mass_tensor_q3 = custom_mt_q3
    cfg_ovr.system.moire.offset_q3 = (12.5, -7.25)
    cfg_ovr = base_config.resolve(cfg_ovr)
    le_ovr = cfg_ovr.system.make_local_energy_kwargs
    np.testing.assert_allclose(
        le_ovr['mass_tensor_q3'], custom_mt_q3, rtol=0.0, atol=1.0e-15
    )
    self.assertEqual(tuple(le_ovr['offset_q3']), (12.5, -7.25))
    self.assertAlmostEqual(float(le_ovr['mass_q3']), 0.90, places=14)
    self.assertAlmostEqual(float(le_ovr['masses'][2]), 0.90, places=14)

    cfg_iso = tmose2_0deg_cb_wigner.build_preset_config(**preset_kw)
    cfg_iso.system.moire.fourier_cutoff = 6
    cfg_iso.system.moire.mass_model = 'isotropic'
    cfg_iso.system.moire.mass_e = 0.55
    cfg_iso.system.moire.mass_h = 0.65
    cfg_iso.system.moire.mass_q3 = 0.85
    cfg_iso = base_config.resolve(cfg_iso)
    le_iso = cfg_iso.system.make_local_energy_kwargs
    self.assertIsNone(le_iso['mass_tensor_e'])
    self.assertIsNone(le_iso['mass_tensor_q2'])
    self.assertIsNone(le_iso['mass_tensor_q3'])
    self.assertEqual(tuple(le_iso['masses']), (0.55, 0.65, 0.85))
    self.assertAlmostEqual(float(le_iso['mass_q3']), 0.85, places=15)

    # 5. Generic 6-channel anisotropic moire config via base_config.default():
    cfg_gen = base_config.default()
    with cfg_gen.ignore_type():
      cfg_gen.system.ndim = 2
      cfg_gen.system.electrons = (1, 1, 1, 1, 1, 1)
      cfg_gen.system.anisotropic = True
      cfg_gen.system.make_local_energy_fn = (
          'ferminet.moire.hamiltonian.local_energy'
      )
      cfg_gen.system.make_local_energy_kwargs = {'same_charge_valleys': True}
      cfg_gen.system.moire = ml_collections.ConfigDict(
          {
              'anisotropic': True,
              'lattice_constant': 100.0,
              'primitive_lattice': None,
              'supercell_matrix': ((1, 0), (0, 1)),
              'supercell_lattice': None,
              'moire_lattice_e': None,
              'moire_lattice_h': None,
              'v_e': 0.0,
              'v_h': 0.0,
              'phi_e': 0.0,
              'phi_h': 0.0,
              'masses': (0.5, 0.6, 0.9),
              'mass_q3': 0.7,
              'offset_q3': (1.0, -2.0),
          },
          type_safe=False,
      )
    cfg_gen = base_config.resolve(cfg_gen)
    le_gen = cfg_gen.system.make_local_energy_kwargs
    self.assertEqual(tuple(le_gen['masses']), (0.5, 0.6, 0.9))
    self.assertAlmostEqual(float(le_gen['mass_q3']), 0.9, places=15)
    self.assertEqual(tuple(le_gen['offset_q3']), (1.0, -2.0))

    # 6. Validation errors & 1-valley / 2-valley backwards-compat guards:
    cfg_bad_4ch = tmose2_0deg_cb_wigner.get_config()
    cfg_bad_4ch.system.moire.fourier_cutoff = 6
    cfg_bad_4ch.system.moire.three_valley = True
    cfg_bad_4ch.system.moire.nspins = (4, 4, 2, 2)
    with self.assertRaises(ValueError):
      base_config.resolve(cfg_bad_4ch)

    cfg_bad_6ch = tmose2_0deg_cb_wigner.get_config()
    cfg_bad_6ch.system.moire.fourier_cutoff = 6
    cfg_bad_6ch.system.moire.three_valley = False
    cfg_bad_6ch.system.moire.nspins = (2, 2, 2, 2, 2, 2)
    with self.assertRaises(ValueError):
      base_config.resolve(cfg_bad_6ch)

    cfg_no_q2 = tmose2_0deg_cb_wigner.get_config()
    cfg_no_q2.system.moire.fourier_cutoff = 6
    cfg_no_q2.system.moire.three_valley = True
    cfg_no_q2.system.moire.nu = 6.0
    cfg_no_q2.system.moire.q1_electrons_per_cell = 3
    cfg_no_q2.system.moire.q2_electrons_per_cell = None
    with self.assertRaises(ValueError):
      base_config.resolve(cfg_no_q2)

    cfg_over = tmose2_0deg_cb_wigner.get_config()
    cfg_over.system.moire.fourier_cutoff = 6
    cfg_over.system.moire.three_valley = True
    cfg_over.system.moire.nu = 4.0
    cfg_over.system.moire.q1_electrons_per_cell = 3
    cfg_over.system.moire.q2_electrons_per_cell = 2
    with self.assertRaises(ValueError):
      base_config.resolve(cfg_over)

    q3_keys = (
        'mass_q3',
        'mass_tensor_q3',
        'offset_q3',
        'fourier_gvectors_q3',
        'fourier_amps_q3',
        'fourier_phases_q3',
        'fourier_const_q3',
    )
    cfg_1v = tmose2_0deg_cb_wigner.get_config()
    cfg_1v.system.moire.fourier_cutoff = 6
    cfg_1v = base_config.resolve(cfg_1v)
    for k in q3_keys:
      self.assertNotIn(k, cfg_1v.system.make_local_energy_kwargs)

    cfg_2v = tmose2_0deg_cb_wigner.build_preset_config(
        nu=4.0,
        supercell_matrix=((2, 0), (0, 2)),
        config_module='.test_2v_guard',
        two_valley=True,
        q1_electrons_per_cell=3,
        delta_t_mev=9.0,
        delta_t_q2_mev=9.0,
        deformation_model='none',
        include_heterostrain_deformation=False,
    )
    cfg_2v.system.moire.fourier_cutoff = 6
    cfg_2v = base_config.resolve(cfg_2v)
    for k in q3_keys:
      self.assertNotIn(k, cfg_2v.system.make_local_energy_kwargs)

  def test_three_valley_ewald_fourier_potential_and_local_energy(self):
    """Checks 6-ch Ewald, 3-valley Fourier potential, and kinetic/local energy."""
    from ferminet.moire import ewald as moire_ewald

    x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
      model = tmose2_continuum.build_tmose2_continuum_model(
          nu_filling=6.0,
          eta_pinning=0.28,
          deformation_model='none',
          include_heterostrain_deformation=False,
          delta_t_mev=9.0,
          delta_t_q2_mev=9.0,
          delta_t_q3_mev=4.0,
          fourier_cutoff=6,
          grid_n=64,
      )
      prim = model.primitive_lattice_bohr
      sim = geometry.supercell_lattice(prim, np.array([[2, 0], [0, 1]]))
      vq1 = model.valleys[2]
      vq2 = model.valleys[1]
      vq3 = model.valleys[0]

      rng = np.random.default_rng(314)
      pos_np = rng.normal(scale=85.0, size=(6, 2))
      pos = jnp.asarray(pos_np.reshape(-1), dtype=jnp.float64)
      nspins_6 = (2, 1, 1, 1, 1, 0)

      # 1. 6-channel coplanar BilayerEwaldSum matches 1-valley (6, 0) and
      #    4-channel (6, 0, 0, 0) to 1e-13, and rejects invalid arguments:
      ew_6ch = moire_ewald.BilayerEwaldSum(
          lattice=sim,
          nspins=nspins_6,
          interlayer_distance=0.0,
          dielectric_constant=3.73,
          ewald_gmax=20,
          include_capacitor=False,
          allow_charged_capacitor=True,
          same_charge_valleys=True,
      )
      ew_2ch = moire_ewald.BilayerEwaldSum(
          lattice=sim,
          nspins=(6, 0),
          interlayer_distance=0.0,
          dielectric_constant=3.73,
          ewald_gmax=20,
          include_capacitor=False,
          allow_charged_capacitor=True,
      )
      ew_4ch = moire_ewald.BilayerEwaldSum(
          lattice=sim,
          nspins=(6, 0, 0, 0),
          interlayer_distance=0.0,
          dielectric_constant=3.73,
          ewald_gmax=20,
          include_capacitor=False,
          allow_charged_capacitor=True,
      )
      e_6ch = float(ew_6ch.energy(pos))
      self.assertAlmostEqual(e_6ch, float(ew_2ch.energy(pos)), delta=1.0e-13)
      self.assertAlmostEqual(e_6ch, float(ew_4ch.energy(pos)), delta=1.0e-13)

      with self.assertRaises(ValueError):
        moire_ewald.BilayerEwaldSum(
            lattice=sim,
            nspins=nspins_6,
            interlayer_distance=0.0,
            dielectric_constant=3.73,
            ewald_gmax=12,
            same_charge_valleys=False,
        )
      with self.assertRaises(ValueError):
        moire_ewald.BilayerEwaldSum(
            lattice=sim,
            nspins=nspins_6,
            interlayer_distance=1.5,
            dielectric_constant=3.73,
            ewald_gmax=12,
            same_charge_valleys=True,
        )

      # 2. 3-valley make_moire_potential: PBC, offset_q3, fourier_const_q3-only,
      #    and anisotropic=False guards:
      pot_kw = dict(
          nspins=nspins_6,
          simulation_lattice=sim,
          moire_lattice=prim,
          anisotropic=True,
          fourier_gvectors_e=vq1.fourier_gvectors_bohr_inv,
          fourier_amps_e=vq1.fourier_amps_hartree,
          fourier_phases_e=vq1.fourier_phases_rad,
          fourier_const_e=1.0e-4,
          fourier_gvectors_q2=vq2.fourier_gvectors_bohr_inv,
          fourier_amps_q2=vq2.fourier_amps_hartree,
          fourier_phases_q2=vq2.fourier_phases_rad,
          fourier_const_q2=-2.0e-4,
          fourier_gvectors_q3=vq3.fourier_gvectors_bohr_inv,
          fourier_amps_q3=vq3.fourier_amps_hartree,
          fourier_phases_q3=vq3.fourier_phases_rad,
          fourier_const_q3=3.0e-4,
      )
      pot_3v = moire_hamiltonian.make_moire_potential(**pot_kw)
      val0 = float(pot_3v(pos))
      # Particle 0 in block 0 (Q1), particle 3 in block 1 (Q2), particle 5 in Q3:
      for p_idx in (0, 3, 5):
        for shift in (sim[:, 0], sim[:, 1]):
          pos_s = pos_np.copy()
          pos_s[p_idx] += shift
          val_s = float(pot_3v(jnp.asarray(pos_s.reshape(-1), dtype=jnp.float64)))
          self.assertAlmostEqual(val0, val_s, places=13)

      off_q3 = np.array([17.3, -24.8], dtype=np.float64)
      pot_3v_off = moire_hamiltonian.make_moire_potential(
          **pot_kw, offset_q3=off_q3
      )
      pos_shift_q3 = pos_np.copy()
      pos_shift_q3[5:] -= off_q3
      val_off = float(pot_3v_off(pos))
      val_coord_shift = float(
          pot_3v(jnp.asarray(pos_shift_q3.reshape(-1), dtype=jnp.float64))
      )
      self.assertNotAlmostEqual(val_off, val0, places=8)
      self.assertAlmostEqual(val_off, val_coord_shift, places=14)

      # fourier_const_q3-only adds n_q3 * 0.0123 and rejects generic mass_tensor:
      nspins_nq3_2 = (1, 1, 1, 1, 2, 0)
      pot_c0 = moire_hamiltonian.make_moire_potential(
          nspins=nspins_nq3_2,
          simulation_lattice=sim,
          moire_lattice=prim,
          anisotropic=True,
          fourier_gvectors_e=vq1.fourier_gvectors_bohr_inv,
          fourier_amps_e=vq1.fourier_amps_hartree,
          fourier_phases_e=vq1.fourier_phases_rad,
          fourier_gvectors_q2=vq2.fourier_gvectors_bohr_inv,
          fourier_amps_q2=vq2.fourier_amps_hartree,
          fourier_phases_q2=vq2.fourier_phases_rad,
          fourier_gvectors_q3=None,
          fourier_amps_q3=None,
          fourier_const_q3=0.0,
      )
      pot_c_only = moire_hamiltonian.make_moire_potential(
          nspins=nspins_nq3_2,
          simulation_lattice=sim,
          moire_lattice=prim,
          anisotropic=True,
          fourier_gvectors_e=vq1.fourier_gvectors_bohr_inv,
          fourier_amps_e=vq1.fourier_amps_hartree,
          fourier_phases_e=vq1.fourier_phases_rad,
          fourier_gvectors_q2=vq2.fourier_gvectors_bohr_inv,
          fourier_amps_q2=vq2.fourier_amps_hartree,
          fourier_phases_q2=vq2.fourier_phases_rad,
          fourier_gvectors_q3=None,
          fourier_amps_q3=None,
          fourier_const_q3=0.0123,
      )
      self.assertAlmostEqual(
          float(pot_c_only(pos)) - float(pot_c0(pos)),
          2.0 * 0.0123,
          places=14,
      )

      dummy_f = lambda params, r, s, a, c: (
          jnp.asarray(1.0, dtype=r.dtype),
          jnp.asarray(0.0, dtype=r.dtype),
      )
      charges = jnp.zeros((1,), dtype=jnp.float64)
      atoms = jnp.zeros((1, 2), dtype=jnp.float64)
      with self.assertRaises(ValueError):
        moire_hamiltonian.local_energy(
            f=dummy_f,
            charges=charges,
            nspins=nspins_nq3_2,
            ndim=2,
            lattice=sim,
            moire_lattice=prim,
            anisotropic=True,
            mass_tensor=vq1.mass_tensor_m0,
            fourier_gvectors_q3=None,
            fourier_amps_q3=None,
            fourier_const_q3=0.0123,
            same_charge_valleys=True,
        )

      # anisotropic=False rejects mass_tensor_q3 and fourier_*_q3:
      with self.assertRaises(ValueError):
        moire_hamiltonian.make_moire_potential(
            nspins=(1, 1, 0, 0),
            simulation_lattice=sim,
            moire_lattice=prim,
            anisotropic=False,
            fourier_gvectors_q3=vq3.fourier_gvectors_bohr_inv,
        )
      with self.assertRaises(ValueError):
        moire_hamiltonian.make_moire_potential(
            nspins=(1, 1, 0, 0),
            simulation_lattice=sim,
            moire_lattice=prim,
            anisotropic=False,
            fourier_amps_q3=vq3.fourier_amps_hartree,
        )
      with self.assertRaises(ValueError):
        moire_hamiltonian.make_moire_potential(
            nspins=(1, 1, 0, 0),
            simulation_lattice=sim,
            moire_lattice=prim,
            anisotropic=False,
            fourier_const_q3=0.01,
        )
      with self.assertRaises(ValueError):
        moire_hamiltonian.local_energy(
            f=dummy_f,
            charges=charges,
            nspins=(1, 1, 0, 0),
            ndim=2,
            lattice=sim,
            moire_lattice=prim,
            anisotropic=False,
            mass_tensor_q3=vq3.mass_tensor_m0,
        )

      # 3. 3-valley local_kinetic_energy with 3 distinct rotated non-diagonal
      #    2x2 SPD mass tensors on real & complex analytical trial wavefunctions:
      def _rot_spd(lam1: float, lam2: float, angle_deg: float) -> np.ndarray:
        th = np.deg2rad(angle_deg)
        c, s = np.cos(th), np.sin(th)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return rot @ np.diag([lam1, lam2]) @ rot.T

      mt1 = _rot_spd(0.48, 1.08, 22.0)
      mt2 = _rot_spd(0.61, 1.32, 68.0)
      mt3 = _rot_spd(0.39, 0.94, 129.0)
      for mt in (mt1, mt2, mt3):
        self.assertGreater(abs(float(mt[0, 1])), 0.05)

      r_test_np = rng.normal(scale=0.6, size=(12,))
      r_test = jnp.asarray(r_test_np, dtype=jnp.float64)
      raw_a = rng.normal(scale=0.3, size=(12, 12))
      a_mat = 0.5 * (raw_a + raw_a.T) + 0.5 * np.eye(12)
      b_vec = rng.normal(scale=0.4, size=(12,))
      raw_c = rng.normal(scale=0.25, size=(12, 12))
      c_mat = 0.5 * (raw_c + raw_c.T)
      k_vec = rng.normal(scale=0.5, size=(12,))
      q_vecs = rng.normal(scale=0.8, size=(6, 2))
      c_cos = rng.normal(scale=0.2, size=(6,))

      a_j = jnp.asarray(a_mat, dtype=jnp.float64)
      b_j = jnp.asarray(b_vec, dtype=jnp.float64)
      c_j = jnp.asarray(c_mat, dtype=jnp.float64)
      k_j = jnp.asarray(k_vec, dtype=jnp.float64)
      q_j = jnp.asarray(q_vecs, dtype=jnp.float64)
      ccos_j = jnp.asarray(c_cos, dtype=jnp.float64)

      def _trial_logabs(r: jnp.ndarray) -> jnp.ndarray:
        r2 = jnp.reshape(r, (6, 2))
        quad = -0.5 * jnp.sum(r * (a_j @ r)) + jnp.sum(b_j * r)
        pw = jnp.sum(ccos_j * jnp.cos(jnp.sum(q_j * r2, axis=-1)))
        return quad + pw

      def _trial_phase(r: jnp.ndarray) -> jnp.ndarray:
        return 0.5 * jnp.sum(r * (c_j @ r)) + jnp.sum(k_j * r)

      def f_real(params, r, s, a, c):
        del params, s, a, c
        return jnp.asarray(1.0, dtype=r.dtype), _trial_logabs(r)

      def f_complex(params, r, s, a, c):
        del params, s, a, c
        return _trial_phase(r), _trial_logabs(r)

      # Exact closed-form gradient and 2x2 per-particle Hessians:
      grad_u_np = -a_mat @ r_test_np + b_vec
      grad_th_np = c_mat @ r_test_np + k_vec
      r2_np = r_test_np.reshape(6, 2)
      h_u_blocks = []
      h_th_blocks = []
      g_u_blocks = []
      g_th_blocks = []
      for p in range(6):
        sl = slice(2 * p, 2 * p + 2)
        arg = float(np.dot(q_vecs[p], r2_np[p]))
        g_u_p = grad_u_np[sl] - c_cos[p] * np.sin(arg) * q_vecs[p]
        h_u_p = (
            -a_mat[sl, sl]
            - c_cos[p] * np.cos(arg) * np.outer(q_vecs[p], q_vecs[p])
        )
        g_u_blocks.append(g_u_p)
        h_u_blocks.append(h_u_p)
        g_th_blocks.append(grad_th_np[sl])
        h_th_blocks.append(c_mat[sl, sl])

      def _exact_ke(w_per_particle, complex_output: bool):
        total = 0.0j if complex_output else 0.0
        for p in range(6):
          w_p = w_per_particle[p]
          if complex_output:
            g_p = g_u_blocks[p] + 1.0j * g_th_blocks[p]
            h_p = h_u_blocks[p] + 1.0j * h_th_blocks[p]
          else:
            g_p = g_u_blocks[p]
            h_p = h_u_blocks[p]
          total -= 0.5 * (np.trace(w_p @ h_p) + g_p @ w_p @ g_p)
        return total

      w_aniso = [
          np.linalg.inv(mt1),
          np.linalg.inv(mt1),
          np.linalg.inv(mt1),
          np.linalg.inv(mt2),
          np.linalg.inv(mt2),
          np.linalg.inv(mt3),
      ]
      spins_6 = jnp.array([1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=jnp.float64)
      data_trial = networks.FermiNetData(
          positions=r_test, spins=spins_6, atoms=atoms, charges=charges
      )

      for complex_out, wf_fn in ((False, f_real), (True, f_complex)):
        ref_ke = _exact_ke(w_aniso, complex_output=complex_out)
        for method in ('folx', 'default'):
          ke_val = moire_hamiltonian.local_kinetic_energy(
              wf_fn,
              nspins=nspins_6,
              masses=(0.78, 0.78, 0.78),
              ndim=2,
              complex_output=complex_out,
              laplacian_method=method,
              mass_tensor_e=mt1,
              mass_tensor_h=mt2,
              mass_tensor_q3=mt3,
          )({}, data_trial)
          np.testing.assert_allclose(ke_val, ref_ke, rtol=1.0e-11, atol=1.0e-11)

      # Also verify mass_tensor_q2 routing through local_energy on trial wf:
      el_trial_folx, _ = moire_hamiltonian.local_energy(
          f=f_real,
          charges=charges,
          nspins=nspins_6,
          ndim=2,
          lattice=sim,
          moire_lattice=prim,
          masses=(0.78, 0.78, 0.78),
          dielectric_constant=3.73,
          ewald_gmax=16,
          include_capacitor=False,
          allow_charged_capacitor=True,
          anisotropic=True,
          laplacian_method='folx',
          mass_tensor_e=mt1,
          mass_tensor_q2=mt2,
          mass_tensor_q3=mt3,
          same_charge_valleys=True,
      )({}, jax.random.PRNGKey(0), data_trial)
      el_trial_ref = _exact_ke(w_aniso, complex_output=False) + float(
          moire_ewald.BilayerEwaldSum(
              lattice=sim,
              nspins=nspins_6,
              interlayer_distance=0.0,
              dielectric_constant=3.73,
              ewald_gmax=16,
              include_capacitor=False,
              allow_charged_capacitor=True,
              same_charge_valleys=True,
          ).energy(r_test)
      )
      np.testing.assert_allclose(
          el_trial_folx, el_trial_ref, rtol=1.0e-11, atol=1.0e-11
      )

      # Isotropic 6-channel local_kinetic_energy with masses=(0.5, 0.7, 1.1):
      w_iso = [
          np.eye(2) / m for m in (0.5, 0.5, 0.5, 0.7, 0.7, 1.1)
      ]
      for complex_out, wf_fn in ((False, f_real), (True, f_complex)):
        ref_iso = _exact_ke(w_iso, complex_output=complex_out)
        for method in ('folx', 'default'):
          ke_iso = moire_hamiltonian.local_kinetic_energy(
              wf_fn,
              nspins=nspins_6,
              masses=(0.5, 0.7, 1.1),
              ndim=2,
              complex_output=complex_out,
              laplacian_method=method,
          )({}, data_trial)
          np.testing.assert_allclose(ke_iso, ref_iso, rtol=1.0e-11, atol=1.0e-11)

      # 4. FermiNet 6-channel local_energy for (2, 1, 1, 1, 1, 0) and
      #    zero-occupied middle valley (1, 1, 0, 0, 1, 1): folx vs default:
      for nspins_net, seed in (((2, 1, 1, 1, 1, 0), 17), ((1, 1, 0, 0, 1, 1), 23)):
        n_tot = sum(nspins_net)
        fl = pbc_feature_layer.make_pbc_feature_layer(
            natoms=1,
            nspins=nspins_net,
            ndim=2,
            lattice=sim,
            include_r_ae=False,
            interlayer_distance=0.0,
            distance_scale=geometry.average_lattice_period(prim),
        )
        env = pbc_envelopes.make_multiwave_envelope(
            pbc_envelopes.make_kpoints(sim, nspins_net, ndim=2)
        )
        net = networks.make_fermi_net(
            nspins_net,
            charges,
            ndim=2,
            lattice=sim,
            determinants=1,
            envelope=env,
            feature_layer=fl,
            jastrow='none',
            full_det=True,
            hidden_dims=((8, 4),),
        )
        k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
        params = net.init(k1)
        pos_net = jax.random.normal(k2, (2 * n_tot,), dtype=jnp.float64) * 40.0
        spins_net = jnp.ones((n_tot,), dtype=jnp.float64)
        data_net = networks.FermiNetData(
            positions=pos_net, spins=spins_net, atoms=atoms, charges=charges
        )
        net_le_kw = dict(
            f=net.apply,
            charges=charges,
            nspins=nspins_net,
            ndim=2,
            lattice=sim,
            moire_lattice=prim,
            masses=(0.78, 0.78, 0.78),
            dielectric_constant=3.73,
            ewald_gmax=16,
            include_capacitor=False,
            allow_charged_capacitor=True,
            anisotropic=True,
            mass_tensor_e=mt1,
            mass_tensor_q2=mt2,
            mass_tensor_q3=mt3,
            fourier_gvectors_e=vq1.fourier_gvectors_bohr_inv,
            fourier_amps_e=vq1.fourier_amps_hartree,
            fourier_phases_e=vq1.fourier_phases_rad,
            fourier_const_e=1.0e-4,
            fourier_gvectors_q2=vq2.fourier_gvectors_bohr_inv,
            fourier_amps_q2=vq2.fourier_amps_hartree,
            fourier_phases_q2=vq2.fourier_phases_rad,
            fourier_const_q2=-2.0e-4,
            fourier_gvectors_q3=vq3.fourier_gvectors_bohr_inv,
            fourier_amps_q3=vq3.fourier_amps_hartree,
            fourier_phases_q3=vq3.fourier_phases_rad,
            fourier_const_q3=3.0e-4,
            same_charge_valleys=True,
        )
        el_folx, _ = moire_hamiltonian.local_energy(
            laplacian_method='folx', **net_le_kw
        )(params, jax.random.PRNGKey(0), data_net)
        el_def, _ = moire_hamiltonian.local_energy(
            laplacian_method='default', **net_le_kw
        )(params, jax.random.PRNGKey(0), data_net)
        np.testing.assert_allclose(el_folx, el_def, rtol=1.0e-11, atol=1.0e-11)

      # 5. Rejects mass_tensor_q3 when nspins=(1, 1, 1, 1) (4-channel):
      with self.assertRaises(ValueError):
        moire_hamiltonian.local_kinetic_energy(
            f_real,
            nspins=(1, 1, 1, 1),
            masses=(0.78, 0.78),
            ndim=2,
            mass_tensor_e=mt1,
            mass_tensor_h=mt2,
            mass_tensor_q3=mt3,
        )
      with self.assertRaises(ValueError):
        moire_hamiltonian.local_energy(
            f=f_real,
            charges=charges,
            nspins=(1, 1, 1, 1),
            ndim=2,
            lattice=sim,
            moire_lattice=prim,
            anisotropic=True,
            mass_tensor_e=mt1,
            mass_tensor_q2=mt2,
            mass_tensor_q3=mt3,
            same_charge_valleys=True,
        )
    finally:
      jax.config.update('jax_enable_x64', x64_prev)

  def test_three_valley_cli_types_valley_identity_and_reference_energy(self):
    """Regression checks for 3-valley CLI types, valley identity, and ref energy."""
    # 1. CLI placeholder field types on get_config() and build_preset_config():
    cfg_default = tmose2_0deg_cb_wigner.get_config()
    m_def = cfg_default.system.moire
    for name, expected_type in (
        ('q1_electrons_per_cell', float),
        ('q2_electrons_per_cell', float),
        ('nspins', tuple),
        ('valley_index_q3', int),
        ('deterministic_valley_order', bool),
    ):
      self.assertIsNone(m_def[name])
      self.assertIs(m_def.get_type(name), expected_type)

    cfg_preset = tmose2_0deg_cb_wigner.build_preset_config(
        nu=6.0,
        supercell_matrix=((2, 0), (0, 2)),
        config_module='.test_3v_cli_types',
        three_valley=True,
        q1_electrons_per_cell=3,
        q2_electrons_per_cell=2,
        deterministic_valley_order=True,
    )
    m_pre = cfg_preset.system.moire
    self.assertIs(m_pre.get_type('q1_electrons_per_cell'), float)
    self.assertIs(m_pre.get_type('q2_electrons_per_cell'), float)
    m_pre.fourier_cutoff = 6
    m_pre.q1_electrons_per_cell = 1.5
    m_pre.q2_electrons_per_cell = 1.5
    cfg_preset = base_config.resolve(cfg_preset)
    self.assertEqual(tuple(cfg_preset.system.electrons), (3, 3, 3, 3, 6, 6))
    self.assertAlmostEqual(
        float(cfg_preset.system.moire.q1_electrons_per_cell), 1.5
    )
    self.assertAlmostEqual(
        float(cfg_preset.system.moire.q2_electrons_per_cell), 1.5
    )

    # deterministic_valley_order=True keeps (1, 2, 3) even with zero delta_t_*
    # and homogeneous uniaxial strain:
    cfg_det_strain = tmose2_0deg_cb_wigner.build_preset_config(
        nu=6.0,
        supercell_matrix=((2, 0), (0, 2)),
        config_module='.test_3v_det_strain',
        three_valley=True,
        q1_electrons_per_cell=3,
        q2_electrons_per_cell=2,
        valley_index=2,
        valley_index_q2=1,
        valley_index_q3=None,
        delta_t_mev=0.0,
        delta_t_q2_mev=0.0,
        delta_t_q3_mev=0.0,
        deterministic_valley_order=True,
    )
    cfg_det_strain.system.moire.fourier_cutoff = 6
    cfg_det_strain.system.moire.eps_homo_uniaxial = 0.002
    cfg_det_strain = base_config.resolve(cfg_det_strain)
    self.assertEqual(
        tuple(cfg_det_strain.system.moire.resolved_ferreira_indices),
        (1, 2, 3),
    )

    # 2. resolved_ferreira_indices accuracy for (2, 1, None) and default (0, 1, None):
    self.assertEqual(
        tuple(cfg_preset.system.moire.resolved_ferreira_indices),
        (1, 2, 3),
    )
    cfg_def_3v = tmose2_0deg_cb_wigner.get_config()
    m_d3 = cfg_def_3v.system.moire
    m_d3.fourier_cutoff = 6
    m_d3.three_valley = True
    m_d3.deterministic_valley_order = True
    m_d3.nu = 6.0
    m_d3.q1_electrons_per_cell = 3.0
    m_d3.q2_electrons_per_cell = 2.0
    cfg_def_3v = base_config.resolve(cfg_def_3v)
    self.assertEqual(
        tuple(cfg_def_3v.system.moire.resolved_ferreira_indices),
        (3, 2, 1),
    )

    # 3. Duplicate physical valley rejection:
    for vq2_idx, vq3_idx in ((2, None), (1, 2), (1, 1)):
      cfg_dup = tmose2_0deg_cb_wigner.get_config()
      m_dup = cfg_dup.system.moire
      m_dup.fourier_cutoff = 6
      m_dup.three_valley = True
      m_dup.deterministic_valley_order = True
      m_dup.nu = 6.0
      m_dup.q1_electrons_per_cell = 3.0
      m_dup.q2_electrons_per_cell = 2.0
      m_dup.valley_index = 2
      m_dup.valley_index_q2 = vq2_idx
      m_dup.valley_index_q3 = vq3_idx
      with self.assertRaisesRegex(ValueError, 'distinct valley indices'):
        base_config.resolve(cfg_dup)

    # 4. Positional backwards compatibility of build_tmose2_continuum_model:
    sig = inspect.signature(tmose2_continuum.build_tmose2_continuum_model)
    bound = sig.bind(*([None] * 16), False, True, False, True)
    bound.apply_defaults()
    self.assertIs(bound.arguments['include_piezo'], False)
    self.assertIs(bound.arguments['include_ferroelectric'], True)
    self.assertIs(bound.arguments['ez_use_cell_area'], False)
    self.assertIs(bound.arguments['deterministic_valley_order'], True)
    self.assertEqual(bound.arguments['delta_t_q3_mev'], 0.0)
    self.assertEqual(
        sig.parameters['delta_t_q3_mev'].kind, inspect.Parameter.KEYWORD_ONLY
    )

    # 5. Reference energy restoration identity across delta_t_q3_mev scans:
    resolved_by_dt = {}
    for dt_q3 in (0.0, 4.0):
      cfg_ref = tmose2_0deg_cb_wigner.get_config()
      m_ref = cfg_ref.system.moire
      m_ref.fourier_cutoff = 6
      m_ref.three_valley = True
      m_ref.nspins = (2, 2, 2, 2, 0, 0)
      m_ref.valley_index = 2
      m_ref.valley_index_q2 = 1
      m_ref.valley_index_q3 = 0
      m_ref.deterministic_valley_order = True
      m_ref.delta_t_q3_mev = dt_q3
      resolved_by_dt[dt_q3] = base_config.resolve(cfg_ref)

    cfg_0, cfg_4 = resolved_by_dt[0.0], resolved_by_dt[4.0]
    le_0 = cfg_0.system.make_local_energy_kwargs
    le_4 = cfg_4.system.make_local_energy_kwargs
    np.testing.assert_allclose(
        le_0['fourier_amps_e'], le_4['fourier_amps_e'], rtol=0.0, atol=1.0e-15
    )
    np.testing.assert_allclose(
        le_0['fourier_amps_q2'], le_4['fourier_amps_q2'], rtol=0.0, atol=1.0e-15
    )
    ref_0 = float(cfg_0.system.moire.valley_ref_mean_energy_hartree)
    ref_4 = float(cfg_4.system.moire.valley_ref_mean_energy_hartree)
    self.assertGreater(abs(ref_4 - ref_0), 1.0e-6)
    self.assertAlmostEqual(
        float(le_0['fourier_const_e']) + ref_0,
        float(le_4['fourier_const_e']) + ref_4,
        delta=1.0e-12,
    )
    self.assertAlmostEqual(
        float(le_0['fourier_const_q2']) + ref_0,
        float(le_4['fourier_const_q2']) + ref_4,
        delta=1.0e-12,
    )


if __name__ == '__main__':
  absltest.main()
