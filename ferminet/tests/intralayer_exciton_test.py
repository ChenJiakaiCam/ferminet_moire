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

"""Comprehensive test suite for intralayer and two-sheet mixed-probe excitons."""

from __future__ import annotations

import contextlib
import copy
import csv
import json
import math
import os
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
from ferminet import base_config
from ferminet import checkpoint
from ferminet import jastrows
from ferminet import mcmc
from ferminet import networks
from ferminet import observables
from ferminet import train
from ferminet.configs import intralayer_exciton
from ferminet.moire import ewald as moire_ewald
from ferminet.moire import exciton_reference
from ferminet.moire import geometry as moire_geometry
from ferminet.moire import hamiltonian as moire_hamiltonian
from ferminet.pbc import envelopes as pbc_envelopes
from ferminet.pbc import feature_layer as pbc_feature_layer
import folx
import jax
import jax.numpy as jnp
import numpy as np
from scipy import special as scipy_special


HA_TO_EV = exciton_reference.HA_TO_EV
HA_TO_MEV = exciton_reference.HA_TO_MEV
BOHR_TO_NM = exciton_reference.BOHR_TO_NM
NM_TO_BOHR = 1.0 / BOHR_TO_NM
EULER_GAMMA = 0.5772156649015328606065120900824024310421


@contextlib.contextmanager
def _enable_x64():
  prev = jax.config.jax_enable_x64
  jax.config.update('jax_enable_x64', True)
  try:
    yield
  finally:
    jax.config.update('jax_enable_x64', prev)


def _sample_lattice_positions(key, n_particles: int, lattice: np.ndarray, dtype=jnp.float32):
  """Samples interior fractional positions mapped into the simulation cell."""
  frac = jax.random.uniform(key, (n_particles, 2), minval=0.05, maxval=0.95, dtype=dtype)
  lat = jnp.asarray(lattice, dtype=dtype)
  return jnp.reshape(frac @ lat.T, (-1,))


def _build_agp_net(
    nspins,
    *,
    sim_lattice: np.ndarray,
    prim_lattice: np.ndarray | None = None,
    d_bohr: float = 0.0,
    channel_layers=None,
    smooth_coplanar_r_ee: float = 0.0,
    distance_scale: float = 20.0,
    determinants: int = 2,
    hidden_dims=((16, 8),),
    full_det: bool = True,
    agp: bool = True,
    agp_pairing: str = 'eh',
    agp_blocks=None,
    agp_geminal_residual=None,
    jastrow=jastrows.JastrowType.NONE,
    jastrow_kwargs=None,
    complex_output: bool = False,
):
  """Builds a small 2D periodic FermiNet / AGP network for unit tests."""
  if prim_lattice is None:
    prim_lattice = sim_lattice
  atoms = jnp.zeros((1, 2), dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
  charges = jnp.ones((1,), dtype=atoms.dtype)
  fl = pbc_feature_layer.make_pbc_feature_layer(
      natoms=1,
      nspins=nspins,
      ndim=2,
      lattice=sim_lattice,
      primitive_lattice=prim_lattice,
      include_r_ae=False,
      interlayer_distance=d_bohr,
      distance_scale=distance_scale,
      channel_layers=channel_layers,
      smooth_coplanar_r_ee=smooth_coplanar_r_ee,
  )
  kpoints = pbc_envelopes.make_kpoints(sim_lattice, nspins, ndim=2)
  envelope = pbc_envelopes.make_multiwave_envelope(
      kpoints, distinct_kpoints_init=False
  )
  net = networks.make_fermi_net(
      nspins,
      charges,
      ndim=2,
      lattice=sim_lattice,
      determinants=determinants,
      envelope=envelope,
      feature_layer=fl,
      jastrow=jastrow,
      jastrow_kwargs=jastrow_kwargs,
      bias_orbitals=False,
      full_det=full_det,
      complex_output=complex_output,
      hidden_dims=hidden_dims,
      use_last_layer=False,
      agp=agp,
      agp_pairing=agp_pairing,
      agp_blocks=agp_blocks,
      agp_geminal_residual=agp_geminal_residual,
  )
  return net, atoms, charges


def _direct_hessian_kinetic(f_signed, params, data, nspins, masses):
  """Evaluates exact local kinetic energy via explicit jax.hessian."""
  inv_m = jnp.asarray(
      moire_hamiltonian._coordinate_inverse_masses(nspins, masses, ndim=2),
      dtype=data.positions.dtype,
  )

  def logabs_pos(pos):
    _, la = f_signed(params, pos, data.spins, data.atoms, data.charges)
    return la

  grad_la = jax.grad(logabs_pos)(data.positions)
  hess_la = jax.hessian(logabs_pos)(data.positions)
  lapl_la = jnp.diag(hess_la)
  return -0.5 * jnp.sum(inv_m * (lapl_la + grad_la**2))


# ---------------------------------------------------------------------------
# 1. ExcitonReferenceTest
# ---------------------------------------------------------------------------


class ExcitonReferenceTest(absltest.TestCase):
  """Tests for the standalone 2D radial exciton reference solver & fitter."""

  def test_analytic_2d_hydrogen(self):
    """Verifies exact 2D hydrogen E_b, <r>, r_rms, mode, and normalization."""
    model = exciton_reference.ExcitonModel(
        name='coulomb_2d',
        kernel='coulomb',
        d_nm=0.0,
        kappa=4.5,
        r_star_nm=0.0,
        mu=0.25,
    )
    res = exciton_reference.solve_radial_exciton(
        model, step_nm=0.001, radius_nm=15.0
    )
    # Exact 2D hydrogenic formulas for mu=0.25, kappa=4.5:
    # a_B^* = kappa / mu = 18 Bohr, E_b = 2 mu / kappa^2 Ha.
    a_b_nm = (model.kappa / model.mu) * BOHR_TO_NM
    exact_eb_mev = (2.0 * model.mu / (model.kappa**2)) * HA_TO_MEV
    exact_mean_r = 0.5 * a_b_nm
    exact_rms_r = math.sqrt(3.0 / 8.0) * a_b_nm
    exact_mode_r = 0.25 * a_b_nm

    self.assertAlmostEqual(exact_eb_mev, 671.886, places=2)
    self.assertAlmostEqual(exact_mean_r, 0.4763, places=4)
    self.assertAlmostEqual(exact_rms_r, 0.5833, places=4)

    np.testing.assert_allclose(res.binding_energy_mev, exact_eb_mev, rtol=1e-3)
    np.testing.assert_allclose(res.mean_r_nm, exact_mean_r, rtol=1e-3)
    np.testing.assert_allclose(res.rms_r_nm, exact_rms_r, rtol=1e-3)
    np.testing.assert_allclose(res.mode_r_nm, exact_mode_r, rtol=1e-2)

    # Verify radial normalization in both nm and Bohr units.
    step_nm = float(res.r_nm[1] - res.r_nm[0])
    step_bohr = float(res.r_bohr[1] - res.r_bohr[0])
    norm_nm = float(np.sum(2.0 * np.pi * res.r_nm * (res.phi_nm**2) * step_nm))
    norm_bohr = float(
        np.sum(2.0 * np.pi * res.r_bohr * (res.phi_bohr**2) * step_bohr)
    )
    np.testing.assert_allclose(norm_nm, 1.0, atol=1e-12)
    np.testing.assert_allclose(norm_bohr, 1.0, atol=1e-12)

  def test_all_seven_standard_cases(self):
    """Solves all 7 standard cases and checks benchmark observables & ordering."""
    cases = exciton_reference.standard_cases()
    self.assertLen(cases, 7)
    results = {
        m.name: exciton_reference.solve_radial_exciton(
            m, step_nm=0.002, radius_nm=25.0
        )
        for m in cases
    }

    # Built-in physical ordering & analytic checks pass.
    exciton_reference._run_checks(results)

    # Quantitative reference values.
    np.testing.assert_allclose(
        results['coulomb_2d'].binding_energy_mev, 671.886, rtol=2e-3
    )
    mono = results['monolayer']
    np.testing.assert_allclose(mono.binding_energy_mev, 180.0, atol=1.0)
    np.testing.assert_allclose(mono.rms_r_nm, 1.451, atol=0.02)
    np.testing.assert_allclose(mono.mode_r_nm, 0.735, atol=0.02)
    np.testing.assert_allclose(mono.prob_below_0p3nm, 0.068, atol=0.005)

    np.testing.assert_allclose(
        results['suspended'].binding_energy_mev, 522.5, atol=2.0
    )

    intra = results['two_sheet_intra']
    np.testing.assert_allclose(intra.binding_energy_mev, 158.4, atol=1.0)
    np.testing.assert_allclose(intra.rms_r_nm, 1.51, atol=0.03)

    inter = results['two_sheet_inter']
    np.testing.assert_allclose(inter.binding_energy_mev, 81.8, atol=1.0)
    np.testing.assert_allclose(inter.rms_r_nm, 2.66, atol=0.04)

    off065 = results['offset_065']
    self.assertGreater(off065.binding_energy_mev, inter.binding_energy_mev)
    self.assertLess(off065.binding_energy_mev, results['coulomb_2d'].binding_energy_mev)

    np.testing.assert_allclose(
        results['offset_270'].binding_energy_mev, 59.8, atol=1.0
    )

  def test_asymmetric_two_sheet_limits(self):
    """Checks r_{*,1}=0 -> monolayer RK, d=0 -> r_{*,0}+r_{*,1}, r_*=0 -> Coulomb."""
    r_grid = np.array([0.05, 0.2, 0.8, 2.5, 8.0], dtype=np.float64)

    # 1. r_{*,1} = 0 -> monolayer RK (both exact and r_{*,1} -> 0+ limit).
    m_mono = exciton_reference.ExcitonModel(
        'mono', 'rk', d_nm=0.0, kappa=4.5, r_star_nm=4.5, mu=0.25
    )
    m_intra_r1_zero = exciton_reference.ExcitonModel(
        'intra_0',
        'two_sheet_intra',
        d_nm=0.65,
        kappa=4.5,
        r_star_nm=4.5,
        r_star_other_nm=0.0,
        mu=0.25,
    )
    m_intra_r1_tiny = exciton_reference.ExcitonModel(
        'intra_tiny',
        'two_sheet_intra',
        d_nm=0.65,
        kappa=4.5,
        r_star_nm=4.5,
        r_star_other_nm=1e-6,
        mu=0.25,
    )
    v_mono = exciton_reference.potential_ev(r_grid, m_mono)
    np.testing.assert_allclose(
        exciton_reference.potential_ev(r_grid, m_intra_r1_zero),
        v_mono,
        rtol=1e-13,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        exciton_reference.potential_ev(r_grid, m_intra_r1_tiny),
        v_mono,
        rtol=1e-5,
    )

    # 2. d = 0 -> summed r_{*,0} + r_{*,1} (both intra and inter, exact & d->0+).
    m_sum = exciton_reference.ExcitonModel(
        'mono_sum', 'rk', d_nm=0.0, kappa=4.5, r_star_nm=8.0, mu=0.25
    )
    v_sum = exciton_reference.potential_ev(r_grid, m_sum)
    for kind in ('two_sheet_intra', 'two_sheet_inter'):
      m_d0 = exciton_reference.ExcitonModel(
          f'{kind}_d0',
          kind,
          d_nm=0.0,
          kappa=4.5,
          r_star_nm=3.0,
          r_star_other_nm=5.0,
          mu=0.25,
      )
      np.testing.assert_allclose(
          exciton_reference.potential_ev(r_grid, m_d0),
          v_sum,
          rtol=1e-13,
          atol=1e-14,
      )
      m_d_small = exciton_reference.ExcitonModel(
          f'{kind}_ds',
          kind,
          d_nm=1e-4,
          kappa=4.5,
          r_star_nm=3.0,
          r_star_other_nm=5.0,
          mu=0.25,
      )
      np.testing.assert_allclose(
          exciton_reference.potential_ev(r_grid, m_d_small),
          v_sum,
          rtol=2e-3,
      )

    # 3. r_* = 0 -> bare Coulomb (monolayer, intra, and finite-d inter).
    m_coul0 = exciton_reference.ExcitonModel(
        'c0', 'coulomb', d_nm=0.0, kappa=4.5, r_star_nm=0.0, mu=0.25
    )
    m_rk0 = exciton_reference.ExcitonModel(
        'rk0', 'rk', d_nm=0.0, kappa=4.5, r_star_nm=0.0, mu=0.25
    )
    m_intra0 = exciton_reference.ExcitonModel(
        'in0',
        'two_sheet_intra',
        d_nm=0.65,
        kappa=4.5,
        r_star_nm=0.0,
        r_star_other_nm=0.0,
        mu=0.25,
    )
    v_coul0 = exciton_reference.potential_ev(r_grid, m_coul0)
    np.testing.assert_allclose(
        exciton_reference.potential_ev(r_grid, m_rk0), v_coul0, rtol=1e-13
    )
    np.testing.assert_allclose(
        exciton_reference.potential_ev(r_grid, m_intra0), v_coul0, rtol=1e-13
    )

    m_coul_d = exciton_reference.ExcitonModel(
        'cd', 'coulomb', d_nm=0.65, kappa=4.5, r_star_nm=0.0, mu=0.25
    )
    m_inter0 = exciton_reference.ExcitonModel(
        'it0',
        'two_sheet_inter',
        d_nm=0.65,
        kappa=4.5,
        r_star_nm=0.0,
        r_star_other_nm=0.0,
        mu=0.25,
    )
    np.testing.assert_allclose(
        exciton_reference.potential_ev(r_grid, m_inter0),
        exciton_reference.potential_ev(r_grid, m_coul_d),
        rtol=1e-13,
    )

  def test_fit_stripped_1s_gaussians_accuracy(self):
    """Verifies stripped 1s Gaussian mixture fits across all exciton kernels."""
    cases_by_name = {m.name: m for m in exciton_reference.standard_cases()}
    rk_specs = [
        (cases_by_name['monolayer'], 'rytova_keldysh'),
        (cases_by_name['two_sheet_intra'], 'rytova_keldysh'),
        (cases_by_name['two_sheet_inter'], 'rytova_keldysh'),
        (cases_by_name['monolayer'], 'none'),
    ]
    for model, jtype in rk_specs:
      fit = exciton_reference.fit_stripped_1s_gaussians(
          model, jastrow_type=jtype, n_gaussians=8, step_nm=0.002
      )
      self.assertLen(fit['weights'], 8)
      self.assertLen(fit['inv_2sigma2'], 8)
      np.testing.assert_allclose(sum(fit['weights']), 1.0, atol=1e-12)
      self.assertTrue(
          all(a > 0.0 and math.isfinite(a) for a in fit['inv_2sigma2'])
      )
      self.assertLess(
          fit['fit_max_rel_err'],
          1e-2,
          f'Poor stripped 1s fit for {model.name} ({jtype}): '
          f'fit_max_rel_err={fit["fit_max_rel_err"]:.3e}',
      )

    # For bare 2D Coulomb (2D Kato cusp with fixed alpha=1 Bohr bilayer Jastrow),
    # stripping cuts the Gaussian-mixture fit error by >2x relative to unstripped.
    fit_c_bilayer = exciton_reference.fit_stripped_1s_gaussians(
        cases_by_name['coulomb_2d'],
        jastrow_type='bilayer',
        n_gaussians=8,
        step_nm=0.002,
    )
    fit_c_none = exciton_reference.fit_stripped_1s_gaussians(
        cases_by_name['coulomb_2d'],
        jastrow_type='none',
        n_gaussians=8,
        step_nm=0.002,
    )
    np.testing.assert_allclose(sum(fit_c_bilayer['weights']), 1.0, atol=1e-12)
    self.assertTrue(all(a > 0.0 for a in fit_c_bilayer['inv_2sigma2']))
    self.assertLess(fit_c_bilayer['fit_max_rel_err'], 4e-2)
    self.assertLess(
        fit_c_bilayer['fit_max_rel_err'], 0.6 * fit_c_none['fit_max_rel_err']
    )


# ---------------------------------------------------------------------------
# 2. RytovaKeldyshEwaldTest
# ---------------------------------------------------------------------------


class RytovaKeldyshEwaldTest(absltest.TestCase):
  """Tests for isolated & 2D-periodic Rytova-Keldysh / two-sheet Ewald sums."""

  def test_isolated_rk_potential_jax_accuracy_and_grad(self):
    """Checks rytova_keldysh_potential_jax vs SciPy (<1e-10) and NaN-free grad."""
    with _enable_x64():
      kappa = 4.5
      r0 = 18.89726125  # 1.0 nm in Bohr
      xs = np.concatenate([
          np.geomspace(1e-5, 3.9, 25),
          np.linspace(4.0, 12.0, 25),
          np.geomspace(12.1, 1e3, 25),
      ])
      rs = xs * r0
      got = np.asarray(
          moire_ewald.rytova_keldysh_potential_jax(
              jnp.asarray(rs, dtype=jnp.float64), kappa, r0
          )
      )
      # Reference: SciPy struve - y0 for x <= 80, asymptotic series for large x.
      ref = moire_ewald._rk_exact_val_np(rs, kappa, r0)
      # Also explicitly check direct SciPy struve - y0 on x <= 80.
      mask_sp = xs <= 80.0
      ref_sp = (
          0.5
          * np.pi
          * (scipy_special.struve(0, xs[mask_sp]) - scipy_special.y0(xs[mask_sp]))
          / (kappa * r0)
      )
      np.testing.assert_allclose(got[mask_sp], ref_sp, rtol=1e-10)
      np.testing.assert_allclose(got, ref, rtol=1e-10)

      # Zero-screening limit reduces to bare screened Coulomb 1 / (kappa * r).
      got_coul = np.asarray(
          moire_ewald.rytova_keldysh_potential_jax(
              jnp.asarray([1.0, 5.0, 20.0], dtype=jnp.float64), kappa, 0.0
          )
      )
      np.testing.assert_allclose(
          got_coul, 1.0 / (kappa * np.array([1.0, 5.0, 20.0])), rtol=1e-14
      )

      # NaN-free jax.grad at r = 0, 1e-8, r0 + finite-difference agreement.
      grad_fn = jax.grad(
          lambda r_val: moire_ewald.rytova_keldysh_potential_jax(
              r_val, kappa, r0
          )
      )
      for r_test in (0.0, 1e-8, r0):
        g_val = float(grad_fn(jnp.asarray(r_test, dtype=jnp.float64)))
        self.assertTrue(math.isfinite(g_val), f'Non-finite grad at r={r_test}')

      for r_fd in (0.5 * r0, r0, 5.0 * r0):
        h = 1e-6 * r_fd
        g_ad = float(grad_fn(jnp.asarray(r_fd, dtype=jnp.float64)))
        vp = float(
            moire_ewald.rytova_keldysh_potential_jax(
                jnp.asarray(r_fd + h, dtype=jnp.float64), kappa, r0
            )
        )
        vm = float(
            moire_ewald.rytova_keldysh_potential_jax(
                jnp.asarray(r_fd - h, dtype=jnp.float64), kappa, r0
            )
        )
        np.testing.assert_allclose(g_ad, (vp - vm) / (2.0 * h), rtol=1e-7)

  def test_rc_invariance_monolayer_and_two_sheet_3species(self):
    """Checks RytovaKeldyshEwaldSum invariance to rc_fraction to < 1e-9 Ha."""
    with _enable_x64():
      lat_sq = np.array([[80.0, 0.0], [0.0, 80.0]], dtype=np.float64)
      lat_tri = moire_geometry.triangular_lattice(90.0)
      kappa = 4.5
      r0 = 18.897
      r0_other = 12.5
      d = 12.28  # ~0.65 nm in Bohr
      rng = np.random.default_rng(101)

      configs = [
          (
              'monolayer_1e1h',
              lat_sq,
              (1, 1),
              dict(
                  interlayer_distance=0.0,
                  dielectric_constant=kappa,
                  screening_length=r0,
                  include_capacitor=False,
              ),
          ),
          (
              'monolayer_2e2h',
              lat_sq,
              (2, 2),
              dict(
                  interlayer_distance=0.0,
                  dielectric_constant=kappa,
                  screening_length=r0,
                  include_capacitor=False,
              ),
          ),
          (
              'charged_2e1h',
              lat_sq,
              (2, 1),
              dict(
                  interlayer_distance=0.0,
                  dielectric_constant=kappa,
                  screening_length=r0,
                  include_capacitor=False,
              ),
          ),
          (
              'madelung_1e0h',
              lat_tri,
              (1, 0),
              dict(
                  interlayer_distance=0.0,
                  dielectric_constant=kappa,
                  screening_length=r0,
                  include_capacitor=False,
              ),
          ),
          (
              'two_sheet_3species_asym',
              lat_tri,
              (2, 1, 1),
              dict(
                  interlayer_distance=d,
                  dielectric_constant=kappa,
                  screening_lengths=(r0, r0_other),
                  block_charges=(-1.0, 1.0, 1.0),
                  block_layers=(0, 1, 0),
                  include_capacitor=True,
              ),
          ),
      ]

      for label, lat, nspins, kwargs in configs:
        n_tot = sum(nspins)
        frac = rng.uniform(0.05, 0.95, size=(n_tot, 2))
        pos = jnp.asarray((frac @ lat.T).reshape(-1), dtype=jnp.float64)

        energies = []
        for rc_frac in (0.25, 0.35, 0.45):
          ew = moire_ewald.RytovaKeldyshEwaldSum(
              lattice=lat,
              nspins=nspins,
              ewald_gmax=28,
              rc_fraction=rc_frac,
              **kwargs,
          )
          energies.append(float(ew.energy(pos)))

        spread = max(energies) - min(energies)
        self.assertLess(
            spread,
            1e-9,
            f'{label}: rc_fraction spread={spread:.3e} Ha, energies={energies}',
        )

      # Single-particle Madelung energy must be strictly translation-invariant.
      ew_mad = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat_tri,
          nspins=(1, 0),
          interlayer_distance=0.0,
          dielectric_constant=kappa,
          screening_length=r0,
          ewald_gmax=24,
          rc_fraction=0.45,
          include_capacitor=False,
      )
      e_a = float(ew_mad.energy(jnp.array([1.2, 3.4], dtype=jnp.float64)))
      e_b = float(ew_mad.energy(jnp.array([47.1, 22.9], dtype=jnp.float64)))
      self.assertLess(abs(e_a - e_b), 1e-13)

  def test_large_box_convergence_to_isolated_kernels(self):
    """Checks L=500 Bohr periodic Ewald vs isolated RK and two-sheet Hankel."""
    with _enable_x64():
      L = 500.0
      lat = np.array([[L, 0.0], [0.0, L]], dtype=np.float64)
      kappa = 4.5
      r_star_0_nm = 4.5
      r_star_1_nm = 3.2
      r0_0 = (r_star_0_nm / kappa) * NM_TO_BOHR
      r0_1 = (r_star_1_nm / kappa) * NM_TO_BOHR
      d_nm = 0.65
      d_bohr = d_nm * NM_TO_BOHR
      r_sep = 15.0
      r_sep_nm = r_sep * BOHR_TO_NM
      pos = jnp.array([100.0, 100.0, 100.0 + r_sep, 100.0], dtype=jnp.float64)

      # 1. Monolayer RK
      ew_mono = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat,
          nspins=(1, 1),
          interlayer_distance=0.0,
          dielectric_constant=kappa,
          screening_length=r0_0,
          ewald_gmax=24,
          include_capacitor=False,
      )
      v_iso_mono = (
          exciton_reference.potential_ev(
              r_sep_nm,
              exciton_reference.ExcitonModel(
                  'm', 'rk', d_nm=0.0, kappa=kappa, r_star_nm=r_star_0_nm
              ),
          )
          / HA_TO_EV
      )
      self.assertLess(abs(float(ew_mono.energy(pos)) - v_iso_mono), 5e-6)

      # 2. Asymmetric two-sheet intralayer (both particles on sheet 0)
      ew_intra = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat,
          nspins=(1, 1),
          interlayer_distance=d_bohr,
          dielectric_constant=kappa,
          screening_lengths=(r0_0, r0_1),
          block_charges=(-1.0, 1.0),
          block_layers=(0, 0),
          ewald_gmax=24,
          include_capacitor=False,
      )
      v_iso_intra = (
          exciton_reference.potential_ev(
              r_sep_nm,
              exciton_reference.ExcitonModel(
                  'ti',
                  'two_sheet_intra',
                  d_nm=d_nm,
                  kappa=kappa,
                  r_star_nm=r_star_0_nm,
                  r_star_other_nm=r_star_1_nm,
              ),
          )
          / HA_TO_EV
      )
      self.assertLess(abs(float(ew_intra.energy(pos)) - v_iso_intra), 5e-6)

      # 3. Asymmetric two-sheet interlayer (sheet 0 and sheet 1):
      # include_capacitor=True is the exact physical isolated-dipole large-box limit.
      ew_inter = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat,
          nspins=(1, 1),
          interlayer_distance=d_bohr,
          dielectric_constant=kappa,
          screening_lengths=(r0_0, r0_1),
          block_charges=(-1.0, 1.0),
          block_layers=(0, 1),
          ewald_gmax=24,
          include_capacitor=True,
      )
      v_iso_inter = (
          exciton_reference.potential_ev(
              r_sep_nm,
              exciton_reference.ExcitonModel(
                  'tx',
                  'two_sheet_inter',
                  d_nm=d_nm,
                  kappa=kappa,
                  r_star_nm=r_star_0_nm,
                  r_star_other_nm=r_star_1_nm,
              ),
          )
          / HA_TO_EV
      )
      self.assertLess(abs(float(ew_inter.energy(pos)) - v_iso_inter), 5e-6)

  def test_exact_capacitor_shift_and_zero_screening_fallback(self):
    """Checks 2*pi*d*N^2/(kappa*A) capacitor shift and r_0=0 fallback (<1e-12 Ha)."""
    with _enable_x64():
      lat = moire_geometry.triangular_lattice(100.0)
      area = moire_geometry.cell_area(lat)
      kappa = 4.5
      d = 12.28
      rng = np.random.default_rng(202)

      # 3-species mixed probe: (N+1, N, 1) with N=2 -> net charge -N on sheet 0, +N on sheet 1.
      n_inter = 2
      nspins = (n_inter + 1, n_inter, 1)
      pos = jnp.asarray(
          (rng.uniform(0.05, 0.95, size=(sum(nspins), 2)) @ lat.T).reshape(-1),
          dtype=jnp.float64,
      )
      ew_cap = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat,
          nspins=nspins,
          interlayer_distance=d,
          dielectric_constant=kappa,
          screening_lengths=(18.9, 15.0),
          block_charges=(-1.0, 1.0, 1.0),
          block_layers=(0, 1, 0),
          ewald_gmax=20,
          include_capacitor=True,
      )
      ew_nocap = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat,
          nspins=nspins,
          interlayer_distance=d,
          dielectric_constant=kappa,
          screening_lengths=(18.9, 15.0),
          block_charges=(-1.0, 1.0, 1.0),
          block_layers=(0, 1, 0),
          ewald_gmax=20,
          include_capacitor=False,
      )
      expected_cap = 2.0 * np.pi * d * (n_inter**2) / (kappa * area)
      np.testing.assert_allclose(
          float(ew_cap.energy(pos)) - float(ew_nocap.energy(pos)),
          expected_cap,
          rtol=1e-12,
          atol=1e-14,
      )

      # Zero-screening fallback matches BilayerEwaldSum to < 1e-12 Ha.
      for d_val, nsp, bq, bl in [
          (0.0, (2, 2), None, None),
          (d, (2, 2), None, None),
          (d, (3, 2, 1), (-1.0, 1.0, 1.0), (0, 1, 0)),
      ]:
        p = jnp.asarray(
            (rng.uniform(0.05, 0.95, size=(sum(nsp), 2)) @ lat.T).reshape(-1),
            dtype=jnp.float64,
        )
        rk_zero = moire_ewald.RytovaKeldyshEwaldSum(
            lattice=lat,
            nspins=nsp,
            interlayer_distance=d_val,
            dielectric_constant=kappa,
            screening_lengths=(0.0, 0.0),
            ewald_gmax=40,
            include_capacitor=(d_val > 0.0),
            block_charges=bq,
            block_layers=bl,
        )
        coul = moire_ewald.BilayerEwaldSum(
            lattice=lat,
            nspins=nsp,
            interlayer_distance=d_val,
            dielectric_constant=kappa,
            ewald_gmax=40,
            include_capacitor=(d_val > 0.0),
            block_charges=bq,
            block_layers=bl,
        )
        self.assertLess(
            abs(float(rk_zero.energy(p)) - float(coul.energy(p))), 1e-12
        )

  def test_bilayer_ewald_block_mode_parity_and_legacy_guards(self):
    """Checks BilayerEwaldSum block-mode parity (<1e-13 Ha) and >2-block ValueError."""
    with _enable_x64():
      lat = moire_geometry.triangular_lattice(85.0)
      rng = np.random.default_rng(303)
      for nspins in ((2, 2), (2, 1, 2, 1)):
        pos = jnp.asarray(
            (rng.uniform(0.05, 0.95, size=(sum(nspins), 2)) @ lat.T).reshape(-1),
            dtype=jnp.float64,
        )
        for d_val, layers in ((0.0, (0, 0)), (15.0, (0, 1))):
          ew_legacy = moire_ewald.BilayerEwaldSum(
              lattice=lat,
              nspins=nspins,
              interlayer_distance=d_val,
              dielectric_constant=4.5,
              ewald_gmax=40,
              include_capacitor=(d_val > 0.0),
          )
          ew_block = moire_ewald.BilayerEwaldSum(
              lattice=lat,
              nspins=nspins,
              interlayer_distance=d_val,
              dielectric_constant=4.5,
              ewald_gmax=40,
              include_capacitor=(d_val > 0.0),
              block_charges=(-1.0, 1.0),
              block_layers=layers,
          )
          self.assertLess(
              abs(float(ew_legacy.energy(pos)) - float(ew_block.energy(pos))),
              1e-13,
          )

      # Legacy >2-block negative ValueError guards preserved.
      with self.assertRaises(ValueError):
        moire_ewald.BilayerEwaldSum(
            lattice=lat,
            nspins=(1, 1, 1, 1, 1, 1),
            interlayer_distance=0.0,
            same_charge_valleys=False,
        )
      with self.assertRaises(ValueError):
        moire_ewald.BilayerEwaldSum(
            lattice=lat,
            nspins=(1, 1, 1, 1, 1, 1),
            interlayer_distance=10.0,
            same_charge_valleys=True,
        )


# ---------------------------------------------------------------------------
# 3. FeatureLayerAndRKJastrowTest
# ---------------------------------------------------------------------------


class FeatureLayerAndRKJastrowTest(absltest.TestCase):
  """Tests for smooth coplanar PBC features and exact 2D RK logarithmic Jastrow."""

  def test_pbc_feature_layer_smooth_coplanar_and_channel_layers(self):
    """Checks r_ee(0)=0, grad(0)=0, finite Hessian, interlayer untouched, 3/6-ch & parity."""
    with _enable_x64():
      lat = np.array([[60.0, 0.0], [0.0, 60.0]], dtype=np.float64)
      d = 12.0
      scale = 20.0
      smooth = 1.0
      atoms = jnp.zeros((1, 2), dtype=jnp.float64)

      # 3-channel mixed probe (2, 1, 1) on layers (0, 1, 0):
      # particle 0,1 on sheet 0; particle 2 on sheet 1; particle 3 on sheet 0.
      nspins_3 = (2, 1, 1)
      fl_smooth = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins_3,
          ndim=2,
          lattice=lat,
          primitive_lattice=lat,
          include_r_ae=False,
          interlayer_distance=d,
          distance_scale=scale,
          channel_layers=(0, 1, 0),
          smooth_coplanar_r_ee=smooth,
      )
      fl_unsmooth = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins_3,
          ndim=2,
          lattice=lat,
          primitive_lattice=lat,
          include_r_ae=False,
          interlayer_distance=d,
          distance_scale=scale,
          channel_layers=(0, 1, 0),
          smooth_coplanar_r_ee=0.0,
      )

      def _eval_r_ee(fl, pos_flat):
        ae, ee, r_ae, r_ee = networks.construct_input_features(
            pos_flat, atoms, ndim=2
        )
        _, ee_feat = fl.apply(ae, r_ae, ee, r_ee)
        return ee_feat[..., 0]

      # Place particle 0 (sheet 0), particle 2 (sheet 1), and particle 3 (sheet 0)
      # at exact same 2D point (10, 10); particle 1 at (25, 18).
      pos_coinc = jnp.array(
          [10.0, 10.0, 25.0, 18.0, 10.0, 10.0, 10.0, 10.0], dtype=jnp.float64
      )
      r_ee_s = _eval_r_ee(fl_smooth, pos_coinc)
      r_ee_u = _eval_r_ee(fl_unsmooth, pos_coinc)

      # Coplanar coincident pair (0, 3): r_ee(0) == 0 exactly!
      self.assertAlmostEqual(float(r_ee_s[0, 3]), 0.0, places=15)
      # Interlayer coincident pair (0, 2) and non-coincident (1, 2): untouched!
      np.testing.assert_allclose(float(r_ee_s[0, 2]), d / scale, rtol=1e-14)
      np.testing.assert_allclose(float(r_ee_s[0, 2]), float(r_ee_u[0, 2]), rtol=1e-15)
      np.testing.assert_allclose(float(r_ee_s[1, 2]), float(r_ee_u[1, 2]), rtol=1e-15)
      np.testing.assert_allclose(float(r_ee_s[2, 3]), float(r_ee_u[2, 3]), rtol=1e-15)

      # Gradient & Hessian of coplanar r_ee[0, 3] at exact coincidence r=0.
      def r_03_of_disp(delta):
        p = pos_coinc.at[6:8].set(pos_coinc[0:2] + delta)
        return _eval_r_ee(fl_smooth, p)[0, 3]

      zero_disp = jnp.zeros((2,), dtype=jnp.float64)
      g0 = jax.grad(r_03_of_disp)(zero_disp)
      h0 = jax.hessian(r_03_of_disp)(zero_disp)
      np.testing.assert_allclose(np.asarray(g0), 0.0, atol=1e-15)
      self.assertTrue(np.all(np.isfinite(h0)))
      # Analytic curvature at r=0: d^2/dx^2 [sqrt((x/scale)^2 + eps^2) - eps] = 1/(scale^2 * eps) = 1/(scale * smooth).
      expected_curv = 1.0 / (scale * smooth)
      np.testing.assert_allclose(
          np.asarray(h0), expected_curv * np.eye(2), rtol=1e-12
      )

      # 6-channel channel_layers: explicit length-6 vs block-compressed length-3 match identically.
      nspins_6 = (1, 1, 1, 1, 1, 0)
      fl_6_exp = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins_6,
          ndim=2,
          lattice=lat,
          include_r_ae=False,
          interlayer_distance=d,
          distance_scale=scale,
          channel_layers=(0, 0, 1, 1, 0, 0),
          smooth_coplanar_r_ee=smooth,
      )
      fl_6_blk = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins_6,
          ndim=2,
          lattice=lat,
          include_r_ae=False,
          interlayer_distance=d,
          distance_scale=scale,
          channel_layers=(0, 1, 0),
          smooth_coplanar_r_ee=smooth,
      )
      pos6 = _sample_lattice_positions(jax.random.PRNGKey(11), 5, lat, dtype=jnp.float64)
      np.testing.assert_allclose(
          _eval_r_ee(fl_6_exp, pos6), _eval_r_ee(fl_6_blk, pos6), rtol=0.0, atol=0.0
      )

      # Legacy bit-for-bit parity (2-ch with smooth=0, channel_layers=None vs channel_layers=(0,1)).
      fl_leg = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=(2, 2),
          ndim=2,
          lattice=lat,
          include_r_ae=False,
          interlayer_distance=d,
          distance_scale=scale,
      )
      fl_cl = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=(2, 2),
          ndim=2,
          lattice=lat,
          include_r_ae=False,
          interlayer_distance=d,
          distance_scale=scale,
          channel_layers=(0, 1),
          smooth_coplanar_r_ee=0.0,
      )
      pos4 = _sample_lattice_positions(jax.random.PRNGKey(12), 4, lat, dtype=jnp.float64)
      np.testing.assert_array_equal(_eval_r_ee(fl_leg, pos4), _eval_r_ee(fl_cl, pos4))

      # Guard: 3-ch with interlayer_distance > 0 and no channel_layers raises ValueError.
      with self.assertRaises(ValueError):
        pbc_feature_layer.make_pbc_feature_layer(
            natoms=1, nspins=(2, 1, 1), ndim=2, lattice=lat, interlayer_distance=d
        )

  def test_rk_jastrow_exact_log_cancellation_obc_and_pbc(self):
    """Checks exact 2D ln(r) cancellation in E_L (OBC & PBC, m=0 and m=1) to < 1e-5 Ha."""
    with _enable_x64():
      kappa = 4.5
      r0 = 18.89726125  # 1 nm in Bohr
      lat = np.array([[180.0, 0.0], [0.0, 180.0]], dtype=np.float64)
      b_val = 2.0e-4  # non-zero quadratic coefficient to verify b term too

      cases = [
          # (name, nspins, masses, charges, m_angular)
          ('eh_m0', (1, 1), (0.4, 0.6), (-1.0, 1.0), 0),
          ('ee_opp_m0', (1, 1), (0.5, 0.5), (-1.0, -1.0), 0),
          ('ee_same_m1', (2, 0), (0.5, 0.5), (-1.0, 1.0), 1),
      ]
      for periodic in (False, True):
        for name, nspins, masses, charges, m_ang in cases:
          j_init, j_apply = jastrows.make_rytova_keldysh_jastrow(
              lattice=(lat if periodic else None),
              ndim=2,
              masses=masses,
              charges=charges,
              layers=(0, 0),
              dielectric_constant=kappa,
              screening_length=r0,
              reg_eps_fraction=1e-7,
          )
          j_params = j_init()
          j_params = dict(j_params, b=jnp.full_like(j_params['b'], b_val))

          m1 = masses[0]
          m2 = masses[0] if m_ang == 1 else masses[1]
          s1 = charges[0]
          s2 = charges[0] if m_ang == 1 else charges[1]
          mu = m1 * m2 / (m1 + m2)
          c_log = (
              -(mu * s1 * s2) / (4.0 * kappa * r0)
              if m_ang == 1
              else -(mu * s1 * s2) / (2.0 * kappa * r0)
          )

          if periodic:
            ew = moire_ewald.RytovaKeldyshEwaldSum(
                lattice=lat,
                nspins=nspins,
                interlayer_distance=0.0,
                dielectric_constant=kappa,
                screening_length=r0,
                ewald_gmax=28,
                rc_fraction=0.45,
                include_capacitor=False,
                block_charges=charges,
                block_layers=(0, 0),
            )
            # Compute smooth finite periodic offset lim_{r->0}[V_Ewald(r) - s1*s2*V_RK(r)].
            r_ref = 1e-4 * r0
            pos_ref = jnp.array([20.0, 20.0, 20.0 + r_ref, 20.0], dtype=jnp.float64)
            v_pbc_offset = float(ew.energy(pos_ref)) - (s1 * s2) * float(
                moire_ewald.rytova_keldysh_potential_jax(
                    jnp.asarray(r_ref, dtype=jnp.float64), kappa, r0
                )
            )
            pot_fn = ew.energy
          else:
            v_pbc_offset = 0.0

            def pot_fn(p, _s1s2=s1 * s2):
              r = jnp.linalg.norm(p[0:2] - p[2:4])
              return _s1s2 * moire_ewald.rytova_keldysh_potential_jax(r, kappa, r0)

          # Exact analytic E_L(0^+):
          # m=0: -2*(c + b)/mu + (s1*s2)/(kappa*r0)*(ln 2 - gamma_E) + v_pbc_offset
          # m=1: -(3*c + 4*b)/mu + (s1*s2)/(kappa*r0)*(ln 2 - gamma_E) + v_pbc_offset
          if m_ang == 0:
            exact_el0 = (
                -2.0 * (c_log + b_val) / mu
                + (s1 * s2) / (kappa * r0) * (math.log(2.0) - EULER_GAMMA)
                + v_pbc_offset
            )
          else:
            exact_el0 = (
                -(3.0 * c_log + 4.0 * b_val) / mu
                + (s1 * s2) / (kappa * r0) * (math.log(2.0) - EULER_GAMMA)
                + v_pbc_offset
            )

          def _log_psi(pos, _m_ang=m_ang, _jp=j_params, _nsp=nspins, _ja=j_apply):
            coords = jnp.reshape(pos, (2, 2))
            ee = coords[:, None, :] - coords[None, :, :]
            u = _ja(ee, _jp, _nsp)
            if _m_ang == 1:
              # Exact m=1 antisymmetric nodal factor phi_0 = x1 - x2 (harmonic).
              dx = coords[0, 0] - coords[1, 0]
              return jnp.log(jnp.abs(dx)) + u
            return u

          inv_m = jnp.array([1.0 / m1, 1.0 / m1, 1.0 / m2, 1.0 / m2], dtype=jnp.float64)
          grad_fn = jax.grad(_log_psi)
          hess_fn = jax.hessian(_log_psi)

          # Check across two decades of small separation r/r0 in {1e-4, 1e-5}.
          for r_frac in (1e-4, 1e-5):
            r = r_frac * r0
            pos = jnp.array([20.0 + r, 20.0, 20.0, 20.0], dtype=jnp.float64)
            g = grad_fn(pos)
            h_diag = jnp.diag(hess_fn(pos))
            t_loc = -0.5 * float(jnp.sum(inv_m * (h_diag + g**2)))
            v_loc = float(pot_fn(pos))
            e_loc = t_loc + v_loc
            self.assertLess(
                abs(e_loc - exact_el0),
                1e-5,
                f'{name} (periodic={periodic}, r/r0={r_frac}): '
                f'E_L={e_loc:.8f} vs exact E_L(0+)={exact_el0:.8f}',
            )

  def test_rk_jastrow_zero_nan_intersheet_and_toggle(self):
    """Checks NaN-free r=0, inter-sheet c_ab=0, and include_eh_coalescence=False."""
    with _enable_x64():
      lat = np.array([[80.0, 0.0], [0.0, 80.0]], dtype=np.float64)
      j_init, j_apply = jastrows.make_rytova_keldysh_jastrow(
          lattice=lat,
          ndim=2,
          masses=(0.5, 0.5),
          charges=(-1.0, 1.0),
          layers=(0, 0),
          dielectric_constant=4.5,
          screening_length=18.9,
      )
      jp = j_init()

      def f_pos(pos):
        coords = jnp.reshape(pos, (2, 2))
        ee = coords[:, None, :] - coords[None, :, :]
        return j_apply(ee, jp, (1, 1))

      pos_zero = jnp.array([15.0, 22.0, 15.0, 22.0], dtype=jnp.float64)
      val = float(f_pos(pos_zero))
      g = jax.grad(f_pos)(pos_zero)
      h = jax.hessian(f_pos)(pos_zero)
      fl_out = folx.forward_laplacian(f_pos)(pos_zero)
      self.assertTrue(math.isfinite(val))
      self.assertTrue(np.all(np.isfinite(g)))
      self.assertTrue(np.all(np.isfinite(h)))
      self.assertTrue(math.isfinite(float(fl_out.laplacian)))

      # Inter-sheet c_ab = 0: zero at b=0, non-zero when b[0, 1] != 0.
      j_init_inter, j_apply_inter = jastrows.make_rytova_keldysh_jastrow(
          lattice=lat,
          ndim=2,
          masses=(0.5, 0.5),
          charges=(-1.0, 1.0),
          layers=(0, 1),
          dielectric_constant=4.5,
          screening_lengths=(18.9, 15.0),
      )
      jp_inter = j_init_inter()
      coords_sep = jnp.array([[10.0, 10.0], [15.0, 12.0]], dtype=jnp.float64)
      ee_sep = coords_sep[:, None, :] - coords_sep[None, :, :]
      self.assertAlmostEqual(
          float(j_apply_inter(ee_sep, jp_inter, (1, 1))), 0.0, places=15
      )
      jp_inter_b = dict(jp_inter, b=jp_inter['b'].at[0, 1].set(0.02))
      self.assertNotAlmostEqual(
          float(j_apply_inter(ee_sep, jp_inter_b, (1, 1))), 0.0, places=6
      )

      # include_eh_coalescence=False disables e-h log term while keeping e-e.
      j_init_noeh, j_apply_noeh = jastrows.make_rytova_keldysh_jastrow(
          lattice=lat,
          ndim=2,
          masses=(0.5, 0.5),
          charges=(-1.0, 1.0),
          layers=(0, 0),
          dielectric_constant=4.5,
          screening_length=18.9,
          include_eh_coalescence=False,
      )
      jp_noeh = j_init_noeh()
      self.assertAlmostEqual(
          float(j_apply_noeh(ee_sep, jp_noeh, (1, 1))), 0.0, places=15
      )
      coords_3 = jnp.array(
          [[10.0, 10.0], [14.0, 11.0], [12.0, 15.0]], dtype=jnp.float64
      )
      ee_3 = coords_3[:, None, :] - coords_3[None, :, :]
      self.assertNotAlmostEqual(
          float(j_apply_noeh(ee_3, jp_noeh, (2, 1))), 0.0, places=6
      )

  def test_folx_vs_hessian_parity_at_simultaneous_coincidence_6ch(self):
    """Checks folx vs jax.hessian kinetic parity at simultaneous r_e = r_h in 6-ch."""
    with _enable_x64():
      sim_lat = moire_geometry.supercell_lattice(
          moire_geometry.triangular_lattice(120.0), np.diag((2, 2))
      )
      nspins = (1, 1, 1, 1, 1, 0)
      d_bohr = 0.65 * NM_TO_BOHR
      r0 = 1.0 * NM_TO_BOHR
      gauss = {'weights': (0.6, 0.4), 'inv_2sigma2': (1e-3, 2e-4)}
      net, atoms, charges = _build_agp_net(
          nspins,
          sim_lattice=sim_lat,
          d_bohr=d_bohr,
          channel_layers=(0, 0, 1, 1, 0, 0),
          smooth_coplanar_r_ee=0.05 * r0,
          distance_scale=120.0,
          determinants=1,
          hidden_dims=((8, 4),),
          agp=True,
          agp_pairing='eh',
          agp_geminal_residual={
              'pair_gaussians': {'default': gauss},
              'neural_init_scale': 0.2,
          },
          jastrow=jastrows.JastrowType.RYTOVA_KELDYSH,
          jastrow_kwargs={
              'masses': (0.5, 0.45, 0.55),
              'charges': (-1.0, 1.0, 1.0),
              'layers': (0, 1, 0),
              'dielectric_constant': 4.5,
              'screening_lengths': (r0, 0.8 * r0),
              'include_eh_coalescence': True,
          },
      )
      params = net.init(jax.random.PRNGKey(42))
      pos = _sample_lattice_positions(
          jax.random.PRNGKey(43), sum(nspins), sim_lat, dtype=jnp.float64
      )
      # Simultaneous coincidence: e_up (0), h_inter_up (2), and h_intra_up (4)
      # all at the exact same 2D point!
      pos = pos.at[4:6].set(pos[0:2]).at[8:10].set(pos[0:2])
      spins = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=jnp.float64)
      data = networks.FermiNetData(
          positions=pos, spins=spins, atoms=atoms, charges=charges
      )

      masses = (0.5, 0.45, 0.55)
      ke_folx = jax.jit(
          moire_hamiltonian.local_kinetic_energy(
              net.apply, nspins=nspins, masses=masses, ndim=2, laplacian_method='folx'
          )
      )
      ke_def = jax.jit(
          moire_hamiltonian.local_kinetic_energy(
              net.apply, nspins=nspins, masses=masses, ndim=2, laplacian_method='default'
          )
      )
      ke_hess = jax.jit(
          lambda p, d: _direct_hessian_kinetic(net.apply, p, d, nspins, masses)
      )
      t_folx = float(ke_folx(params, data))
      t_def = float(ke_def(params, data))
      t_hess = float(ke_hess(params, data))

      self.assertTrue(math.isfinite(t_folx))
      self.assertTrue(math.isfinite(t_def))
      self.assertTrue(math.isfinite(t_hess))
      np.testing.assert_allclose(t_folx, t_hess, rtol=1e-9, atol=1e-11)
      np.testing.assert_allclose(t_def, t_hess, rtol=1e-9, atol=1e-11)


# ---------------------------------------------------------------------------
# 4. AGPResidualAndMixedProbeTest
# ---------------------------------------------------------------------------


class AGPResidualAndMixedProbeTest(parameterized.TestCase):
  """Tests for AGP 'eh'/custom blocks, 1s residual, no-double-counting & layout."""

  @parameterized.named_parameters(
      ('2ch_eh', (2, 2), 'eh', None, True),
      ('3ch_eh', (2, 1, 2), 'eh', None, True),
      ('4ch_eh_dense', (2, 1, 2, 1), 'eh', None, True),
      ('4ch_eh_block', (2, 1, 2, 1), 'eh', None, False),
      ('6ch_eh_dense', (2, 1, 2, 1, 1, 0), 'eh', None, True),
      ('6ch_eh_block', (2, 1, 2, 1, 1, 0), 'eh', None, False),
      ('custom_3ch_blocks', (2, 2, 1), 'eh', (((0,), (1, 2)),), True),
      ('custom_4ch_split', (2, 1, 2, 1), 'eh', (((0,), (2,)), ((1,), (3,))), True),
  )
  def test_agp_antisymmetry_and_pbc_invariance(
      self, nspins, agp_pairing, agp_blocks, full_det
  ):
    """Verifies exact fermionic antisymmetry and PBC invariance with 1s residual."""
    with _enable_x64():
      sim_lat = moire_geometry.triangular_lattice(90.0)
      gauss = {'weights': (0.65, 0.35), 'inv_2sigma2': (1.5e-3, 3.0e-4)}
      net, atoms, charges = _build_agp_net(
          nspins,
          sim_lattice=sim_lat,
          determinants=1,
          hidden_dims=((8, 4),),
          full_det=full_det,
          agp=True,
          agp_pairing=agp_pairing,
          agp_blocks=agp_blocks,
          agp_geminal_residual={
              'pair_gaussians': {'default': gauss},
              'neural_init_scale': 0.1,
              'trainable_amp': True,
              'trainable_widths': True,
          },
      )
      params = net.init(jax.random.PRNGKey(51))
      apply_jit = jax.jit(net.apply)
      n_tot = sum(nspins)
      pos = _sample_lattice_positions(
          jax.random.PRNGKey(52), n_tot, sim_lat, dtype=jnp.float64
      )
      spins = jnp.ones((n_tot,), dtype=jnp.float64)
      s0, la0 = apply_jit(params, pos, spins, atoms, charges)
      self.assertTrue(math.isfinite(float(la0)))

      # 1. Exact fermionic antisymmetry within every channel with >= 2 particles.
      offset = 0
      for cnt in nspins:
        if cnt >= 2:
          p_swap = jnp.reshape(pos, (n_tot, 2))
          p_swap = p_swap.at[offset].set(p_swap[offset + 1]).at[offset + 1].set(
              p_swap[offset]
          )
          s1, la1 = apply_jit(
              params, jnp.reshape(p_swap, (-1,)), spins, atoms, charges
          )
          np.testing.assert_allclose(float(s1), -float(s0), atol=1e-12)
          np.testing.assert_allclose(float(la1), float(la0), atol=1e-11)
        offset += cnt

      # 2. Exact PBC invariance when shifting a single particle by a_1 or a_2.
      for vec_idx in (0, 1):
        a_vec = jnp.asarray(sim_lat[:, vec_idx], dtype=jnp.float64)
        p_shift = jnp.reshape(pos, (n_tot, 2)).at[-1].add(a_vec)
        s_sh, la_sh = apply_jit(
            params, jnp.reshape(p_shift, (-1,)), spins, atoms, charges
        )
        np.testing.assert_allclose(float(s_sh), float(s0), atol=1e-12)
        np.testing.assert_allclose(float(la_sh), float(la0), atol=1e-11)

  def test_agp_blocks_validation_guards(self):
    """Verifies negative validation errors for malformed custom agp_blocks."""
    sim_lat = moire_geometry.triangular_lattice(90.0)
    for bad_blocks in (
        (((0,), (1,)),),  # omits populated channel 2
        (((0, 1), (1, 2)),),  # duplicate channel 1
        (((0,), (5,)),),  # out of range channel
    ):
      with self.assertRaises(ValueError):
        _build_agp_net(
            (2, 1, 1),
            sim_lattice=sim_lat,
            agp=True,
            agp_pairing='eh',
            agp_blocks=bad_blocks,
        )

  def test_zero_spurious_opposite_spin_nodes(self):
    """Checks opposite-spin coincidence produces finite non-zero amplitude (no node)."""
    with _enable_x64():
      sim_lat = np.array([[150.0, 0.0], [0.0, 150.0]], dtype=np.float64)
      gauss = {'weights': (0.5, 0.5), 'inv_2sigma2': (1e-3, 3e-4)}
      for nspins in ((1, 1, 1, 1), (1, 1, 1, 1, 1, 0)):
        net, atoms, charges = _build_agp_net(
            nspins,
            sim_lattice=sim_lat,
            determinants=4,
            hidden_dims=((12, 6),),
            full_det=True,
            agp=True,
            agp_pairing='eh',
            agp_geminal_residual={
                'pair_gaussians': {'default': gauss},
                'init_amp': 1.0,
                'offdiag_spin_amp': 0.15,
                'neural_init_scale': 0.0,
            },
        )
        params = net.init(jax.random.PRNGKey(61))
        n_tot = sum(nspins)
        pos = _sample_lattice_positions(
            jax.random.PRNGKey(62), n_tot, sim_lat, dtype=jnp.float64
        )
        # Coincide opposite-spin electrons (0 & 1) AND opposite-spin holes (2 & 3).
        p2 = jnp.reshape(pos, (n_tot, 2))
        p2 = p2.at[1].set(p2[0]).at[3].set(p2[2])
        spins = jnp.ones((n_tot,), dtype=jnp.float64)
        sign, logabs = net.apply(
            params, jnp.reshape(p2, (-1,)), spins, atoms, charges
        )
        self.assertTrue(math.isfinite(float(logabs)))
        self.assertNotEqual(float(sign), 0.0)
        self.assertGreater(float(logabs), -20.0)

  def test_agp_folx_vs_default_laplacian_parity_at_coincidence(self):
    """Checks folx vs default Laplacian parity at exact r_e = r_h for 3-ch AGP."""
    with _enable_x64():
      sim_lat = moire_geometry.triangular_lattice(120.0)
      d_bohr = 0.65 * NM_TO_BOHR
      r0 = 1.0 * NM_TO_BOHR
      gauss = {'weights': (0.6, 0.4), 'inv_2sigma2': (1e-3, 2e-4)}
      nspins = (2, 1, 1)
      net, atoms, charges = _build_agp_net(
          nspins,
          sim_lattice=sim_lat,
          d_bohr=d_bohr,
          channel_layers=(0, 1, 0),
          smooth_coplanar_r_ee=0.05 * r0,
          distance_scale=120.0,
          determinants=1,
          hidden_dims=((8, 4),),
          agp=True,
          agp_pairing='eh',
          agp_geminal_residual={
              'pair_gaussians': {'default': gauss},
              'neural_init_scale': 0.1,
          },
          jastrow=jastrows.JastrowType.RYTOVA_KELDYSH,
          jastrow_kwargs={
              'masses': (0.5, 0.45, 0.55),
              'charges': (-1.0, 1.0, 1.0),
              'layers': (0, 1, 0),
              'dielectric_constant': 4.5,
              'screening_lengths': (r0, 0.9 * r0),
          },
      )
      params = net.init(jax.random.PRNGKey(71))
      n_tot = sum(nspins)
      pos = _sample_lattice_positions(
          jax.random.PRNGKey(72), n_tot, sim_lat, dtype=jnp.float64
      )
      # Coincide first electron (idx 0) with last intralayer probe hole (idx -1).
      p2 = jnp.reshape(pos, (n_tot, 2))
      p2 = p2.at[-1].set(p2[0])
      data = networks.FermiNetData(
          positions=jnp.reshape(p2, (-1,)),
          spins=jnp.ones((n_tot,), dtype=jnp.float64),
          atoms=atoms,
          charges=charges,
      )
      masses = (0.5, 0.45, 0.55)
      t_folx = float(
          jax.jit(
              moire_hamiltonian.local_kinetic_energy(
                  net.apply, nspins=nspins, masses=masses, ndim=2, laplacian_method='folx'
              )
          )(params, data)
      )
      t_def = float(
          jax.jit(
              moire_hamiltonian.local_kinetic_energy(
                  net.apply, nspins=nspins, masses=masses, ndim=2, laplacian_method='default'
              )
          )(params, data)
      )
      self.assertTrue(math.isfinite(t_folx))
      np.testing.assert_allclose(t_folx, t_def, rtol=1e-9, atol=1e-11)

  def test_step0_no_double_counting_benchmark_rk_and_coulomb(self):
    """Quantitative step-0 VMC energy matches exact radial solver with zero double-counting."""
    # 1. rk_1e1h (L = 18 nm, neural_init_scale = 0.0, 2048 walkers) -> -180.0 meV (< 5 meV).
    # 2. coulomb_1e1h (L = 12 nm, neural_init_scale = 0.0, 2048 walkers) -> -671.9 meV (< 15 meV).
    specs = [
        ('rk_1e1h', 18.0, -180.0, 5.0, 5.0, 16),
        ('coulomb_1e1h', 12.0, -671.886, 15.0, None, 24),
    ]
    batch_size = 2048
    for preset, box_nm, target_mev, mean_tol_mev, se_tol_mev, ewald_gmax in specs:
      cfg = intralayer_exciton.build_preset_config(
          preset,
          box_length_nm=box_nm,
          hidden_dims=((8, 4),),
          determinants=2,
          rk_ewald_gmax=ewald_gmax,
          laplacian='default',
      )
      cfg.network.ferminet.agp_geminal_residual['neural_init_scale'] = 0.0
      if preset == 'coulomb_1e1h':
        cfg.system.make_local_energy_kwargs['ewald_gmax'] = ewald_gmax
      cfg = base_config.resolve(cfg)

      nspins = tuple(cfg.system.electrons)
      sim_lat = np.asarray(cfg.system.lattice, dtype=np.float64)
      atoms = jnp.zeros((1, 2), dtype=jnp.float32)
      charges = jnp.ones((1,), dtype=jnp.float32)

      fl = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1,
          nspins=nspins,
          ndim=2,
          **dict(cfg.network.make_feature_layer_kwargs),
      )
      kpoints = pbc_envelopes.make_kpoints(sim_lat, nspins, ndim=2)
      envelope = pbc_envelopes.make_multiwave_envelope(
          kpoints, **dict(cfg.network.make_envelope_kwargs)
      )
      net = networks.make_fermi_net(
          nspins,
          charges,
          ndim=2,
          lattice=sim_lat,
          determinants=cfg.network.determinants,
          envelope=envelope,
          feature_layer=fl,
          jastrow=cfg.network.jastrow,
          jastrow_kwargs=dict(cfg.network.jastrow_kwargs),
          bias_orbitals=cfg.network.bias_orbitals,
          full_det=cfg.network.full_det,
          **dict(cfg.network.ferminet),
      )
      params = net.init(jax.random.PRNGKey(801))

      logabs_fn = lambda p, x, s, a, c: net.apply(p, x, s, a, c)[1]
      batch_logabs = jax.vmap(logabs_fn, in_axes=(None, 0, 0, 0, 0))

      # Initialize walkers near bound pairs inside the cell and equilibrate via
      # exact multiscale MCMC so 2048 walkers sample |Psi_0|^2 cleanly.
      key = jax.random.PRNGKey(802)
      key, k_cm, k_rel = jax.random.split(key, 3)
      cm = jax.random.uniform(k_cm, (batch_size, 2), dtype=jnp.float32) @ jnp.asarray(
          sim_lat.T, dtype=jnp.float32
      )
      init_sep = (0.8 if preset == 'rk_1e1h' else 0.35) * NM_TO_BOHR
      rel = init_sep * jax.random.normal(k_rel, (batch_size, 2), dtype=jnp.float32)
      rec = 2.0 * np.pi * np.linalg.inv(sim_lat)
      pos0 = jnp.concatenate([cm + 0.5 * rel, cm - 0.5 * rel], axis=-1)
      pos0 = mcmc.map_to_simulation_cell(pos0, sim_lat, rec, ndim=2)
      spins_b = jnp.tile(jnp.array([[1.0, -1.0]], dtype=jnp.float32), (batch_size, 1))
      atoms_b = jnp.broadcast_to(atoms[None, :, :], (batch_size, 1, 2))
      charges_b = jnp.broadcast_to(charges[None, :], (batch_size, 1))
      data = networks.FermiNetData(
          positions=pos0, spins=spins_b, atoms=atoms_b, charges=charges_b
      )

      mcmc_step = jax.jit(
          mcmc.make_mcmc_step(
              batch_logabs,
              batch_size,
              steps=40,
              ndim=2,
              lattice=sim_lat,
              nspins=nspins,
              multiscale_pair_mcmc=True,
              rel_move_prob=cfg.mcmc.rel_move_prob,
              com_move_prob=cfg.mcmc.com_move_prob,
              unpaired_move_prob=cfg.mcmc.unpaired_move_prob,
              pair_select_radius=cfg.mcmc.pair_select_radius,
              particle_masses=cfg.mcmc.particle_masses,
              return_stats=False,
          )
      )
      width = mcmc.init_multiscale_pair_mcmc_width(
          cfg.mcmc.move_width,
          rel_move_width=cfg.mcmc.rel_move_width,
          com_move_width=cfg.mcmc.com_move_width,
          unpaired_move_width=cfg.mcmc.unpaired_move_width,
      )
      for _ in range(4):
        key, subkey = jax.random.split(key)
        data, _ = mcmc_step(params, data, subkey, width)

      le_fn = moire_hamiltonian.local_energy(
          f=net.apply,
          charges=charges,
          nspins=nspins,
          ndim=2,
          laplacian_method='default',
          **dict(cfg.system.make_local_energy_kwargs),
      )
      batch_le = jax.jit(
          jax.vmap(
              lambda d: le_fn(params, jax.random.PRNGKey(0), d)[0],
              in_axes=(
                  networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0),
              ),
          )
      )
      e_l_ha = np.asarray(batch_le(data), dtype=np.float64)
      self.assertTrue(np.all(np.isfinite(e_l_ha)))

      e_l_mev = e_l_ha * HA_TO_MEV
      mean_mev = float(np.mean(e_l_mev))
      se_mev = float(np.std(e_l_mev, ddof=1) / math.sqrt(batch_size))
      self.assertLess(
          abs(mean_mev - target_mev),
          mean_tol_mev,
          f'{preset} step-0 E={mean_mev:.2f} +/- {se_mev:.2f} meV vs '
          f'exact {target_mev:.2f} meV',
      )
      if se_tol_mev is not None:
        self.assertLess(
            se_mev,
            se_tol_mev,
            f'{preset} step-0 std_err={se_mev:.2f} meV exceeds {se_tol_mev} meV',
        )

  def test_agp_checkpoint_layout_json_roundtrip_and_legacy_omission(self):
    """Checks agp_checkpoint_layout JSON round-trip and legacy omission when disabled."""
    sim_lat = moire_geometry.triangular_lattice(100.0)
    # 1. Slater (agp=False) -> None.
    net_slater, _, _ = _build_agp_net((2, 2), sim_lattice=sim_lat, agp=False)
    self.assertIsNone(networks.agp_checkpoint_layout((2, 2), net_slater.options))

    # 2. Legacy AGP (agp_blocks=None, agp_geminal_residual=None) -> omits both new keys.
    net_leg, _, _ = _build_agp_net(
        (2, 2), sim_lattice=sim_lat, agp=True, agp_pairing='interlayer'
    )
    leg_layout = networks.agp_checkpoint_layout((2, 2), net_leg.options)
    self.assertIsNotNone(leg_layout)
    self.assertNotIn('agp_blocks', leg_layout)
    self.assertNotIn('agp_geminal_residual', leg_layout)

    # 3. Custom agp_blocks + agp_geminal_residual -> exact JSON round-trip.
    gauss_inter = {'weights': (0.7, 0.3), 'inv_2sigma2': (1e-3, 2e-4)}
    gauss_intra = {'weights': (0.5, 0.5), 'inv_2sigma2': (2e-3, 5e-4)}
    net_res, _, _ = _build_agp_net(
        (2, 1, 1),
        sim_lattice=sim_lat,
        agp=True,
        agp_pairing='eh',
        agp_blocks=(((0,), (1, 2)),),
        agp_geminal_residual={
            'pair_gaussians': {'0_1': gauss_inter, '0_2': gauss_intra},
            'init_amp': 1.0,
            'offdiag_spin_amp': 0.15,
            'neural_init_scale': 0.05,
        },
    )
    layout = networks.agp_checkpoint_layout((2, 1, 1), net_res.options)
    self.assertIsNotNone(layout)
    self.assertIn('agp_blocks', layout)
    self.assertIn('agp_geminal_residual', layout)
    self.assertEqual(
        set(layout['agp_geminal_residual']['pair_gaussians'].keys()),
        {'0_1', '0_2'},
    )
    self.assertEqual(json.loads(json.dumps(layout)), layout)


# ---------------------------------------------------------------------------
# 5. MultiscalePairMCMCDetailedBalanceTest
# ---------------------------------------------------------------------------


def _broken_no_hastings_step(
    f_batch,
    data,
    key,
    width_vec,
    *,
    n_e: int,
    n_h: int,
    ell_sq: jnp.ndarray,
    rel_alpha: jnp.ndarray,
    unpaired_bias: float,
    probs=(0.0, 0.35, 0.35, 0.30),
    steps: int = 12,
):
  """Negative-control sampler identical to multiscale MCMC EXCEPT omitting Hastings ratio."""
  batch_size = data.positions.shape[0]
  nelec = n_e + n_h
  dist_sq_fn = mcmc._make_minimum_image_dist_sq_fn(None)
  lp = 2.0 * f_batch(None, data.positions, data.spins, data.atoms, data.charges)
  p0, p1, p2, _ = probs
  key, mk, pk = jax.random.split(key, 3)
  u_mode = (jnp.arange(steps, dtype=jnp.float32) + jax.random.uniform(mk)) / float(steps)
  modes = jnp.where(
      u_mode < p0, 0, jnp.where(u_mode < p0 + p1, 1, jnp.where(u_mode < p0 + p1 + p2, 2, 3))
  )
  modes = jax.random.permutation(pk, modes)

  def _body(i, carry):
    x1, k, lp1 = carry
    mode = modes[i]
    k, k_sel, k_disp, k_acc = jax.random.split(k, 4)
    pos1 = jnp.reshape(x1, (batch_size, nelec, 2))
    pos_e, pos_h = pos1[:, :n_e, :], pos1[:, n_e:, :]

    def _rel(_):
      w = mcmc._smooth_pair_weights(pos_e, pos_h, ell_sq, dist_sq_fn)
      w_flat = jnp.reshape(w, (batch_size, n_e * n_h))
      idx = jax.random.categorical(k_sel, jnp.log(w_flat), axis=-1)
      ce, ch = idx // n_h, idx % n_h
      alpha_s = jnp.reshape(rel_alpha, (n_e * n_h,))[idx]
      dr = width_vec[1] * jax.random.normal(k_disp, (batch_size, 2), dtype=pos1.dtype)
      em = jnp.arange(n_e)[None, :] == ce[:, None]
      hm = jnp.arange(n_h)[None, :] == ch[:, None]
      pe2 = pos_e + jnp.where(em[..., None], (alpha_s[:, None] * dr)[:, None, :], 0.0)
      ph2 = pos_h + jnp.where(hm[..., None], (-(1.0 - alpha_s[:, None]) * dr)[:, None, :], 0.0)
      return jnp.reshape(jnp.concatenate([pe2, ph2], axis=1), (batch_size, -1))

    def _com(_):
      w = mcmc._smooth_pair_weights(pos_e, pos_h, ell_sq, dist_sq_fn)
      w_flat = jnp.reshape(w, (batch_size, n_e * n_h))
      idx = jax.random.categorical(k_sel, jnp.log(w_flat), axis=-1)
      ce, ch = idx // n_h, idx % n_h
      dR = width_vec[2] * jax.random.normal(k_disp, (batch_size, 2), dtype=pos1.dtype)
      em = jnp.arange(n_e)[None, :] == ce[:, None]
      hm = jnp.arange(n_h)[None, :] == ch[:, None]
      pe2 = pos_e + jnp.where(em[..., None], dR[:, None, :], 0.0)
      ph2 = pos_h + jnp.where(hm[..., None], dR[:, None, :], 0.0)
      return jnp.reshape(jnp.concatenate([pe2, ph2], axis=1), (batch_size, -1))

    def _unp(_):
      u = mcmc._unpaired_carrier_weights(pos_e, pos_h, ell_sq, dist_sq_fn, unpaired_bias)
      ck = jax.random.categorical(k_sel, jnp.log(u), axis=-1)
      d = width_vec[3] * jax.random.normal(k_disp, (batch_size, 2), dtype=pos1.dtype)
      km = jnp.arange(nelec)[None, :] == ck[:, None]
      p2 = pos1 + jnp.where(km[..., None], d[:, None, :], 0.0)
      return jnp.reshape(p2, (batch_size, -1))

    x2 = jax.lax.switch(mode - 1, (_rel, _com, _unp), None)
    lp2 = 2.0 * f_batch(None, x2, data.spins, data.atoms, data.charges)
    # Intentionally OMIT log_hastings!
    cond = (lp2 - lp1) > jnp.log(jax.random.uniform(k_acc, shape=lp2.shape, dtype=lp2.dtype))
    return jnp.where(cond[:, None], x2, x1), k, jnp.where(cond, lp2, lp1)

  x_final, _, _ = jax.lax.fori_loop(0, steps, _body, (data.positions, key, lp))
  return networks.FermiNetData(**(dict(data) | {'positions': x_final}))


class MultiscalePairMCMCDetailedBalanceTest(absltest.TestCase):
  """Tests detailed balance, negative control, 4-width adaptation & mixed probes."""

  def test_detailed_balance_obc_trion_and_negative_control(self):
    """Exact stationary moments on coupled 2D trion (OBC) + negative control without Hastings."""
    nspins = (2, 1)
    masses = (0.35, 0.85)  # unequal masses -> alpha != 0.5
    sigma1, sigma2, sigma_h = 0.4, 1.6, 1.2
    ell = 0.7
    batch_size = 4096

    # Exact target: 2*f = -|r_e1 - r_h|^2/(2 s1^2) - |r_e2 - r_h|^2/(2 s2^2) - |r_h|^2/(2 sh^2)
    def batch_logabs(_params, pos, _spins, _atoms, _charges):
      p = jnp.reshape(pos, (-1, 3, 2))
      u1 = p[:, 0, :] - p[:, 2, :]
      u2 = p[:, 1, :] - p[:, 2, :]
      uh = p[:, 2, :]
      return -0.25 * (
          jnp.sum(u1**2, axis=-1) / (sigma1**2)
          + jnp.sum(u2**2, axis=-1) / (sigma2**2)
          + jnp.sum(uh**2, axis=-1) / (sigma_h**2)
      )

    exact_moments = {
        'u1_sq': 2.0 * sigma1**2,
        'u2_sq': 2.0 * sigma2**2,
        'uh_sq': 2.0 * sigma_h**2,
        'ee_sq': 2.0 * (sigma1**2 + sigma2**2),
    }

    def _eval_observables(pos):
      p = np.asarray(pos, dtype=np.float64).reshape(batch_size, 3, 2)
      u1 = p[:, 0, :] - p[:, 2, :]
      u2 = p[:, 1, :] - p[:, 2, :]
      uh = p[:, 2, :]
      ee = p[:, 0, :] - p[:, 1, :]
      return {
          'u1_sq': np.sum(u1**2, axis=-1),
          'u2_sq': np.sum(u2**2, axis=-1),
          'uh_sq': np.sum(uh**2, axis=-1),
          'ee_sq': np.sum(ee**2, axis=-1),
      }

    # Exact initialization from target -> stationarity is tested immediately & cleanly!
    rng = np.random.default_rng(1234)
    uh0 = rng.normal(0.0, sigma_h, size=(batch_size, 2))
    e1_0 = uh0 + rng.normal(0.0, sigma1, size=(batch_size, 2))
    e2_0 = uh0 + rng.normal(0.0, sigma2, size=(batch_size, 2))
    pos0 = jnp.asarray(
        np.concatenate([e1_0, e2_0, uh0], axis=-1), dtype=jnp.float32
    )
    dummy_spins = jnp.zeros((batch_size, 3), dtype=jnp.float32)
    dummy_atoms = jnp.zeros((batch_size, 1, 2), dtype=jnp.float32)
    dummy_charges = jnp.ones((batch_size, 1), dtype=jnp.float32)
    data0 = networks.FermiNetData(
        positions=pos0, spins=dummy_spins, atoms=dummy_atoms, charges=dummy_charges
    )

    # Pure Hastings-corrected moves (normal_move_prob = 0.0 -> strictest check!).
    step_fn = jax.jit(
        mcmc.make_mcmc_step(
            batch_logabs,
            batch_size,
            steps=12,
            ndim=2,
            lattice=None,
            nspins=nspins,
            multiscale_pair_mcmc=True,
            rel_move_prob=0.35,
            com_move_prob=0.35,
            unpaired_move_prob=0.30,
            pair_select_radius=ell,
            unpaired_bias=10.0,
            particle_masses=masses,
            return_stats=False,
        )
    )
    width = mcmc.init_multiscale_pair_mcmc_width(
        0.5, rel_move_width=0.5, com_move_width=1.0, unpaired_move_width=1.0
    )

    key = jax.random.PRNGKey(2026)
    data = data0
    for _ in range(15):
      key, sub = jax.random.split(key)
      data, _ = step_fn(None, data, sub, width)

    acc = {k: np.zeros(batch_size, dtype=np.float64) for k in exact_moments}
    n_samples = 20
    for _ in range(n_samples):
      key, sub = jax.random.split(key)
      data, _ = step_fn(None, data, sub, width)
      obs = _eval_observables(data.positions)
      for k in acc:
        acc[k] += obs[k] / n_samples

    z_exact = {}
    for k, target in exact_moments.items():
      mean_k = float(np.mean(acc[k]))
      se_k = float(np.std(acc[k], ddof=1) / math.sqrt(batch_size))
      z_exact[k] = abs(mean_k - target) / se_k
    self.assertLess(
        max(z_exact.values()),
        3.5,
        f'OBC detailed balance failed: z-scores={z_exact}',
    )

    # Negative control: omitting Hastings ratio decisively biases stationary moments.
    ell_sq = jnp.asarray(
        mcmc._resolve_pair_select_ell_sq(2, 1, pair_select_radius=ell),
        dtype=jnp.float32,
    )
    rel_alpha = jnp.asarray(
        mcmc._resolve_pair_rel_alpha(2, 1, particle_masses=masses),
        dtype=jnp.float32,
    )
    broken_step = jax.jit(
        lambda d, k: _broken_no_hastings_step(
            batch_logabs,
            d,
            k,
            width,
            n_e=2,
            n_h=1,
            ell_sq=ell_sq,
            rel_alpha=rel_alpha,
            unpaired_bias=10.0,
            steps=12,
        )
    )
    data_bad = data0
    key_bad = jax.random.PRNGKey(9999)
    for _ in range(15):
      key_bad, sub = jax.random.split(key_bad)
      data_bad = broken_step(data_bad, sub)
    acc_bad = {k: np.zeros(batch_size, dtype=np.float64) for k in exact_moments}
    for _ in range(n_samples):
      key_bad, sub = jax.random.split(key_bad)
      data_bad = broken_step(data_bad, sub)
      obs = _eval_observables(data_bad.positions)
      for k in acc_bad:
        acc_bad[k] += obs[k] / n_samples
    z_bad = {
        k: abs(float(np.mean(acc_bad[k])) - target)
        / float(np.std(acc_bad[k], ddof=1) / math.sqrt(batch_size))
        for k, target in exact_moments.items()
    }
    self.assertGreater(
        max(z_bad.values()),
        8.0,
        f'Negative control without Hastings did not fail decisively: z={z_bad}',
    )

  def test_detailed_balance_periodic_torus_wrapping(self):
    """Exact stationary moments on compact periodic torus with constant wrapping."""
    nspins = (2, 1)
    masses = (0.35, 0.85)
    L = 4.0
    lat = np.array([[L, 0.0], [0.0, L]], dtype=np.float64)
    k1, k2, kh = 3.0, 0.5, 0.4
    ell = 0.7
    batch_size = 4096
    two_pi_over_l = 2.0 * np.pi / L

    # Factorized von Mises target on the 2D torus [0, L)^2:
    # 2*f = sum_a [k1 cos(th1_a) + k2 cos(th2_a) + kh cos(thh_a)].
    def batch_logabs(_params, pos, _spins, _atoms, _charges):
      p = jnp.reshape(pos, (-1, 3, 2))
      th1 = two_pi_over_l * (p[:, 0, :] - p[:, 2, :])
      th2 = two_pi_over_l * (p[:, 1, :] - p[:, 2, :])
      thh = two_pi_over_l * p[:, 2, :]
      return 0.5 * (
          k1 * jnp.sum(jnp.cos(th1), axis=-1)
          + k2 * jnp.sum(jnp.cos(th2), axis=-1)
          + kh * jnp.sum(jnp.cos(thh), axis=-1)
      )

    exact = {
        'cos_th1': float(scipy_special.iv(1, k1) / scipy_special.iv(0, k1)),
        'cos_th2': float(scipy_special.iv(1, k2) / scipy_special.iv(0, k2)),
        'cos_thh': float(scipy_special.iv(1, kh) / scipy_special.iv(0, kh)),
        'cos2_th1': float(scipy_special.iv(2, k1) / scipy_special.iv(0, k1)),
        'cos2_th2': float(scipy_special.iv(2, k2) / scipy_special.iv(0, k2)),
    }

    rng = np.random.default_rng(5678)
    # Exact samples from independent von Mises angles mapped into [0, L)^2.
    thh0 = rng.vonmises(0.0, kh, size=(batch_size, 2))
    th10 = rng.vonmises(0.0, k1, size=(batch_size, 2))
    th20 = rng.vonmises(0.0, k2, size=(batch_size, 2))
    rh0 = np.mod(thh0 / two_pi_over_l, L)
    re10 = np.mod((thh0 + th10) / two_pi_over_l, L)
    re20 = np.mod((thh0 + th20) / two_pi_over_l, L)
    pos0 = jnp.asarray(
        np.concatenate([re10, re20, rh0], axis=-1), dtype=jnp.float32
    )
    data = networks.FermiNetData(
        positions=pos0,
        spins=jnp.zeros((batch_size, 3), dtype=jnp.float32),
        atoms=jnp.zeros((batch_size, 1, 2), dtype=jnp.float32),
        charges=jnp.ones((batch_size, 1), dtype=jnp.float32),
    )

    step_fn = jax.jit(
        mcmc.make_mcmc_step(
            batch_logabs,
            batch_size,
            steps=12,
            ndim=2,
            lattice=lat,
            nspins=nspins,
            multiscale_pair_mcmc=True,
            rel_move_prob=0.35,
            com_move_prob=0.35,
            unpaired_move_prob=0.30,
            pair_select_radius=ell,
            unpaired_bias=10.0,
            particle_masses=masses,
            return_stats=False,
        )
    )
    # Large COM & unpaired widths force constant wrapping across the L=4 torus!
    width = mcmc.init_multiscale_pair_mcmc_width(
        0.5, rel_move_width=0.6, com_move_width=1.8, unpaired_move_width=1.8
    )

    key = jax.random.PRNGKey(3030)
    for _ in range(15):
      key, sub = jax.random.split(key)
      data, _ = step_fn(None, data, sub, width)

    # Confirm all coordinates remain strictly wrapped in [0, L).
    p_chk = np.asarray(data.positions)
    self.assertTrue(np.all(p_chk >= -1e-5) and np.all(p_chk <= L + 1e-5))

    acc = {k: np.zeros(batch_size, dtype=np.float64) for k in exact}
    n_samples = 20
    for _ in range(n_samples):
      key, sub = jax.random.split(key)
      data, _ = step_fn(None, data, sub, width)
      p = np.asarray(data.positions, dtype=np.float64).reshape(batch_size, 3, 2)
      th1 = two_pi_over_l * (p[:, 0, :] - p[:, 2, :])
      th2 = two_pi_over_l * (p[:, 1, :] - p[:, 2, :])
      thh = two_pi_over_l * p[:, 2, :]
      acc['cos_th1'] += np.mean(np.cos(th1), axis=-1) / n_samples
      acc['cos_th2'] += np.mean(np.cos(th2), axis=-1) / n_samples
      acc['cos_thh'] += np.mean(np.cos(thh), axis=-1) / n_samples
      acc['cos2_th1'] += np.mean(np.cos(2.0 * th1), axis=-1) / n_samples
      acc['cos2_th2'] += np.mean(np.cos(2.0 * th2), axis=-1) / n_samples

    z_scores = {
        k: abs(float(np.mean(acc[k])) - target)
        / float(np.std(acc[k], ddof=1) / math.sqrt(batch_size))
        for k, target in exact.items()
    }
    self.assertLess(
        max(z_scores.values()),
        3.5,
        f'Periodic torus detailed balance failed: z-scores={z_scores}',
    )

  def test_independent_four_width_adaptation_60x_and_freeze(self):
    """Verifies independent 4-width adaptation across 60x scale separation & freeze."""
    # Coupled 2D trion with 60x scale separation:
    # tight bound pair sigma_rel = 0.05, wide COM & unpaired electron sigma = 3.0.
    sigma_rel = 0.05
    sigma_wide = 3.0
    nspins = (2, 1)
    batch_size = 256

    def batch_logabs(_params, pos, _spins, _atoms, _charges):
      p = jnp.reshape(pos, (-1, 3, 2))
      r_rel = p[:, 0, :] - p[:, 2, :]
      r_cm = 0.5 * (p[:, 0, :] + p[:, 2, :])
      r_unp = p[:, 1, :]
      return -0.25 * (
          jnp.sum(r_rel**2, axis=-1) / (sigma_rel**2)
          + jnp.sum(r_cm**2, axis=-1) / (sigma_wide**2)
          + jnp.sum(r_unp**2, axis=-1) / (sigma_wide**2)
      )

    rng = np.random.default_rng(77)
    cm0 = rng.normal(0.0, sigma_wide, size=(batch_size, 2))
    rel0 = rng.normal(0.0, sigma_rel, size=(batch_size, 2))
    unp0 = rng.normal(0.0, sigma_wide, size=(batch_size, 2))
    pos0 = jnp.asarray(
        np.concatenate([cm0 + 0.5 * rel0, unp0, cm0 - 0.5 * rel0], axis=-1),
        dtype=jnp.float32,
    )
    data = networks.FermiNetData(
        positions=pos0,
        spins=jnp.zeros((batch_size, 3), dtype=jnp.float32),
        atoms=jnp.zeros((batch_size, 1, 2), dtype=jnp.float32),
        charges=jnp.ones((batch_size, 1), dtype=jnp.float32),
    )

    step_fn = jax.jit(
        mcmc.make_mcmc_step(
            batch_logabs,
            batch_size,
            steps=8,
            ndim=2,
            lattice=None,
            nspins=nspins,
            multiscale_pair_mcmc=True,
            rel_move_prob=0.25,
            com_move_prob=0.25,
            unpaired_move_prob=0.25,
            pair_select_radius=0.3,
            unpaired_bias=20.0,
            particle_masses=(0.5, 0.5),
            return_stats=True,
        )
    )

    # Start all 4 widths identical at intermediate scale 0.4.
    width = mcmc.init_multiscale_pair_mcmc_width(0.4)
    adapt_state = mcmc.init_multiscale_pair_mcmc_adaptation_state(1)
    key = jax.random.PRNGKey(88)
    for t in range(1, 36):
      key, sub = jax.random.split(key)
      data, stats = step_fn(None, data, sub, width)
      width, adapt_state = mcmc.update_multiscale_pair_mcmc_widths(
          t, width, 1, stats, adapt_state
      )

    w_np = np.asarray(width, dtype=np.float64)
    # width_rel shrunk significantly toward ~0.05 while width_com & width_unp grew wide!
    self.assertLess(w_np[1], 0.15)
    self.assertGreater(w_np[2], 1.5)
    self.assertGreater(w_np[3], 1.5)
    self.assertGreater(w_np[2] / w_np[1], 15.0)
    self.assertGreater(w_np[3] / w_np[1], 15.0)

    # freeze_adaptation=True must keep widths bit-for-bit identical.
    fake_stats = {
        'n_try_normal': np.array([100.0]),
        'n_acc_normal': np.array([0.0]),
        'n_try_rel': np.array([100.0]),
        'n_acc_rel': np.array([100.0]),
        'n_try_com': np.array([100.0]),
        'n_acc_com': np.array([0.0]),
        'n_try_unp': np.array([100.0]),
        'n_acc_unp': np.array([100.0]),
    }
    w_frozen, _ = mcmc.update_multiscale_pair_mcmc_widths(
        2, width, 1, fake_stats, adapt_state, freeze_adaptation=True
    )
    np.testing.assert_array_equal(np.asarray(w_frozen), np.asarray(width))

  def test_mixed_probe_3ch_and_6ch_species_radii(self):
    """Tests 3-ch & 6-ch mixed-probe MCMC steps with species-specific pair_select_radii."""
    lat = moire_geometry.triangular_lattice(120.0)
    batch_size = 16
    r_inter, r_intra = 60.0, 30.0

    for label, nspins, radii, masses, expected_n_e, expected_n_h in [
        ('3ch', (3, 2, 1), (r_inter, r_intra), (0.5, 0.4, 0.6), 3, 3),
        (
            '6ch_4radii',
            (2, 2, 1, 1, 1, 0),
            (r_inter, r_inter, r_intra, r_intra),
            (0.5, 0.5, 0.4, 0.4, 0.6, 0.6),
            4,
            3,
        ),
        (
            '6ch_2radii',
            (2, 2, 1, 1, 1, 0),
            (r_inter, r_intra),
            (0.5, 0.5, 0.4, 0.4, 0.6, 0.6),
            4,
            3,
        ),
    ]:
      ell_sq = mcmc._resolve_pair_select_ell_sq(
          expected_n_e, expected_n_h, pair_select_radii=radii, nspins=nspins
      )
      self.assertEqual(ell_sq.shape, (expected_n_e, expected_n_h))
      np.testing.assert_allclose(ell_sq[:, :2], r_inter**2)
      np.testing.assert_allclose(ell_sq[:, 2:], r_intra**2)

      alpha = mcmc._resolve_pair_rel_alpha(
          expected_n_e, expected_n_h, particle_masses=masses, nspins=nspins
      )
      np.testing.assert_allclose(alpha[:, :2], 0.4 / (0.5 + 0.4))
      np.testing.assert_allclose(alpha[:, 2:], 0.6 / (0.5 + 0.6))

      def batch_logabs(_p, pos, _s, _a, _c):
        return -1e-4 * jnp.sum(pos**2, axis=-1)

      step_fn = jax.jit(
          mcmc.make_mcmc_step(
              batch_logabs,
              batch_size,
              steps=8,
              ndim=2,
              lattice=lat,
              nspins=nspins,
              multiscale_pair_mcmc=True,
              rel_move_prob=0.25,
              com_move_prob=0.25,
              unpaired_move_prob=0.25,
              pair_select_radii=radii,
              particle_masses=masses,
              return_stats=True,
          )
      )
      n_tot = sum(nspins)
      frac = jax.random.uniform(jax.random.PRNGKey(404), (batch_size, n_tot, 2))
      pos = jnp.reshape(frac @ jnp.asarray(lat.T, dtype=jnp.float32), (batch_size, -1))
      data = networks.FermiNetData(
          positions=pos,
          spins=jnp.ones((batch_size, n_tot), dtype=jnp.float32),
          atoms=jnp.zeros((batch_size, 1, 2), dtype=jnp.float32),
          charges=jnp.ones((batch_size, 1), dtype=jnp.float32),
      )
      width = mcmc.init_multiscale_pair_mcmc_width(5.0, 3.0, 15.0, 10.0)
      new_data, stats = step_fn(None, data, jax.random.PRNGKey(405), width)
      self.assertTrue(np.all(np.isfinite(new_data.positions)), label)
      for stat_key in (
          'pmove',
          'pmove_normal',
          'pmove_rel',
          'pmove_com',
          'pmove_unp',
          'mean_eh_min_dist',
      ):
        self.assertIn(stat_key, stats)
        self.assertTrue(math.isfinite(float(stats[stat_key])), f'{label}:{stat_key}')

  def test_channel_masses_when_total_equals_num_channels(self):
    """Per-channel particle_masses with sum(nspins) == len(nspins) must expand by channel."""
    # Mirrors two_sheet_mixed_probe(spin_polarized=False, n_interlayer_pairs=2):
    # nspins = (2, 1, 1, 1, 1, 0) has sum=6 == len=6 with per-channel masses!
    nspins = (2, 1, 1, 1, 1, 0)
    ch_masses = (0.5, 0.5, 0.4, 0.4, 0.6, 0.6)
    alpha = mcmc._resolve_pair_rel_alpha(
        3, 3, particle_masses=ch_masses, nspins=nspins
    )
    np.testing.assert_allclose(alpha[:, :2], 0.4 / (0.5 + 0.4))
    np.testing.assert_allclose(alpha[:, 2:], 0.6 / (0.5 + 0.6))

  def test_channel_radii_when_nh_equals_num_hole_channels(self):
    """Per-hole-channel pair_select_radii must expand by channel even when n_h == len(radii)."""
    # Mirrors two_sheet_mixed_probe(spin_polarized=False, n_interlayer_pairs=3):
    # nspins = (2, 2, 2, 1, 0, 1) has n_h = 4 == len(pair_select_radii)!
    cfg = intralayer_exciton.build_preset_config(
        'two_sheet_mixed_probe',
        spin_polarized=False,
        n_interlayer_pairs=3,
        batch_size=8,
        iterations=1,
        hidden_dims=((8, 4),),
        determinants=2,
        burn_in=1,
        mcmc_steps=1,
        optimizer='adam',
        rk_ewald_gmax=8,
        supercell_matrix=((2, 0), (0, 2)),
    )
    nspins = tuple(cfg.system.electrons)
    radii = tuple(cfg.mcmc.pair_select_radii)
    self.assertEqual(nspins, (2, 2, 2, 1, 0, 1))
    self.assertEqual(len(radii), 4)
    ell_sq = mcmc._resolve_pair_select_ell_sq(
        4, 4, pair_select_radius=0.0, pair_select_radii=radii, nspins=nspins
    )
    # First 3 holes (2 up + 1 down) are interlayer; 4th hole is intralayer probe.
    np.testing.assert_allclose(ell_sq[:, :3], radii[0] ** 2)
    np.testing.assert_allclose(ell_sq[:, 3:], radii[2] ** 2)

  def test_width_com_clamped_on_translation_invariant_torus(self):
    """Verifies max_width prevents unbounded width_com runaway on flat periodic cells."""
    adapt = mcmc.init_multiscale_pair_mcmc_adaptation_state(1)
    max_w = 340.0
    min_w = 1e-4
    width = jnp.asarray([10.0, 10.0, 56.7, 10.0], dtype=jnp.float32)
    stats_always_accept = {
        'n_try_normal': jnp.asarray(10.0),
        'n_acc_normal': jnp.asarray(5.2),
        'n_try_rel': jnp.asarray(10.0),
        'n_acc_rel': jnp.asarray(5.2),
        'n_try_com': jnp.asarray(10.0),
        'n_acc_com': jnp.asarray(9.9),  # translation-invariant COM moves
        'n_try_unp': jnp.asarray(10.0),
        'n_acc_unp': jnp.asarray(0.0),  # always reject -> tests min_width floor
    }
    for t in range(1, 300):
      width, adapt = mcmc.update_multiscale_pair_mcmc_widths(
          t,
          width,
          adapt_frequency=1,
          mcmc_stats=stats_always_accept,
          adapt_state=adapt,
          min_width=min_w,
          max_width=max_w,
      )
    w_np = np.asarray(width)
    self.assertTrue(np.all(np.isfinite(w_np)))
    self.assertAlmostEqual(float(w_np[2]), max_w, places=4)
    self.assertAlmostEqual(float(w_np[3]), min_w, places=7)


# ---------------------------------------------------------------------------
# 6. PresetsEndToEndAndBackwardsCompatTest
# ---------------------------------------------------------------------------


_EXPECTED_MULTISCALE_CSV_COLS = (
    'pmove_normal',
    'pmove_rel',
    'pmove_com',
    'pmove_unp',
    'mean_eh_min_dist',
    'width_normal',
    'width_rel',
    'width_com',
    'width_unp',
)


class PresetsEndToEndAndBackwardsCompatTest(parameterized.TestCase):
  """End-to-end training, checkpoint round-trip, VMC opt & backwards-compat tests."""

  def test_get_config_builds_all_seven_presets(self):
    """All 7 preset names build and resolve cleanly via get_config."""
    for name in intralayer_exciton.PRESET_NAMES:
      cfg = intralayer_exciton.get_config(name)
      cfg = base_config.resolve(cfg)
      self.assertTrue(cfg.mcmc.multiscale_pair_mcmc)
      self.assertTrue(cfg.network.ferminet.agp)
      self.assertEqual(cfg.network.ferminet.agp_pairing, 'eh')
      self.assertIsNotNone(cfg.network.ferminet.agp_geminal_residual)

  @parameterized.named_parameters(
      ('coulomb_1e1h', 'coulomb_1e1h', {}),
      ('rk_1e1h', 'rk_1e1h', {}),
      ('rk_trion_2e1h', 'rk_trion_2e1h', {}),
      ('rk_biexciton_2e2h', 'rk_biexciton_2e2h', {}),
      ('rk_wigner_polaron', 'rk_wigner_polaron', {'n_doped_electrons': 2}),
      (
          'rk_ct_moire',
          'rk_ct_moire',
          {'n_interlayer_pairs': 2, 'supercell_matrix': ((2, 0), (0, 2))},
      ),
      (
          'two_sheet_mixed_probe_3ch',
          'two_sheet_mixed_probe',
          {
              'spin_polarized': True,
              'n_interlayer_pairs': 1,
              'supercell_matrix': ((2, 0), (0, 2)),
          },
      ),
      (
          'two_sheet_mixed_probe_6ch',
          'two_sheet_mixed_probe',
          {
              'spin_polarized': False,
              'n_interlayer_pairs': 1,
              'supercell_matrix': ((2, 0), (0, 2)),
          },
      ),
  )
  def test_all_presets_end_to_end_train(self, preset, extra_kwargs):
    """All 7 presets (including 3-ch & 6-ch mixed probe) run train.train cleanly."""
    cfg = intralayer_exciton.build_preset_config(
        preset,
        batch_size=4,
        iterations=2,
        hidden_dims=((8, 4),),
        determinants=1,
        n_gaussians=2,
        rk_ewald_gmax=8,
        optimizer='adam',
        laplacian='folx',
        burn_in=0,
        mcmc_steps=2,
        **extra_kwargs,
    )
    if preset == 'coulomb_1e1h':
      cfg.system.make_local_energy_kwargs['ewald_gmax'] = 12
    cfg.debug.check_nan = True
    cfg.debug.deterministic = True
    cfg = base_config.resolve(cfg)

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg.log.save_path = tmpdir
      cfg.log.save_frequency = 0.0
      train.train(cfg)

      stats_path = os.path.join(tmpdir, 'train_stats.csv')
      self.assertTrue(os.path.exists(stats_path))
      with open(stats_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

      for col in _EXPECTED_MULTISCALE_CSV_COLS:
        self.assertIn(col, fieldnames)
      self.assertLen(rows, 2)
      for row in rows:
        for key in ('energy', 'ewmean', 'ewvar', 'pmove', 'mean_eh_min_dist',
                    'width_normal', 'width_rel', 'width_com', 'width_unp'):
          val = float(row[key])
          self.assertTrue(
              math.isfinite(val), f'{preset}: non-finite {key}={row[key]}'
          )

  def test_two_sheet_mixed_probe_checkpoint_roundtrip(self):
    """Checks checkpoint save/restore round-trip with agp_geminal_residual & 4-width."""
    cfg = intralayer_exciton.build_preset_config(
        'two_sheet_mixed_probe',
        spin_polarized=True,
        n_interlayer_pairs=1,
        supercell_matrix=((2, 0), (0, 2)),
        batch_size=4,
        iterations=2,
        hidden_dims=((8, 4),),
        determinants=1,
        n_gaussians=2,
        rk_ewald_gmax=8,
        optimizer='adam',
        laplacian='folx',
        burn_in=0,
        mcmc_steps=2,
    )
    cfg.mcmc.adapt_frequency = 1
    cfg.debug.check_nan = True
    cfg.debug.deterministic = True
    cfg = base_config.resolve(cfg)

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg.log.save_path = tmpdir
      cfg.log.save_frequency = 0.0
      train.train(cfg)

      ckpt_file = checkpoint.find_last_checkpoint(tmpdir)
      self.assertIsNotNone(ckpt_file)

      # Verify raw checkpoint contains agp_layout with agp_geminal_residual and 4-element width.
      with np.load(ckpt_file, allow_pickle=True) as raw:
        self.assertIn('agp_layout', raw)
        saved_layout = json.loads(raw['agp_layout'].item())
        self.assertIn('agp_geminal_residual', saved_layout)
        self.assertEqual(
            set(saved_layout['agp_geminal_residual']['pair_gaussians'].keys()),
            {'0_1', '0_2'},
        )
        saved_width = np.asarray(raw['mcmc_width'])
        self.assertEqual(saved_width.shape[-1], 4)

      # Restore and continue training for 2 more steps.
      cfg_resume = copy.deepcopy(cfg)
      cfg_resume.optim.iterations = 4
      train.train(cfg_resume)

      ckpt_after = checkpoint.find_last_checkpoint(tmpdir)
      self.assertIsNotNone(ckpt_after)
      self.assertNotEqual(ckpt_after, ckpt_file)
      t_rest, _, _, _, mcmc_width_rest, _ = checkpoint.restore(
          ckpt_after, cfg.batch_size
      )
      self.assertEqual(t_rest, 4)
      self.assertEqual(mcmc_width_rest.shape[-1], 4)

      # Mismatched agp_geminal_residual layout is rejected on restore.
      cfg_bad = copy.deepcopy(cfg)
      cfg_bad.optim.iterations = 5
      cfg_bad.network.ferminet.agp_geminal_residual['init_amp'] = 2.0
      with self.assertRaisesRegex(ValueError, 'AGP checkpoint layout mismatch'):
        train.train(cfg_bad)

  def test_rk_1e1h_short_vmc_optimization(self):
    """Short VMC optimization on rk_1e1h stays NaN-free and anchored near -180 meV."""
    cfg = intralayer_exciton.build_preset_config(
        'rk_1e1h',
        box_length_nm=18.0,
        batch_size=128,
        iterations=18,
        hidden_dims=((16, 8),),
        determinants=2,
        rk_ewald_gmax=14,
        optimizer='adam',
        laplacian='folx',
        burn_in=55,
        mcmc_steps=10,
    )
    cfg.optim.lr.rate = 5.0e-4
    cfg.debug.check_nan = True
    cfg.debug.deterministic = True
    cfg = base_config.resolve(cfg)

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg.log.save_path = tmpdir
      cfg.log.save_frequency = 1e6  # skip intermediate checkpoint I/O
      train.train(cfg)

      stats_path = os.path.join(tmpdir, 'train_stats.csv')
      with open(stats_path, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

      self.assertLen(rows, 18)
      energies_mev = np.array(
          [float(r['energy']) * HA_TO_MEV for r in rows], dtype=np.float64
      )
      self.assertTrue(np.all(np.isfinite(energies_mev)))
      tail_mean_mev = float(np.mean(energies_mev[-6:]))
      self.assertLess(
          abs(tail_mean_mev - (-180.0)),
          10.0,
          f'rk_1e1h VMC tail mean={tail_mean_mev:.2f} meV vs exact -180.0 meV '
          f'(all steps: {np.round(energies_mev, 2)})',
      )

  def test_backwards_compatibility_defaults_and_legacy_local_energy(self):
    """Checks base_config defaults and legacy moire.hamiltonian.local_energy parity."""
    cfg = base_config.default()
    self.assertFalse(cfg.system.intralayer)
    self.assertFalse(cfg.mcmc.multiscale_pair_mcmc)
    self.assertIsNone(cfg.network.ferminet.agp_blocks)
    self.assertIsNone(cfg.network.ferminet.agp_geminal_residual)
    self.assertEqual(cfg.network.ferminet.agp_pairing, 'interlayer')

    with _enable_x64():
      lat = moire_geometry.triangular_lattice(90.0)
      nspins = (2, 2)
      d = 15.0
      kappa = 5.0
      rng = np.random.default_rng(909)
      pos = jnp.asarray(
          (rng.uniform(0.05, 0.95, size=(4, 2)) @ lat.T).reshape(-1),
          dtype=jnp.float64,
      )
      data = networks.FermiNetData(
          positions=pos,
          spins=jnp.array([1.0, 1.0, -1.0, -1.0], dtype=jnp.float64),
          atoms=jnp.zeros((1, 2), dtype=jnp.float64),
          charges=jnp.ones((1,), dtype=jnp.float64),
      )
      # Constant wavefunction -> kinetic energy = 0, so local_energy == Coulomb energy.
      const_f = lambda params, x, s, a, c: (
          jnp.asarray(1.0, dtype=x.dtype),
          jnp.asarray(0.0, dtype=x.dtype),
      )
      le_fn = moire_hamiltonian.local_energy(
          f=const_f,
          charges=data.charges,
          nspins=nspins,
          ndim=2,
          lattice=lat,
          interlayer_distance=d,
          dielectric_constant=kappa,
          ewald_gmax=30,
          intralayer=False,
          laplacian_method='default',
      )
      e_le, _ = le_fn({}, jax.random.PRNGKey(0), data)
      e_legacy = moire_ewald.BilayerEwaldSum(
          lattice=lat,
          nspins=nspins,
          interlayer_distance=d,
          dielectric_constant=kappa,
          ewald_gmax=30,
      ).energy(pos)
      self.assertLess(abs(float(e_le) - float(e_legacy)), 1e-13)
      self.assertIsNone(cfg.network.spatial_exchange_symmetrize)

  def test_two_sheet_d0_summed_screening_and_single_carrier_madelung(self):
    """Checks coincident two-sheet d=0 uses r0_0 + r0_1 and matched-cell trion E_e."""
    with _enable_x64():
      r0_0 = 1.0 * NM_TO_BOHR
      r0_1 = 1.0 * NM_TO_BOHR
      lat_18 = np.eye(2, dtype=np.float64) * (18.0 * NM_TO_BOHR)
      pos = jnp.array([0.0, 0.0, r0_0, 0.0], dtype=jnp.float64)
      ew_sum = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat_18,
          nspins=(1, 1),
          interlayer_distance=0.0,
          dielectric_constant=4.5,
          screening_length=r0_0 + r0_1,
          ewald_gmax=20,
      )
      ew_two_d0 = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat_18,
          nspins=(1, 1),
          interlayer_distance=0.0,
          dielectric_constant=4.5,
          screening_lengths=(r0_0, r0_1),
          ewald_gmax=20,
      )
      self.assertLess(
          abs(float(ew_two_d0.energy(pos)) - float(ew_sum.energy(pos))), 1e-13
      )
      # Smooth d -> 0+ limit approaches coincident-sheet value (r0_0 + r0_1).
      ew_small_d = moire_ewald.RytovaKeldyshEwaldSum(
          lattice=lat_18,
          nspins=(1, 1),
          interlayer_distance=1e-3 * NM_TO_BOHR,
          dielectric_constant=4.5,
          screening_lengths=(r0_0, r0_1),
          ewald_gmax=24,
      )
      self.assertLess(
          abs(float(ew_small_d.energy(pos)) - float(ew_sum.energy(pos))), 5e-5
      )

      # Matched 20 nm cell sizes across rk_1e1h, rk_trion_2e1h, rk_biexciton_2e2h.
      cfg_x = intralayer_exciton.build_preset_config('rk_1e1h', use_agp_residual=False)
      cfg_t = intralayer_exciton.build_preset_config('rk_trion_2e1h', use_agp_residual=False)
      cfg_b = intralayer_exciton.build_preset_config('rk_biexciton_2e2h', use_agp_residual=False)
      np.testing.assert_allclose(cfg_x.system.lattice, cfg_t.system.lattice)
      np.testing.assert_allclose(cfg_x.system.lattice, cfg_b.system.lattice)
      self.assertAlmostEqual(float(cfg_x.system.lattice[0, 0]) * BOHR_TO_NM, 20.0, places=6)

      e_e_mev = (
          moire_ewald.single_carrier_madelung_energy(
              lattice=cfg_t.system.lattice,
              dielectric_constant=4.5,
              screening_length=1.0 * NM_TO_BOHR,
              ewald_gmax=16,
          )
          * HA_TO_MEV
      )
      self.assertAlmostEqual(e_e_mev, -31.38, delta=0.02)
      eb_zero = intralayer_exciton.trion_binding_energy_mev(
          e_exciton_ha=-0.0066,
          e_trion_ha=-0.0066 + e_e_mev / HA_TO_MEV,
          cfg=cfg_t,
      )
      self.assertAlmostEqual(eb_zero, 0.0, delta=1e-4)

  def test_agp_spin_balanced_init_exchange_projection_and_observable(self):
    """Checks zero spin-pairing bias, exact singlet projection, folx parity, and 4ch exchange parity."""
    with _enable_x64():
      for preset, expected_mode in (
          ('rk_trion_2e1h', 'e_singlet'),
          ('rk_biexciton_2e2h', 'eh_singlet'),
      ):
        cfg = base_config.resolve(
            intralayer_exciton.build_preset_config(
                preset,
                hidden_dims=((16, 8),),
                determinants=2,
                rk_ewald_gmax=8,
            )
        )
        self.assertEqual(cfg.network.spatial_exchange_symmetrize, expected_mode)
        self.assertEqual(
            cfg.network.ferminet.agp_geminal_residual['offdiag_spin_amp'], 1.0
        )

        nspins = tuple(cfg.system.electrons)
        lat = np.asarray(cfg.system.lattice, dtype=np.float64)
        fl = pbc_feature_layer.make_pbc_feature_layer(
            natoms=1,
            nspins=nspins,
            ndim=2,
            **dict(cfg.network.make_feature_layer_kwargs),
        )
        env = pbc_envelopes.make_multiwave_envelope(
            pbc_envelopes.make_kpoints(lat, nspins, ndim=2),
            **dict(cfg.network.make_envelope_kwargs),
        )
        net = networks.make_fermi_net(
            nspins,
            jnp.ones((1,), dtype=jnp.float64),
            ndim=2,
            lattice=lat,
            determinants=cfg.network.determinants,
            envelope=env,
            feature_layer=fl,
            jastrow=cfg.network.jastrow,
            jastrow_kwargs=dict(cfg.network.jastrow_kwargs),
            bias_orbitals=cfg.network.bias_orbitals,
            full_det=cfg.network.full_det,
            spatial_exchange_symmetrize=cfg.network.spatial_exchange_symmetrize,
            **dict(cfg.network.ferminet),
        )
        params = net.init(jax.random.PRNGKey(801))
        n_tot = sum(nspins)
        rng = np.random.default_rng(123 if preset == 'rk_trion_2e1h' else 456)
        pos = jnp.asarray(
            (rng.uniform(0.05, 0.95, size=(n_tot, 2)) @ lat.T).reshape(-1),
            dtype=jnp.float64,
        )
        spins = jnp.asarray(np.repeat(np.arange(4), nspins), dtype=jnp.float64)
        data = networks.FermiNetData(
            positions=pos,
            spins=spins,
            atoms=jnp.zeros((1, 2), dtype=jnp.float64),
            charges=jnp.ones((1,), dtype=jnp.float64),
        )
        species = 'e' if preset == 'rk_trion_2e1h' else 'both'
        obs_fn = observables.make_spatial_exchange_parity(
            net.apply, nspins, ndim=2, species=species
        )
        out = obs_fn(params, data)
        self.assertLess(abs(float(out['odd_e'])), 1e-12)
        if species == 'both':
          self.assertLess(abs(float(out['odd_h'])), 1e-12)

        # Verify folx vs default Laplacian parity under spatial exchange projection.
        ke_def = moire_hamiltonian.local_kinetic_energy(
            net.apply, nspins=nspins, masses=(0.5, 0.5), ndim=2, laplacian_method='default'
        )
        ke_folx = moire_hamiltonian.local_kinetic_energy(
            net.apply, nspins=nspins, masses=(0.5, 0.5), ndim=2, laplacian_method='folx'
        )
        self.assertLess(
            abs(float(ke_def(params, data)) - float(ke_folx(params, data))), 1e-10
        )

  def test_ct_moire_wyckoff_separation_and_pair_count_validation(self):
    """Checks rk_ct_moire CT defaults, compact-to-CT sweep kwargs, and count validation."""
    cfg = intralayer_exciton.build_preset_config('rk_ct_moire', use_agp_residual=False)
    kw = cfg.system.make_local_energy_kwargs
    g_shell = np.asarray(moire_geometry.moire_harmonic_shells(kw.moire_lattice))[0]
    wyckoff = [np.linalg.solve(g_shell[:2], np.full(2, 2.0 * np.pi * t / 3.0)) for t in (0, 1, -1)]
    e_vals = [
        float(moire_hamiltonian.single_species_moire_potential(
            jnp.asarray(x[None, :]), g_shell, kw.v_e, kw.phi_e
        )) * HA_TO_MEV
        for x in wyckoff
    ]
    h_vals = [
        float(moire_hamiltonian.single_species_moire_potential(
            jnp.asarray(x[None, :]), g_shell, kw.v_h, kw.phi_h
        )) * HA_TO_MEV
        for x in wyckoff
    ]
    np.testing.assert_allclose(e_vals, [105.0, 105.0, -210.0], atol=1e-6)
    np.testing.assert_allclose(h_vals, [105.0, -210.0, 105.0], atol=1e-6)
    self.assertNotEqual(int(np.argmin(e_vals)), int(np.argmin(h_vals)))
    # Pair selection radius must exceed nearest-neighbor B-C separation a_M / sqrt(3).
    self.assertGreater(
        float(cfg.mcmc.pair_select_radius) * BOHR_TO_NM, 8.0 / math.sqrt(3.0)
    )

    # Sweeping v_e_mev / v_h_mev to compact/crossover values works via builder and resolve.
    cfg_weak = base_config.resolve(
        intralayer_exciton.build_preset_config(
            'rk_ct_moire', v_e_mev=15.0, v_h_mev=25.0, use_agp_residual=False
        )
    )
    kw_w = cfg_weak.system.make_local_energy_kwargs
    e_w = [
        float(moire_hamiltonian.single_species_moire_potential(
            jnp.asarray(x[None, :]), g_shell, kw_w.v_e, kw_w.phi_e
        )) * HA_TO_MEV
        for x in wyckoff
    ]
    h_w = [
        float(moire_hamiltonian.single_species_moire_potential(
            jnp.asarray(x[None, :]), g_shell, kw_w.v_h, kw_w.phi_h
        )) * HA_TO_MEV
        for x in wyckoff
    ]
    np.testing.assert_allclose(e_w, [45.0, 45.0, -90.0], atol=1e-6)
    np.testing.assert_allclose(h_w, [75.0, -150.0, 75.0], atol=1e-6)

    with self.assertRaises(ValueError):
      intralayer_exciton.build_preset_config(
          'rk_1e1h', v_e_mev=15.0, use_agp_residual=False
      )

    for bad_n in (0, -1, 5, 6):
      with self.assertRaises(ValueError):
        intralayer_exciton.build_preset_config(
            'rk_ct_moire', n_interlayer_pairs=bad_n, use_agp_residual=False
        )

  def test_config_sync_on_resolve_and_wigner_default_7(self):
    """Checks repeated base_config.resolve preserves overrides, syncs asymmetric r_stars, and Wigner N=7."""
    # Wigner polaron defaults to 7 doped electrons (commensurate sqrt(7)xsqrt(7) triangular crystal).
    cfg_w = intralayer_exciton.build_preset_config(
        'rk_wigner_polaron', use_agp_residual=False
    )
    self.assertEqual(tuple(cfg_w.system.electrons), (8, 1))

    # Simultaneously override d, v_h, phi_h, include_capacitor, neural_init_scale,
    # and asymmetric r_stars = (6.0, 4.5) nm, then resolve twice (2.7 -> 1.3 nm).
    cfg_a = intralayer_exciton.build_preset_config(
        'two_sheet_mixed_probe',
        batch_size=32,
        hidden_dims=((16, 8),),
        determinants=2,
    )
    cfg_a.system.make_local_energy_kwargs.interlayer_distance = 2.7 * NM_TO_BOHR
    cfg_a.system.make_local_energy_kwargs.v_h = 4.0 / HA_TO_MEV
    cfg_a.system.make_local_energy_kwargs.phi_h = 0.2
    cfg_a.system.make_local_energy_kwargs.include_capacitor = False
    cfg_a.network.ferminet.agp_geminal_residual['neural_init_scale'] = 0.0
    cfg_a.system.make_local_energy_kwargs.r_stars = (
        6.0 * NM_TO_BOHR,
        4.5 * NM_TO_BOHR,
    )
    cfg_a = base_config.resolve(cfg_a)

    cfg_ref = base_config.resolve(
        intralayer_exciton.build_preset_config(
            'two_sheet_mixed_probe',
            d_nm=2.7,
            r_star_nm=6.0,
            r_star_other_nm=4.5,
            batch_size=32,
            hidden_dims=((16, 8),),
            determinants=2,
        )
    )
    le1 = cfg_a.system.make_local_energy_kwargs
    fl1 = cfg_a.network.make_feature_layer_kwargs
    jk1 = cfg_a.network.jastrow_kwargs
    agp1 = cfg_a.network.ferminet.agp_geminal_residual
    self.assertAlmostEqual(float(le1.interlayer_distance) * BOHR_TO_NM, 2.7, places=6)
    self.assertAlmostEqual(float(fl1.interlayer_distance) * BOHR_TO_NM, 2.7, places=6)
    self.assertAlmostEqual(float(le1.v_h) * HA_TO_MEV, 4.0, places=6)
    self.assertAlmostEqual(float(le1.phi_h), 0.2, places=6)
    self.assertFalse(bool(le1.include_capacitor))
    self.assertEqual(float(agp1['neural_init_scale']), 0.0)
    self.assertAlmostEqual(float(le1.r_stars[0]) * BOHR_TO_NM, 6.0, places=6)
    self.assertAlmostEqual(float(le1.r_stars[1]) * BOHR_TO_NM, 4.5, places=6)
    self.assertAlmostEqual(
        float(jk1['screening_lengths'][0]) * BOHR_TO_NM, 6.0 / 4.5, places=6
    )
    self.assertAlmostEqual(
        float(jk1['screening_lengths'][1]) * BOHR_TO_NM, 4.5 / 4.5, places=6
    )
    np.testing.assert_allclose(
        agp1['pair_gaussians']['0_1']['weights'],
        cfg_ref.network.ferminet.agp_geminal_residual['pair_gaussians']['0_1']['weights'],
        rtol=1e-8,
        atol=1e-10,
    )
    self.assertEqual(cfg_a.batch_size, 32)
    self.assertEqual(cfg_a.network.determinants, 2)

    # Re-resolve an already-resolved config after changing d from 2.7 to 1.3 nm.
    cfg_a.system.make_local_energy_kwargs.interlayer_distance = 1.3 * NM_TO_BOHR
    cfg_a = base_config.resolve(cfg_a)
    cfg_ref2 = base_config.resolve(
        intralayer_exciton.build_preset_config(
            'two_sheet_mixed_probe',
            d_nm=1.3,
            r_star_nm=6.0,
            r_star_other_nm=4.5,
            batch_size=32,
            hidden_dims=((16, 8),),
            determinants=2,
        )
    )
    le2 = cfg_a.system.make_local_energy_kwargs
    fl2 = cfg_a.network.make_feature_layer_kwargs
    agp2 = cfg_a.network.ferminet.agp_geminal_residual
    self.assertAlmostEqual(float(le2.interlayer_distance) * BOHR_TO_NM, 1.3, places=6)
    self.assertAlmostEqual(float(fl2.interlayer_distance) * BOHR_TO_NM, 1.3, places=6)
    self.assertAlmostEqual(float(le2.v_h) * HA_TO_MEV, 4.0, places=6)
    self.assertAlmostEqual(float(le2.phi_h), 0.2, places=6)
    self.assertFalse(bool(le2.include_capacitor))
    self.assertEqual(float(agp2['neural_init_scale']), 0.0)
    self.assertAlmostEqual(float(le2.r_stars[0]) * BOHR_TO_NM, 6.0, places=6)
    self.assertAlmostEqual(float(le2.r_stars[1]) * BOHR_TO_NM, 4.5, places=6)
    np.testing.assert_allclose(
        agp2['pair_gaussians']['0_1']['weights'],
        cfg_ref2.network.ferminet.agp_geminal_residual['pair_gaussians']['0_1']['weights'],
        rtol=1e-8,
        atol=1e-10,
    )

  def test_triplet_projection_rk_cusp_and_antisymmetric_channel_pairs(self):
    """Checks e_triplet uses the exact |m|=1 RK cusp c_1 = -mu/(4*kappa*r_0)."""
    with _enable_x64():
      # 1. Direct Jastrow check: antisymmetric_channel_pairs=((0, 1),) halves c_0 -> c_1.
      r_test = 1e-3 * NM_TO_BOHR
      coords = jnp.array([[0.0, 0.0], [r_test, 0.0]], dtype=jnp.float64)
      ee = coords[:, None, :] - coords[None, :, :]
      j_init_ee0, j_apply_ee0 = jastrows.make_rytova_keldysh_jastrow(
          ndim=2, masses=(0.5, 0.5), charges=(-1.0, -1.0), layers=(0, 0),
          dielectric_constant=4.5, screening_length=1.0 * NM_TO_BOHR,
      )
      j_init_ee1, j_apply_ee1 = jastrows.make_rytova_keldysh_jastrow(
          ndim=2, masses=(0.5, 0.5), charges=(-1.0, -1.0), layers=(0, 0),
          dielectric_constant=4.5, screening_length=1.0 * NM_TO_BOHR,
          antisymmetric_channel_pairs=((0, 1),),
      )
      self.assertAlmostEqual(
          float(j_apply_ee1(ee, j_init_ee1(), (1, 1)))
          / float(j_apply_ee0(ee, j_init_ee0(), (1, 1))),
          0.5,
          places=12,
      )

      # Validation guards on antisymmetric_channel_pairs.
      with self.assertRaises(ValueError):
        jastrows.make_rytova_keldysh_jastrow(
            ndim=2, antisymmetric_channel_pairs=((-1, 0),)
        )
      with self.assertRaises(ValueError):
        _, bad_apply = jastrows.make_rytova_keldysh_jastrow(
            ndim=2, antisymmetric_channel_pairs=((0, 5),)
        )
        bad_apply(ee, j_init_ee0(), (1, 1))

      # 2. End-to-end e_triplet trion local energy cusp test (r/r0 = 1e-3 -> 1e-4).
      cfg_t = intralayer_exciton.build_preset_config(
          'rk_trion_2e1h',
          hidden_dims=((16, 8),),
          determinants=2,
          rk_ewald_gmax=12,
      )
      cfg_t.network.spatial_exchange_symmetrize = 'e_triplet'
      cfg_t = base_config.resolve(cfg_t)
      ns = tuple(cfg_t.system.electrons)
      lat = np.asarray(cfg_t.system.lattice, dtype=np.float64)
      r0 = float(
          cfg_t.system.make_local_energy_kwargs.r_star
          / cfg_t.system.make_local_energy_kwargs.dielectric_constant
      )
      fl = pbc_feature_layer.make_pbc_feature_layer(
          natoms=1, nspins=ns, ndim=2, **dict(cfg_t.network.make_feature_layer_kwargs)
      )
      env = pbc_envelopes.make_multiwave_envelope(
          pbc_envelopes.make_kpoints(lat, ns, ndim=2),
          **dict(cfg_t.network.make_envelope_kwargs),
      )
      net = networks.make_fermi_net(
          ns,
          jnp.ones((1,), dtype=jnp.float64),
          ndim=2,
          lattice=lat,
          determinants=cfg_t.network.determinants,
          envelope=env,
          feature_layer=fl,
          jastrow=cfg_t.network.jastrow,
          jastrow_kwargs=dict(cfg_t.network.jastrow_kwargs),
          bias_orbitals=cfg_t.network.bias_orbitals,
          full_det=cfg_t.network.full_det,
          spatial_exchange_symmetrize=cfg_t.network.spatial_exchange_symmetrize,
          **dict(cfg_t.network.ferminet),
      )
      params = net.init(jax.random.PRNGKey(801))
      le_def = moire_hamiltonian.local_energy(
          f=net.apply,
          charges=jnp.ones((1,), dtype=jnp.float64),
          nspins=ns,
          ndim=2,
          laplacian_method='default',
          **dict(cfg_t.system.make_local_energy_kwargs),
      )
      le_folx = moire_hamiltonian.local_energy(
          f=net.apply,
          charges=jnp.ones((1,), dtype=jnp.float64),
          nspins=ns,
          ndim=2,
          laplacian_method='folx',
          **dict(cfg_t.system.make_local_energy_kwargs),
      )
      spins = jnp.asarray(np.repeat(np.arange(4), ns), dtype=jnp.float64)
      base_e = np.array([2.0, 1.5]) * NM_TO_BOHR
      h_pos = np.array([4.0, 3.0]) * NM_TO_BOHR
      u_dir = np.array([0.6, 0.8])
      energies = {}
      for frac in (1e-3, 1e-4):
        e0 = base_e + 0.5 * frac * r0 * u_dir
        e1 = base_e - 0.5 * frac * r0 * u_dir
        pos = jnp.asarray(np.concatenate([e0, e1, h_pos]), dtype=jnp.float64)
        data = networks.FermiNetData(
            positions=pos,
            spins=spins,
            atoms=jnp.zeros((1, 2), dtype=jnp.float64),
            charges=jnp.ones((1,), dtype=jnp.float64),
        )
        e_def = float(le_def(params, jax.random.PRNGKey(0), data)[0])
        e_flx = float(le_folx(params, jax.random.PRNGKey(0), data)[0])
        self.assertLess(abs(e_def - e_flx), 1e-9)
        energies[frac] = e_def * HA_TO_MEV
      # Uncancelled c_0 cusp would shift local energy by -736.81 meV across 1e-3 -> 1e-4;
      # with exact c_1 = c_0 / 2, residual variation is O(r) (< 5 meV).
      self.assertLess(abs(energies[1e-4] - energies[1e-3]), 5.0)

      # Spatial exchange parity must be strictly odd (p_e = -1, odd_e = 1).
      obs_fn = observables.make_spatial_exchange_parity(
          net.apply, ns, ndim=2, species='e'
      )
      out = obs_fn(params, data)
      self.assertAlmostEqual(float(out['p_e']), -1.0, places=12)
      self.assertAlmostEqual(float(out['odd_e']), 1.0, places=12)

  def test_checkpoint_float_tolerance_for_cross_blas_pair_gaussians(self):
    """Checks checkpoint.restore tolerates 1e-11 BLAS jitter but rejects 1e-3 or mode mismatch."""
    cfg = base_config.resolve(
        intralayer_exciton.build_preset_config(
            'rk_biexciton_2e2h', hidden_dims=((8, 4),), determinants=2
        )
    )
    nspins = tuple(cfg.system.electrons)
    lat = np.asarray(cfg.system.lattice, dtype=np.float64)
    fl = pbc_feature_layer.make_pbc_feature_layer(
        natoms=1, nspins=nspins, ndim=2, **dict(cfg.network.make_feature_layer_kwargs)
    )
    env = pbc_envelopes.make_multiwave_envelope(
        pbc_envelopes.make_kpoints(lat, nspins, ndim=2),
        **dict(cfg.network.make_envelope_kwargs),
    )
    net = networks.make_fermi_net(
        nspins,
        jnp.ones((1,), dtype=jnp.float32),
        ndim=2,
        lattice=lat,
        determinants=cfg.network.determinants,
        envelope=env,
        feature_layer=fl,
        jastrow=cfg.network.jastrow,
        jastrow_kwargs=dict(cfg.network.jastrow_kwargs),
        full_det=cfg.network.full_det,
        spatial_exchange_symmetrize=cfg.network.spatial_exchange_symmetrize,
        **dict(cfg.network.ferminet),
    )
    layout = networks.agp_checkpoint_layout(nspins, net.options)
    self.assertEqual(layout['spatial_exchange_symmetrize'], 'eh_singlet')

    n_dev = jax.local_device_count()
    dummy_data = networks.FermiNetData(
        positions=np.zeros((n_dev, 2, 8), dtype=np.float32),
        spins=np.zeros((n_dev, 2, 4), dtype=np.float32),
        atoms=np.zeros((n_dev, 2, 1, 2), dtype=np.float32),
        charges=np.ones((n_dev, 2, 1), dtype=np.float32),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      path = checkpoint.save(
          tmpdir, 0, dummy_data, {'agp': []}, None, np.ones((n_dev, 4)), agp_layout=layout
      )
      # 1e-11 cross-BLAS jitter must pass.
      pg_keys = sorted(layout['agp_geminal_residual']['pair_gaussians'].keys())
      self.assertIn('0_2', pg_keys)
      jittered = copy.deepcopy(layout)
      jittered['agp_geminal_residual']['pair_gaussians'][pg_keys[0]]['weights'][0] += 1e-11
      checkpoint.restore(path, expected_agp_layout=jittered)

      # 1e-3 physics parameter shift must fail.
      shifted = copy.deepcopy(layout)
      shifted['agp_geminal_residual']['pair_gaussians'][pg_keys[0]]['weights'][0] += 1e-3
      with self.assertRaises(ValueError):
        checkpoint.restore(path, expected_agp_layout=shifted)

      # Spatial exchange projection mismatch must fail.
      wrong_sym = copy.deepcopy(layout)
      wrong_sym['spatial_exchange_symmetrize'] = 'e_singlet'
      with self.assertRaises(ValueError):
        checkpoint.restore(path, expected_agp_layout=wrong_sym)

  def test_consistency_guards_and_strict_parameter_validation(self):
    """Rejects partial lattice edits, 2-ch spin exchange, bad charges, and fractional ints."""
    for kind in ('system', 'features', 'hamiltonian', 'projection', 'charge'):
      cfg = intralayer_exciton.build_preset_config(
          'rk_1e1h', use_agp_residual=False
      )
      if kind == 'system':
        cfg.system.lattice = 1.5 * cfg.system.lattice
      elif kind == 'features':
        cfg.network.make_feature_layer_kwargs.lattice = 1.5 * cfg.system.lattice
      elif kind == 'hamiltonian':
        cfg.system.make_local_energy_kwargs.lattice = 1.5 * cfg.system.lattice
      elif kind == 'projection':
        cfg.network.spatial_exchange_symmetrize = 'e_triplet'
      elif kind == 'charge':
        cfg.system.make_local_energy_kwargs.block_charges = (-1.0, -1.0)
      with self.assertRaises(ValueError, msg=f'expected ValueError for {kind}'):
        base_config.resolve(cfg)

    for bad_kw in (
        dict(n_interlayer_pairs=3.8),
        dict(supercell_matrix=((2.9, 0), (0, 2))),
        dict(rk_ewald_gmax=3.5),
        dict(rk_ewald_gmax=0),
        dict(mass_e=-1.0),
        dict(n_doped_electrons=2.5),
    ):
      with self.assertRaises(ValueError, msg=f'expected ValueError for {bad_kw}'):
        intralayer_exciton.build_preset_config(
            'rk_ct_moire', use_agp_residual=False, **bad_kw
        )

  def test_trion_madelung_helper_with_zero_and_none_screening_length(self):
    """Matches hamiltonian precedence when screening_length is 0.0 or None alongside r_star."""
    cfg = intralayer_exciton.build_preset_config(
        'rk_trion_2e1h', use_agp_residual=False
    )
    ref = intralayer_exciton.trion_binding_energy_mev(0.0, 0.0, cfg)
    cfg.system.make_local_energy_kwargs.screening_length = 0.0
    self.assertAlmostEqual(
        intralayer_exciton.trion_binding_energy_mev(0.0, 0.0, cfg),
        ref,
        places=6,
    )
    cfg.system.make_local_energy_kwargs.screening_length = None
    self.assertAlmostEqual(
        intralayer_exciton.trion_binding_energy_mev(0.0, 0.0, cfg),
        ref,
        places=6,
    )
    cfg.system.make_local_energy_kwargs.screening_length = 1.0
    with self.assertRaises(ValueError):
      intralayer_exciton.trion_binding_energy_mev(0.0, 0.0, cfg)

  def test_get_config_typed_placeholders_and_x64_float32_mcmc(self):
    """Verifies typed CLI placeholders across all presets and x64+f32 walker dtype parity."""
    for name in intralayer_exciton.PRESET_NAMES:
      cfg = intralayer_exciton.get_config(name)
      self.assertIs(cfg.system.exciton.get_type('supercell_matrix'), tuple)
      self.assertIs(cfg.system.exciton.get_type('v_e_mev'), float)
      self.assertIs(cfg.system.exciton.get_type('mass_h_intra'), float)
      if name == 'rk_1e1h':
        cfg.system.exciton.box_length_nm = 30.0
      elif name == 'two_sheet_mixed_probe':
        cfg.system.exciton.mass_h_intra = 0.7
        cfg.system.exciton.r_star_other_nm = 5.2
      cfg = base_config.resolve(base_config.resolve(cfg))
      le = cfg.system.make_local_energy_kwargs
      np.testing.assert_allclose(cfg.system.lattice, le.lattice)
      np.testing.assert_allclose(
          cfg.system.lattice, cfg.network.make_feature_layer_kwargs.lattice
      )

    with jax.enable_x64():
      for lat in (None, np.eye(2, dtype=np.float64) * 5.0):
        x = jnp.ones((4, 4), dtype=jnp.float32)
        data = networks.FermiNetData(
            positions=x, spins=x[:, ::2], atoms=x[:, :2], charges=x[:, :1]
        )
        step = mcmc.make_mcmc_step(
            lambda p, pos, *args: jnp.zeros(pos.shape[0], pos.dtype),
            4,
            steps=4,
            ndim=2,
            nspins=(1, 1),
            lattice=lat,
            multiscale_pair_mcmc=True,
            pair_select_radius=2.0,
        )
        out = step(
            {}, data, jax.random.PRNGKey(7), jnp.ones(4, dtype=jnp.float32)
        )[0]
        self.assertEqual(out.positions.dtype, jnp.float32)

  def test_pure_rel_or_com_schedule_rejected_and_four_width_ckpt_resume(self):
    """Rejects pure rel/COM schedules and resumes 4-width checkpoints into 1-width/pair samplers."""
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg_bad = intralayer_exciton.build_preset_config(
          'rk_1e1h',
          use_agp_residual=False,
          hidden_dims=((8, 4),),
          determinants=2,
          batch_size=4,
          iterations=1,
      )
      cfg_bad.optim.optimizer = 'adam'
      cfg_bad.mcmc.burn_in = 0
      cfg_bad.mcmc.steps = 1
      cfg_bad.mcmc.rel_move_prob = 1.0
      cfg_bad.mcmc.com_move_prob = 0.0
      cfg_bad.mcmc.unpaired_move_prob = 0.0
      cfg_bad.log.save_path = os.path.join(tmpdir, 'bad')
      with self.assertRaises(ValueError):
        train.train(cfg_bad)

      # Save a 4-width multiscale checkpoint and resume into ordinary 1-width sampler.
      cfg_ms = intralayer_exciton.build_preset_config(
          'rk_1e1h',
          use_agp_residual=False,
          hidden_dims=((8, 4),),
          determinants=2,
          batch_size=4,
          iterations=1,
      )
      cfg_ms.optim.optimizer = 'adam'
      cfg_ms.mcmc.burn_in = 0
      cfg_ms.mcmc.steps = 1
      cfg_ms.log.save_path = os.path.join(tmpdir, 'ms_run')
      cfg_ms.log.save_frequency = 0
      train.train(cfg_ms)

      cfg_std = intralayer_exciton.build_preset_config(
          'rk_1e1h',
          use_agp_residual=False,
          hidden_dims=((8, 4),),
          determinants=2,
          batch_size=4,
          iterations=2,
      )
      cfg_std.optim.optimizer = 'adam'
      cfg_std.mcmc.burn_in = 0
      cfg_std.mcmc.steps = 1
      cfg_std.mcmc.multiscale_pair_mcmc = False
      cfg_std.log.save_path = os.path.join(tmpdir, 'ms_run')
      cfg_std.log.restore_path = os.path.join(tmpdir, 'ms_run')
      cfg_std.log.save_frequency = 0
      train.train(cfg_std)

  def test_two_sheet_mixed_probe_spin_balanced_holes_and_e_singlet(self):
    """Ensures unpolarized mixed probe balances hole spins so n_host=1 is even (+1) under P_e."""
    for n_host in (1, 2, 3, 4):
      cfg = intralayer_exciton.build_preset_config(
          'two_sheet_mixed_probe',
          n_interlayer_pairs=n_host,
          spin_polarized=False,
          use_agp_residual=False,
      )
      ns = tuple(cfg.system.electrons)
      self.assertEqual(len(ns), 6)
      # Total spin-up holes must equal spin-up electrons (and same for spin-down).
      self.assertEqual(ns[2] + ns[4], ns[0])
      self.assertEqual(ns[3] + ns[5], ns[1])
      if n_host == 1:
        self.assertEqual(ns, (1, 1, 1, 0, 0, 1))
        self.assertEqual(cfg.network.spatial_exchange_symmetrize, 'e_singlet')
      else:
        self.assertIsNone(cfg.network.spatial_exchange_symmetrize)

    # At neural_init_scale=0, the unprojected 4-body (1,1,1,0,0,1) AGP must
    # have exact +1.0 electron-exchange parity (zero cancellation under e_singlet).
    cfg1 = intralayer_exciton.build_preset_config(
        'two_sheet_mixed_probe',
        d_nm=0.65,
        n_interlayer_pairs=1,
        spin_polarized=False,
        hidden_dims=((16, 4),),
        determinants=2,
        rk_ewald_gmax=8,
        supercell_matrix=((2, 0), (0, 2)),
    )
    cfg1 = base_config.resolve(cfg1)
    nspins = tuple(cfg1.system.electrons)
    lat = np.asarray(cfg1.system.lattice, dtype=np.float64)
    fl = pbc_feature_layer.make_pbc_feature_layer(
        natoms=1, nspins=nspins, ndim=2, **dict(cfg1.network.make_feature_layer_kwargs)
    )
    env = pbc_envelopes.make_multiwave_envelope(
        pbc_envelopes.make_kpoints(lat, nspins, ndim=2),
        **dict(cfg1.network.make_envelope_kwargs),
    )
    fn_zero = copy.deepcopy(dict(cfg1.network.ferminet))
    fn_zero['agp_geminal_residual'] = dict(fn_zero['agp_geminal_residual'])
    fn_zero['agp_geminal_residual']['neural_init_scale'] = 0.0
    net_zero = networks.make_fermi_net(
        nspins,
        jnp.ones((1,), dtype=jnp.float32),
        ndim=2,
        lattice=lat,
        determinants=cfg1.network.determinants,
        envelope=env,
        feature_layer=fl,
        jastrow=cfg1.network.jastrow,
        jastrow_kwargs=dict(cfg1.network.jastrow_kwargs),
        full_det=cfg1.network.full_det,
        spatial_exchange_symmetrize=None,
        **fn_zero,
    )
    p0 = net_zero.init(jax.random.PRNGKey(42))
    obs_fn = jax.vmap(
        observables.make_spatial_exchange_parity(
            net_zero.apply, nspins, ndim=2, species='e'
        ),
        in_axes=(None, 0),
    )
    pos = jax.random.uniform(jax.random.PRNGKey(0), (32, 8), dtype=jnp.float32) * 80.0
    data = networks.FermiNetData(
        positions=pos,
        spins=jnp.zeros((32, 4), dtype=jnp.float32),
        atoms=jnp.zeros((32, 1, 2), dtype=jnp.float32),
        charges=jnp.ones((32, 1), dtype=jnp.float32),
    )
    par = obs_fn(p0, data)
    self.assertAlmostEqual(float(jnp.mean(par['p_e'])), 1.0, places=5)
    self.assertAlmostEqual(float(jnp.mean(par['odd_e'])), 0.0, places=5)


if __name__ == '__main__':
  absltest.main()
