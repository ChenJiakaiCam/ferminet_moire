# Copyright 2026 DeepMind Technologies Limited.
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

"""Unit tests for 2D-periodic bilayer Ewald and dual-gate metallic screening."""

import inspect
import math
import warnings

from absl import flags as absl_flags
from absl.testing import absltest
from absl.testing import parameterized
from ferminet import base_config
from ferminet import networks
from ferminet.configs import WSe2WS2_MoSe2_vh13_ve13_3shell_scaled
from ferminet.moire import ewald as moire_ewald
from ferminet.moire import geometry
from ferminet.moire import hamiltonian as moire_hamiltonian
from ferminet.moire import uhf_pretrain
import jax
import jax.numpy as jnp
from ml_collections import config_flags
import numpy as np
from scipy import special as scipy_special


def _bessel_dual_gate_potential(
    rho: float,
    z1: float,
    z2: float,
    d_total: float,
    eps_eff: float,
    eta: float,
    n_modes: int = 80,
) -> float:
  """Independent real-space waveguide Green's function (no Ewald / G-sum)."""
  d_eff = eta * d_total
  z1_eff = eta * z1
  z2_eff = eta * z2
  if rho > 0.15 * d_eff:
    # Exponentially convergent Bessel-K0 series for moderate/large rho.
    m = np.arange(1, n_modes + 1, dtype=np.float64)
    arg = m * np.pi * rho / d_eff
    mask = arg < 60.0
    m = m[mask]
    arg = arg[mask]
    terms = (
        np.sin(m * np.pi * z1 / d_total)
        * np.sin(m * np.pi * z2 / d_total)
        * scipy_special.k0(arg)
    )
    return float((4.0 / (eps_eff * d_eff)) * np.sum(terms))

  # At small rho, evaluate image series directly with Euler-Maclaurin / digamma
  # tail (exact for rho == 0 and small rho).
  dz_m = abs(z1_eff - z2_eff)
  dz_p = z1_eff + z2_eff
  n_cut = 60
  val = 0.0
  if rho == 0.0 and dz_m == 0.0:
    # Smooth part G_gated(0) - 1/(eps_eff * rho): exact digamma closed form.
    frac = z1 / d_total
    return float(
        (
            2.0 * np.euler_gamma
            + scipy_special.digamma(frac)
            + scipy_special.digamma(1.0 - frac)
        )
        / (2.0 * eps_eff * d_eff)
    )
  val += 1.0 / math.sqrt(rho * rho + dz_m * dz_m)
  val -= 1.0 / math.sqrt(rho * rho + dz_p * dz_p)
  for n in range(1, n_cut + 1):
    two_nd = 2.0 * n * d_eff
    val += 1.0 / math.sqrt(rho * rho + (two_nd + dz_m) ** 2)
    val += 1.0 / math.sqrt(rho * rho + (two_nd - dz_m) ** 2)
    val -= 1.0 / math.sqrt(rho * rho + (two_nd + dz_p) ** 2)
    val -= 1.0 / math.sqrt(rho * rho + (two_nd - dz_p) ** 2)
  # Analytic O(1/n^3) tail remainder for n > n_cut:
  # sum_{n > N} [1/(2nD+dz_m) + 1/(2nD-dz_m) - 1/(2nD+dz_p) - 1/(2nD-dz_p)]
  # = (1/(2D)) * [2*dz_m^2 - 2*dz_p^2] / (4 D^2) * sum_{n>N} 1/n^3
  # Exact tail via digamma:
  # sum_{n=N+1}^inf [1/(n + a) - 1/(n + b)] = psi(N+1+b) - psi(N+1+a).
  a1 = dz_m / (2.0 * d_eff)
  a2 = -dz_m / (2.0 * d_eff)
  b1 = dz_p / (2.0 * d_eff)
  b2 = -dz_p / (2.0 * d_eff)
  m0 = n_cut + 1.0
  tail_0 = (
      scipy_special.digamma(m0 + b1)
      - scipy_special.digamma(m0 + a1)
      + scipy_special.digamma(m0 + b2)
      - scipy_special.digamma(m0 + a2)
  ) / (2.0 * d_eff)
  return float((val + tail_0) / eps_eff)


def _realspace_periodic_dual_gate_energy(
    lattice: np.ndarray,
    pos_e: np.ndarray,
    pos_h: np.ndarray,
    *,
    d: float,
    d_b: float,
    d_t: float,
    eps_eff: float,
    eta: float = 1.0,
    same_charge_valleys: bool = False,
    n_cells: int = 12,
) -> float:
  """Brute-force real-space periodic sum of the dual-gate waveguide Green's fn."""
  d_total = d_b + d + d_t
  z_e = d_b
  z_h = d_b + d
  s12 = 1.0 if same_charge_valleys else -1.0

  g1, g2 = np.meshgrid(
      np.arange(-n_cells, n_cells + 1),
      np.arange(-n_cells, n_cells + 1),
      indexing='ij',
  )
  shifts = np.stack([g1.ravel(), g2.ravel()], axis=-1) @ lattice.T
  is_zero_shift = (g1.ravel() == 0) & (g2.ravel() == 0)

  def _pair_sum(p1, p2, z1, z2, same_species):
    total = 0.0
    n1, n2 = len(p1), len(p2)
    for i in range(n1):
      for j in range(n2):
        diff = p1[i] - p2[j]
        for s_idx, sh in enumerate(shifts):
          rvec = diff + sh
          rho = float(np.hypot(rvec[0], rvec[1]))
          if same_species and i == j and is_zero_shift[s_idx]:
            # Self-image energy at rho=0, z1=z2.
            total += _bessel_dual_gate_potential(
                0.0, z1, z2, d_total, eps_eff, eta
            )
          else:
            total += _bessel_dual_gate_potential(
                rho, z1, z2, d_total, eps_eff, eta
            )
    return 0.5 * total if same_species else total

  u_ee = _pair_sum(pos_e, pos_e, z_e, z_e, same_species=True)
  u_hh = _pair_sum(pos_h, pos_h, z_h, z_h, same_species=True)
  u_eh = s12 * _pair_sum(pos_e, pos_h, z_e, z_h, same_species=False)
  return float(u_ee + u_hh + u_eh)


def _method_of_images_parry_reference(
    lattice: np.ndarray,
    pos_e: np.ndarray,
    pos_h: np.ndarray,
    *,
    d: float,
    d_b: float,
    d_t: float,
    eps_eff: float,
    eta: float = 1.0,
    same_charge_valleys: bool = False,
    n_images: int = 60,
) -> float:
  """Explicit method-of-images reference summing Parry planes z_img."""
  d_eff = eta * d
  d_b_eff = eta * d_b
  d_t_eff = eta * d_t
  d_tot_eff = d_b_eff + d_eff + d_t_eff
  z_e = d_b_eff
  z_h = d_b_eff + d_eff
  s12 = 1.0 if same_charge_valleys else -1.0
  n_e = len(pos_e)
  n_h = len(pos_h)
  area = float(abs(np.linalg.det(lattice)))

  def _parry_plane_zero_mean(p1, p2, sep, same_species):
    # Evaluates zero-mean Parry sum of +1/sqrt(r^2 + sep^2) across (p1, p2).
    if len(p1) == 0 or len(p2) == 0:
      return 0.0
    if same_species and sep == 0.0:
      ew = moire_ewald.BilayerEwaldSum(
          lattice=lattice,
          nspins=(len(p1), 0),
          interlayer_distance=0.0,
          dielectric_constant=1.0,
          ewald_gmax=40,
          nlatvec=2,
          include_capacitor=False,
          allow_charged_capacitor=True,
      )
      return float(ew.energy(jnp.asarray(p1, dtype=jnp.float64)))
    ew = moire_ewald.BilayerEwaldSum(
        lattice=lattice,
        nspins=(len(p1), len(p2)),
        interlayer_distance=sep,
        dielectric_constant=1.0,
        ewald_gmax=40,
        nlatvec=2,
        include_capacitor=False,
        allow_charged_capacitor=True,
        same_charge_valleys=True,
    )
    _, _, u12 = ew.components(
        jnp.asarray(p1, dtype=jnp.float64),
        jnp.asarray(p2, dtype=jnp.float64),
    )
    return 0.5 * float(u12) if same_species else float(u12)

  # Image series for potential of unit charge at z' evaluated at z:
  # + at z' + 2nD (n in Z), - at -z' + 2nD (n in Z).
  def _pair_images(p1, p2, z1, z2, same_species):
    if len(p1) == 0 or len(p2) == 0:
      return 0.0
    total = _parry_plane_zero_mean(p1, p2, abs(z1 - z2), same_species)
    total -= _parry_plane_zero_mean(p1, p2, z1 + z2, same_species)
    for n in range(1, n_images + 1):
      two_nd = 2.0 * n * d_tot_eff
      total += _parry_plane_zero_mean(
          p1, p2, abs(two_nd + z1 - z2), same_species
      )
      total += _parry_plane_zero_mean(
          p1, p2, abs(two_nd - z1 + z2), same_species
      )
      total -= _parry_plane_zero_mean(
          p1, p2, abs(two_nd + z1 + z2), same_species
      )
      total -= _parry_plane_zero_mean(
          p1, p2, abs(two_nd - z1 - z2), same_species
      )
    return total

  u_ee_zm = _pair_images(pos_e, pos_e, z_e, z_e, True)
  u_hh_zm = _pair_images(pos_h, pos_h, z_h, z_h, True)
  u_eh_zm = s12 * _pair_images(pos_e, pos_h, z_e, z_h, False)

  # Add exact G=0 capacitance matrix:
  c_ee = (4.0 * np.pi / area) * z_e * (d_tot_eff - z_e) / d_tot_eff
  c_hh = (4.0 * np.pi / area) * z_h * (d_tot_eff - z_h) / d_tot_eff
  c_eh = (4.0 * np.pi / area) * z_e * (d_tot_eff - z_h) / d_tot_eff
  u_g0 = 0.5 * c_ee * n_e**2 + 0.5 * c_hh * n_h**2 + s12 * c_eh * n_e * n_h
  return float((u_ee_zm + u_hh_zm + u_eh_zm + u_g0) / eps_eff)


class MoireDualGateEwaldTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._x64_prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    self.prim_lat = geometry.triangular_lattice(10.0)
    self.sim_lat = self.prim_lat @ np.array([[3, 0], [0, 3]], dtype=np.float64)
    rng = np.random.default_rng(2026)
    frac_e = rng.uniform(0.05, 0.95, size=(2, 2))
    frac_h = rng.uniform(0.05, 0.95, size=(2, 2))
    self.pos_e = frac_e @ self.sim_lat.T
    self.pos_h = frac_h @ self.sim_lat.T
    self.pos_all = jnp.asarray(
        np.concatenate([self.pos_e, self.pos_h], axis=0), dtype=jnp.float64
    )

  def tearDown(self):
    jax.config.update('jax_enable_x64', self._x64_prev)
    super().tearDown()

  def test_backward_compatibility_when_include_gates_false(self):
    ew_default = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(1, 1, 1, 1),
        interlayer_distance=2.0,
        dielectric_constant=5.7,
        ewald_gmax=30,
        nlatvec=1,
    )
    ew_explicit_false = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(1, 1, 1, 1),
        interlayer_distance=2.0,
        dielectric_constant=5.7,
        ewald_gmax=30,
        nlatvec=1,
        include_gates=False,
        gate_distance=50.0,
    )
    ew_ignored_asym = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(1, 1, 1, 1),
        interlayer_distance=2.0,
        dielectric_constant=5.7,
        ewald_gmax=30,
        nlatvec=1,
        include_gates=False,
        gate_distance_bottom=10.0,
        gate_distance_top=20.0,
    )
    e_def = float(ew_default.energy(self.pos_all))
    e_false = float(ew_explicit_false.energy(self.pos_all))
    e_asym = float(ew_ignored_asym.energy(self.pos_all))
    self.assertEqual(e_def, e_false)
    self.assertEqual(e_def, e_asym)
    self.assertEqual(ew_default.self_image_energy, 0.0)
    self.assertIsNone(ew_default.total_gate_distance)
    np.testing.assert_array_equal(
        np.asarray(ew_default.gpoints), np.asarray(ew_explicit_false.gpoints)
    )
    np.testing.assert_array_equal(
        np.asarray(ew_default.gweight_coplanar),
        np.asarray(ew_explicit_false.gweight_coplanar),
    )

    # Ungated charged capacitor guard must still raise when include_gates=False.
    with self.assertRaises(ValueError):
      moire_ewald.BilayerEwaldSum(
          lattice=self.sim_lat,
          nspins=(2, 1),
          interlayer_distance=2.0,
          dielectric_constant=5.7,
          include_capacitor=True,
          allow_charged_capacitor=False,
          include_gates=False,
      )

  @parameterized.named_parameters(
      ('neutral_sym_iso', (2, 2), 1.5, 8.0, 8.0, 4.5, None, None, False),
      ('neutral_asym_iso', (2, 2), 1.5, 6.0, 15.0, 4.5, None, None, False),
      ('charged_eh_asym', (2, 1), 1.5, 6.0, 15.0, 4.5, None, None, False),
      ('single_layer_asym', (2, 0), 1.5, 6.0, 15.0, 4.5, None, None, False),
      ('same_charge_sep_asym', (2, 1), 1.5, 6.0, 15.0, 4.5, None, None, True),
      ('coplanar_opp_asym', (2, 2), 0.0, 6.0, 15.0, 4.5, None, None, False),
      ('coplanar_same_asym', (2, 2), 0.0, 6.0, 15.0, 4.5, None, None, True),
      ('neutral_asym_hbn', (2, 2), 1.5, 6.0, 15.0, 5.7, 6.9, 3.8, False),
      ('charged_asym_hbn', (2, 1), 1.5, 6.0, 15.0, 5.7, 6.9, 3.8, False),
  )
  def test_matches_realspace_bessel_and_image_references(
      self,
      nspins,
      d,
      d_b,
      d_t,
      eps_r,
      eps_par,
      eps_perp,
      same_charge,
  ):
    n_e, n_h = nspins
    pe = self.pos_e[:n_e]
    ph = self.pos_h[:n_h]
    coords = jnp.asarray(
        np.concatenate([pe, ph], axis=0) if n_h > 0 else pe,
        dtype=jnp.float64,
    )
    ew = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=nspins,
        interlayer_distance=d,
        dielectric_constant=eps_r,
        ewald_gmax=45,
        nlatvec=2,
        include_capacitor=True,
        allow_charged_capacitor=False,
        same_charge_valleys=same_charge,
        include_gates=True,
        gate_distance_bottom=d_b,
        gate_distance_top=d_t,
        dielectric_constant_parallel=eps_par,
        dielectric_constant_perp=eps_perp,
    )
    e_ew = float(ew.energy(coords))

    eps_eff = (
        math.sqrt(eps_par * eps_perp) if eps_par is not None else float(eps_r)
    )
    eta = math.sqrt(eps_par / eps_perp) if eps_par is not None else 1.0
    e_real = _realspace_periodic_dual_gate_energy(
        self.sim_lat,
        pe,
        ph,
        d=d,
        d_b=d_b,
        d_t=d_t,
        eps_eff=eps_eff,
        eta=eta,
        same_charge_valleys=same_charge,
        n_cells=10,
    )
    e_img = _method_of_images_parry_reference(
        self.sim_lat,
        pe,
        ph,
        d=d,
        d_b=d_b,
        d_t=d_t,
        eps_eff=eps_eff,
        eta=eta,
        same_charge_valleys=same_charge,
        n_images=55,
    )
    self.assertAlmostEqual(e_ew, e_real, delta=1e-12)
    # _method_of_images_parry_reference sums ~220 ungated Parry planes (each
    # using ungated _GWEIGHT_TOL = 1e-12), so allow 1e-11 vs e_img.
    self.assertAlmostEqual(e_ew, e_img, delta=1e-11)

  def test_three_valley_six_channel_coplanar_gated_matches_realspace(self):
    rng = np.random.default_rng(77)
    coords_np = rng.uniform(0.05, 0.95, size=(5, 2)) @ self.sim_lat.T
    coords = jnp.asarray(coords_np, dtype=jnp.float64)
    ew_6ch = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(1, 1, 1, 1, 1, 0),
        interlayer_distance=0.0,
        dielectric_constant=5.7,
        ewald_gmax=45,
        nlatvec=2,
        include_capacitor=True,
        same_charge_valleys=True,
        include_gates=True,
        gate_distance_bottom=6.0,
        gate_distance_top=14.0,
        dielectric_constant_parallel=6.9,
        dielectric_constant_perp=3.8,
    )
    ew_2ch = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(3, 2),
        interlayer_distance=0.0,
        dielectric_constant=5.7,
        ewald_gmax=45,
        nlatvec=2,
        include_capacitor=True,
        same_charge_valleys=True,
        include_gates=True,
        gate_distance_bottom=6.0,
        gate_distance_top=14.0,
        dielectric_constant_parallel=6.9,
        dielectric_constant_perp=3.8,
    )
    e_6ch = float(ew_6ch.energy(coords))
    e_2ch = float(ew_2ch.energy(coords))
    e_real = _realspace_periodic_dual_gate_energy(
        self.sim_lat,
        coords_np,
        np.zeros((0, 2)),
        d=0.0,
        d_b=6.0,
        d_t=14.0,
        eps_eff=math.sqrt(6.9 * 3.8),
        eta=math.sqrt(6.9 / 3.8),
        same_charge_valleys=True,
        n_cells=10,
    )
    self.assertAlmostEqual(e_6ch, e_2ch, delta=1e-14)
    self.assertAlmostEqual(e_6ch, e_real, delta=1e-12)

  @parameterized.named_parameters(
      ('neutral_cap_true', (2, 2), True, False, 6.0, 15.0),
      ('neutral_cap_false', (2, 2), False, False, 6.0, 15.0),
      ('charged_cap_true', (2, 1), True, False, 6.0, 15.0),
      ('charged_cap_false', (2, 1), False, False, 6.0, 15.0),
      ('same_charge_cap_true', (2, 1), True, True, 6.0, 15.0),
      ('close_gates_0p5aM', (2, 2), True, False, 5.0, 5.0),
  )
  def test_alpha_independence(
      self, nspins, include_capacitor, same_charge, d_b, d_t
  ):
    n_e, n_h = nspins
    coords = jnp.asarray(
        np.concatenate([self.pos_e[:n_e], self.pos_h[:n_h]], axis=0),
        dtype=jnp.float64,
    )
    ew_base = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=nspins,
        interlayer_distance=1.5,
        dielectric_constant=5.7,
        ewald_gmax=60,
        nlatvec=3,
        include_capacitor=include_capacitor,
        same_charge_valleys=same_charge,
        include_gates=True,
        gate_distance_bottom=d_b,
        gate_distance_top=d_t,
        dielectric_constant_parallel=6.9,
        dielectric_constant_perp=3.8,
    )
    alpha0 = ew_base.alpha
    energies = [float(ew_base.energy(coords))]
    for factor in (0.5, 1.5, 2.0):
      ew_alt = moire_ewald.BilayerEwaldSum(
          lattice=self.sim_lat,
          nspins=nspins,
          interlayer_distance=1.5,
          dielectric_constant=5.7,
          ewald_gmax=60,
          nlatvec=3,
          alpha=factor * alpha0,
          include_capacitor=include_capacitor,
          same_charge_valleys=same_charge,
          include_gates=True,
          gate_distance_bottom=d_b,
          gate_distance_top=d_t,
          dielectric_constant_parallel=6.9,
          dielectric_constant_perp=3.8,
      )
      energies.append(float(ew_alt.energy(coords)))
    self.assertLess(max(energies) - min(energies), 1e-12)

  def test_large_gate_distance_limit_and_no_overflow(self):
    # Neutral bilayer: cap=True approaches ungated cap=True at exact O(1/D_g)
    # rate (2*pi*d^2 / (eps*A*D_g)) * N^2; cap=False matches ungated cap=False
    # exponentially fast. Also verifies zero NaN/overflow at G*D_g >> 710.
    d = 1.5
    eps = 4.5
    area = float(abs(np.linalg.det(self.sim_lat)))
    ew_ungated_cap = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(2, 2),
        interlayer_distance=d,
        dielectric_constant=eps,
        ewald_gmax=35,
        nlatvec=1,
        include_capacitor=True,
    )
    ew_ungated_nocap = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(2, 2),
        interlayer_distance=d,
        dielectric_constant=eps,
        ewald_gmax=35,
        nlatvec=1,
        include_capacitor=False,
    )
    e_ug_cap = float(ew_ungated_cap.energy(self.pos_all))
    e_ug_nocap = float(ew_ungated_nocap.energy(self.pos_all))

    d_far = 1.0e5
    ew_far_cap = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(2, 2),
        interlayer_distance=d,
        dielectric_constant=eps,
        ewald_gmax=35,
        nlatvec=1,
        include_capacitor=True,
        include_gates=True,
        gate_distance=d_far,
    )
    ew_far_nocap = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(2, 2),
        interlayer_distance=d,
        dielectric_constant=eps,
        ewald_gmax=35,
        nlatvec=1,
        include_capacitor=False,
        include_gates=True,
        gate_distance=d_far,
    )
    e_far_cap = float(ew_far_cap.energy(self.pos_all))
    e_far_nocap = float(ew_far_nocap.energy(self.pos_all))
    self.assertTrue(np.isfinite(e_far_cap))
    self.assertTrue(np.isfinite(e_far_nocap))
    # Ungated uses _GWEIGHT_TOL=1e-12 while gated uses _GATE_GWEIGHT_TOL=1e-15.
    self.assertAlmostEqual(e_far_nocap, e_ug_nocap, delta=1e-11)
    expected_cap_shift = -(2.0 * np.pi * d * d / (eps * area * (2.0 * d_far + d))) * 4.0
    self.assertAlmostEqual(e_far_cap - e_ug_cap, expected_cap_shift, delta=1e-11)

  def test_single_gate_inf_limit_matches_large_finite_top_gate(self):
    ew_inf = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(2, 1),
        interlayer_distance=1.5,
        dielectric_constant=4.5,
        ewald_gmax=45,
        nlatvec=2,
        include_capacitor=False,
        include_gates=True,
        gate_distance_bottom=6.0,
        gate_distance_top=math.inf,
    )
    ew_huge = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(2, 1),
        interlayer_distance=1.5,
        dielectric_constant=4.5,
        ewald_gmax=45,
        nlatvec=2,
        include_capacitor=False,
        include_gates=True,
        gate_distance_bottom=6.0,
        gate_distance_top=1.0e5,
    )
    coords = jnp.asarray(
        np.concatenate([self.pos_e[:2], self.pos_h[:1]], axis=0),
        dtype=jnp.float64,
    )
    self.assertAlmostEqual(
        float(ew_inf.energy(coords)), float(ew_huge.energy(coords)), delta=1e-12
    )
    self.assertAlmostEqual(
        ew_inf.self_image_energy_e, -1.0 / (4.0 * 4.5 * 6.0), delta=1e-15
    )
    self.assertAlmostEqual(
        ew_inf.self_image_energy_h, -1.0 / (4.0 * 4.5 * 7.5), delta=1e-15
    )

  def test_isolated_self_image_energy_and_exciton_cancellation(self):
    large_lat = geometry.triangular_lattice(220.0)
    d, d_b, d_t = 2.0, 6.0, 10.0
    eps_par, eps_perp = 6.9, 3.8
    ew_e = moire_ewald.BilayerEwaldSum(
        lattice=large_lat,
        nspins=(1, 0),
        interlayer_distance=d,
        include_capacitor=True,
        include_gates=True,
        gate_distance_bottom=d_b,
        gate_distance_top=d_t,
        dielectric_constant_parallel=eps_par,
        dielectric_constant_perp=eps_perp,
        ewald_gmax=140,
        nlatvec=1,
    )
    ew_h = moire_ewald.BilayerEwaldSum(
        lattice=large_lat,
        nspins=(0, 1),
        interlayer_distance=d,
        include_capacitor=True,
        include_gates=True,
        gate_distance_bottom=d_b,
        gate_distance_top=d_t,
        dielectric_constant_parallel=eps_par,
        dielectric_constant_perp=eps_perp,
        ewald_gmax=140,
        nlatvec=1,
    )
    ew_eh = moire_ewald.BilayerEwaldSum(
        lattice=large_lat,
        nspins=(1, 1),
        interlayer_distance=d,
        include_capacitor=True,
        include_gates=True,
        gate_distance_bottom=d_b,
        gate_distance_top=d_t,
        dielectric_constant_parallel=eps_par,
        dielectric_constant_perp=eps_perp,
        ewald_gmax=140,
        nlatvec=1,
    )
    e1 = float(ew_e.energy(jnp.zeros((2,), dtype=jnp.float64)))
    h1 = float(ew_h.energy(jnp.zeros((2,), dtype=jnp.float64)))
    self.assertAlmostEqual(e1, ew_e.self_image_energy_e, delta=1e-11)
    self.assertAlmostEqual(h1, ew_h.self_image_energy_h, delta=1e-11)
    rho = 3.0
    eh = float(ew_eh.energy(jnp.array([0.0, 0.0, rho, 0.0], dtype=jnp.float64)))
    v_eh_isolated = -_bessel_dual_gate_potential(
        rho,
        d_b,
        d_b + d,
        d_b + d + d_t,
        math.sqrt(eps_par * eps_perp),
        math.sqrt(eps_par / eps_perp),
    )
    self.assertAlmostEqual(eh - e1 - h1, v_eh_isolated, delta=1e-10)

  def test_crommie_6x3_device_no_warning_and_close_gate_warns(self):
    # Realistic Crommie D1/D2 6x3 supercell: a_M = 8 nm (151.18 Bohr),
    # d = 2 nm (37.79 Bohr), d_b = d_t = 5 nm (94.49 Bohr).
    prim = geometry.triangular_lattice(151.18)
    sim = prim @ np.array([[6, 0], [0, 3]], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter('always')
      ew = moire_ewald.BilayerEwaldSum(
          lattice=sim,
          nspins=(3, 3, 3, 3),
          interlayer_distance=37.79,
          dielectric_constant=5.7,
          ewald_gmax=100,
          nlatvec=1,
          include_gates=True,
          gate_distance=94.49,
      )
    self.assertEmpty(caught)
    rng = np.random.default_rng(11)
    pos = jnp.asarray(rng.uniform(0.05, 0.95, size=(12, 2)) @ sim.T)
    val = float(ew.energy(pos))
    self.assertTrue(np.isfinite(val))

    # Intentionally too-small ewald_gmax for very close gates must emit warning.
    with self.assertWarns(RuntimeWarning):
      moire_ewald.BilayerEwaldSum(
          lattice=sim,
          nspins=(3, 3, 3, 3),
          interlayer_distance=37.79,
          dielectric_constant=5.7,
          ewald_gmax=5,
          nlatvec=1,
          include_gates=True,
          gate_distance=30.0,
      )

  def test_jax_jit_and_grad_matches_finite_difference(self):
    ew = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(2, 2),
        interlayer_distance=1.5,
        dielectric_constant=5.7,
        ewald_gmax=40,
        nlatvec=1,
        include_gates=True,
        gate_distance_bottom=6.0,
        gate_distance_top=12.0,
    )
    fn = jax.jit(ew.energy)
    grad_fn = jax.jit(jax.grad(ew.energy))

    # Include coincident in-plane (e, h) coordinates to check AD safety.
    pos = jnp.array(
        [self.pos_e[0], self.pos_e[1], self.pos_e[0], self.pos_h[1]],
        dtype=jnp.float64,
    ).reshape(-1)
    g_ad = np.asarray(grad_fn(pos))
    self.assertTrue(np.all(np.isfinite(g_ad)))
    eps = 1e-6
    g_fd = np.zeros_like(g_ad)
    for k in range(pos.size):
      dp = np.zeros_like(g_ad)
      dp[k] = eps
      g_fd[k] = (
          float(fn(pos + dp)) - float(fn(pos - dp))
      ) / (2.0 * eps)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-7, atol=1e-9)

  def test_hamiltonian_and_config_resolution_wiring(self):
    # 1. Default config leaves make_local_energy_kwargs untouched (no gate keys).
    cfg_default = base_config.resolve(
        WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    )
    for key in (
        'include_gates',
        'gate_distance',
        'gate_distance_bottom',
        'gate_distance_top',
        'dielectric_constant_parallel',
        'dielectric_constant_perp',
    ):
      self.assertNotIn(key, cfg_default.system.make_local_energy_kwargs)

    # 2. Setting cfg.system.moire.include_gates=True forwards cleanly.
    cfg_sym = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg_sym.system.moire.include_gates = True
    cfg_sym.system.moire.gate_distance = 113.38
    cfg_sym = base_config.resolve(cfg_sym)
    le_sym = cfg_sym.system.make_local_energy_kwargs
    self.assertTrue(le_sym['include_gates'])
    self.assertEqual(le_sym['gate_distance'], 113.38)
    self.assertNotIn('gate_distance_bottom', le_sym)
    self.assertNotIn('gate_distance_top', le_sym)

    # 3. Asymmetric gates + anisotropic hBN via cfg.system.moire.
    cfg_asym = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg_asym.system.moire.include_gates = True
    cfg_asym.system.moire.gate_distance_bottom = 94.49
    cfg_asym.system.moire.gate_distance_top = 151.18
    cfg_asym.system.moire.dielectric_constant_parallel = 6.9
    cfg_asym.system.moire.dielectric_constant_perp = 3.8
    cfg_asym = base_config.resolve(cfg_asym)
    le_asym = cfg_asym.system.make_local_energy_kwargs
    self.assertTrue(le_asym['include_gates'])
    self.assertEqual(le_asym['gate_distance_bottom'], 94.49)
    self.assertEqual(le_asym['gate_distance_top'], 151.18)
    self.assertEqual(le_asym['dielectric_constant_parallel'], 6.9)
    self.assertEqual(le_asym['dielectric_constant_perp'], 3.8)

    # 4. Direct make_local_energy_kwargs override preserved when mcfg flag False.
    cfg_direct = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg_direct.system.make_local_energy_kwargs['include_gates'] = True
    cfg_direct.system.make_local_energy_kwargs['gate_distance'] = 120.0
    cfg_direct = base_config.resolve(cfg_direct)
    self.assertTrue(cfg_direct.system.make_local_energy_kwargs['include_gates'])
    self.assertEqual(
        cfg_direct.system.make_local_energy_kwargs['gate_distance'], 120.0
    )

    # 5. hamiltonian.local_energy difference matches Ewald difference identically.
    def const_wf(params, pos, spins, atoms, charges):
      del params, pos, spins, atoms, charges
      return jnp.asarray(1.0), jnp.asarray(0.0)

    common_kw = dict(
        f=const_wf,
        charges=jnp.zeros((1,)),
        nspins=(1, 1, 1, 1),
        ndim=2,
        laplacian_method='default',
        lattice=self.sim_lat,
        moire_lattice=self.prim_lat,
        mass_e=0.7,
        mass_h=0.45,
        interlayer_distance=1.5,
        dielectric_constant=5.7,
        v_e=0.0,
        v_h=-1e-4,
        ewald_gmax=35,
        nlatvec=1,
    )
    e_l_ungated = moire_hamiltonian.local_energy(**common_kw)
    e_l_gated = moire_hamiltonian.local_energy(
        **common_kw,
        include_gates=True,
        gate_distance_bottom=6.0,
        gate_distance_top=14.0,
    )
    data = networks.FermiNetData(
        positions=self.pos_all.reshape(-1),
        spins=jnp.zeros((4,)),
        atoms=jnp.zeros((1, 2)),
        charges=jnp.zeros((1,)),
    )
    el_ug, _ = e_l_ungated({}, jax.random.PRNGKey(0), data)
    el_g, _ = e_l_gated({}, jax.random.PRNGKey(0), data)
    ew_ug = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(1, 1, 1, 1),
        interlayer_distance=1.5,
        dielectric_constant=5.7,
        ewald_gmax=35,
        nlatvec=1,
    )
    ew_g = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(1, 1, 1, 1),
        interlayer_distance=1.5,
        dielectric_constant=5.7,
        ewald_gmax=35,
        nlatvec=1,
        include_gates=True,
        gate_distance_bottom=6.0,
        gate_distance_top=14.0,
    )
    self.assertAlmostEqual(
        float(el_g - el_ug),
        float(ew_g.energy(self.pos_all) - ew_ug.energy(self.pos_all)),
        delta=1e-13,
    )

  @parameterized.named_parameters(
      ('gated_cap_true', True, None, None),
      ('gated_cap_false', False, None, None),
      ('gated_hbn_cap_true', True, 6.9, 3.8),
  )
  def test_uhf_pretrain_matches_gated_bilayer_ewald(
      self, include_capacitor, eps_par, eps_perp
  ):
    lat = geometry.triangular_lattice(30.0)
    cfg = base_config.default()
    with cfg.ignore_type():
      cfg.system.ndim = 2
      cfg.system.electrons = (1, 0, 1, 0)
      cfg.system.lattice = lat
      cfg.system.make_local_energy_fn = 'ferminet.moire.hamiltonian.local_energy'
      cfg.system.make_local_energy_kwargs = {
          'lattice': lat,
          'moire_lattice': lat,
          'mass_e': 0.7,
          'mass_h': 0.45,
          'interlayer_distance': 4.5,
          'dielectric_constant': 5.7,
          'v_e': 0.0,
          'v_h': -0.002,
          'phi_e': 0.0,
          'phi_h': 0.3,
          'ewald_gmax': 30,
          'nlatvec': 1,
          'include_capacitor': include_capacitor,
          'include_gates': True,
          'gate_distance_bottom': 8.0,
          'gate_distance_top': 16.0,
          'dielectric_constant_parallel': eps_par,
          'dielectric_constant_perp': eps_perp,
      }
    uhf_sol = uhf_pretrain.solve_moire_plane_wave_uhf(
        cfg, seed=0, grid_n=18, maxiter=50, seed_mode='bloch'
    )
    ew = moire_ewald.BilayerEwaldSum(
        lattice=lat,
        nspins=(1, 0, 1, 0),
        interlayer_distance=4.5,
        dielectric_constant=5.7,
        ewald_gmax=30,
        nlatvec=1,
        include_capacitor=include_capacitor,
        include_gates=True,
        gate_distance_bottom=8.0,
        gate_distance_top=16.0,
        dielectric_constant_parallel=eps_par,
        dielectric_constant_perp=eps_perp,
    )
    n1, n2 = uhf_sol.grid_shape
    u1 = np.arange(n1, dtype=np.float64) / n1
    u2 = np.arange(n2, dtype=np.float64) / n2
    uu1, uu2 = np.meshgrid(u1, u2, indexing='ij')
    r_grid = (
        uu1[..., None] * lat[:, 0] + uu2[..., None] * lat[:, 1]
    ).reshape(-1, 2)
    pe_grid = jnp.asarray(r_grid, dtype=jnp.float64)
    p_e = np.asarray(uhf_sol.grid_probs[0], dtype=np.float64).ravel()
    p_h = np.asarray(uhf_sol.grid_probs[1], dtype=np.float64).ravel()
    p_e = p_e / np.sum(p_e)
    p_h = p_h / np.sum(p_h)

    # Exact expectation value over (r_e, r_h) on the 18x18 grid using Ewald:
    def eval_pair_row(re_single):
      def eval_one(rh_single):
        return ew.energy(jnp.concatenate([re_single, rh_single]))
      return jax.vmap(eval_one)(pe_grid)

    e_mat = np.asarray(jax.jit(jax.vmap(eval_pair_row))(pe_grid))
    e_coul_exact = float(p_e @ e_mat @ p_h)
    self.assertAlmostEqual(
        uhf_sol.coulomb_energy_hartree, e_coul_exact, delta=1e-6
    )

  def test_validation_errors(self):
    # Missing distances when include_gates=True.
    with self.assertRaises(ValueError):
      moire_ewald.BilayerEwaldSum(
          lattice=self.sim_lat, nspins=(1, 1), include_gates=True
      )
    # Mixing symmetric gate_distance with bottom/top.
    with self.assertRaises(ValueError):
      moire_ewald.BilayerEwaldSum(
          lattice=self.sim_lat,
          nspins=(1, 1),
          include_gates=True,
          gate_distance=10.0,
          gate_distance_bottom=10.0,
      )
    # Only one of bottom/top provided.
    with self.assertRaises(ValueError):
      moire_ewald.BilayerEwaldSum(
          lattice=self.sim_lat,
          nspins=(1, 1),
          include_gates=True,
          gate_distance_bottom=10.0,
      )
    # Both infinite.
    with self.assertRaises(ValueError):
      moire_ewald.BilayerEwaldSum(
          lattice=self.sim_lat,
          nspins=(1, 1),
          include_gates=True,
          gate_distance_bottom=math.inf,
          gate_distance_top=math.inf,
      )
    # Non-positive / NaN / bool gate distance.
    for bad_val in (0.0, -5.0, float('nan'), True, math.inf):
      with self.assertRaises(ValueError):
        moire_ewald.BilayerEwaldSum(
            lattice=self.sim_lat,
            nspins=(1, 1),
            include_gates=True,
            gate_distance=bad_val,
        )
    # Incomplete anisotropic dielectric pair.
    with self.assertRaises(ValueError):
      moire_ewald.BilayerEwaldSum(
          lattice=self.sim_lat,
          nspins=(1, 1),
          dielectric_constant_parallel=6.9,
      )
    with self.assertRaises(ValueError):
      moire_ewald.BilayerEwaldSum(
          lattice=self.sim_lat,
          nspins=(1, 1),
          dielectric_constant_perp=3.8,
      )
    # Invalid interlayer_distance in both BilayerEwaldSum and Fourier kernels.
    g_sample = np.array([0.0, 0.5, 1.0])
    for bad_d in (-1.0, float('nan'), math.inf, True):
      with self.assertRaises(ValueError):
        moire_ewald.BilayerEwaldSum(
            lattice=self.sim_lat, nspins=(1, 1), interlayer_distance=bad_d
        )
      with self.assertRaises(ValueError):
        moire_ewald.dual_gate_fourier_kernels(
            g_sample, interlayer_distance=bad_d
        )

  def test_cli_config_flags_override_and_none_le_kwargs(self):
    # Verify ml_collections.config_flags CLI override works on placeholder fields
    # (including =inf for single-gate limits).
    argv = [
        'prog',
        '--test_dual_gate_cfg=ferminet/configs/WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.py',
        '--test_dual_gate_cfg.system.moire.include_gates=True',
        '--test_dual_gate_cfg.system.moire.gate_distance_bottom=94.49',
        '--test_dual_gate_cfg.system.moire.gate_distance_top=inf',
        '--test_dual_gate_cfg.system.moire.dielectric_constant_parallel=6.9',
        '--test_dual_gate_cfg.system.moire.dielectric_constant_perp=3.8',
    ]
    fv = absl_flags.FlagValues()
    cfg_flag = config_flags.DEFINE_config_file(
        'test_dual_gate_cfg',
        default=(
            'ferminet/configs/WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.py'
        ),
        flag_values=fv,
        sys_argv=argv,
    )
    fv(argv)
    resolved = base_config.resolve(cfg_flag.value)
    le = resolved.system.make_local_energy_kwargs
    self.assertTrue(le['include_gates'])
    self.assertAlmostEqual(le['gate_distance_bottom'], 94.49)
    self.assertTrue(math.isinf(le['gate_distance_top']))
    self.assertAlmostEqual(le['dielectric_constant_parallel'], 6.9)
    self.assertAlmostEqual(le['dielectric_constant_perp'], 3.8)
    self.assertAlmostEqual(
        resolved.network.jastrow_kwargs['dielectric_constant'],
        math.sqrt(6.9 * 3.8),
        delta=1e-12,
    )

    # Also verify make_local_energy_kwargs=None works through full
    # base_config.resolve(cfg), not only apply_moire_ewald_gates_config.
    cfg_none = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    with cfg_none.ignore_type():
      cfg_none.system.make_local_energy_kwargs = None
      cfg_none.system.moire.include_gates = True
      cfg_none.system.moire.gate_distance = 113.38
    cfg_none = base_config.resolve(cfg_none)
    self.assertTrue(cfg_none.system.make_local_energy_kwargs['include_gates'])
    self.assertAlmostEqual(
        cfg_none.system.make_local_energy_kwargs['gate_distance'], 113.38
    )

  def test_cli_override_across_moire_templates(self):
    for cfg_path in (
        'ferminet/configs/WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.py',
        'ferminet/configs/WSe2WS2_MoSe2_vh1_ve1_3shell_scaled.py',
        'ferminet/configs/WSe2WS2_MoSe2_vh13_ve13_3shell.py',
        'ferminet/configs/WSe2WS2_MoSe2_vh13_ve13.py',
        'ferminet/configs/tmose2_0deg_cb_wigner.py',
    ):
      argv = [
          'prog',
          f'--tmpl_cfg={cfg_path}',
          '--tmpl_cfg.system.moire.include_gates=True',
          '--tmpl_cfg.system.moire.gate_distance=113.38',
      ]
      fv = absl_flags.FlagValues()
      cf = config_flags.DEFINE_config_file(
          'tmpl_cfg', default=None, flag_values=fv, sys_argv=argv
      )
      fv(argv)
      resolved = base_config.resolve(cf.value)
      self.assertTrue(resolved.system.make_local_energy_kwargs['include_gates'])
      self.assertAlmostEqual(
          resolved.system.make_local_energy_kwargs['gate_distance'], 113.38
      )

  def test_resolve_toggle_on_off_sym_asym_and_aniso_reset(self):
    cfg = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg.network.jastrow = 'bilayer'
    cfg.system.moire.include_gates = True
    cfg.system.moire.gate_distance = 113.38
    cfg.system.moire.dielectric_constant_parallel = 6.9
    cfg.system.moire.dielectric_constant_perp = 3.8
    cfg = base_config.resolve(cfg)
    self.assertTrue(cfg.system.make_local_energy_kwargs['include_gates'])
    self.assertAlmostEqual(
        cfg.system.make_local_energy_kwargs['gate_distance'], 113.38
    )
    self.assertAlmostEqual(
        cfg.network.jastrow_kwargs['dielectric_constant'],
        math.sqrt(6.9 * 3.8),
        delta=1e-12,
    )

    # Switch symmetric -> asymmetric on the same resolved config.
    cfg.system.moire.gate_distance = None
    cfg.system.moire.gate_distance_bottom = 94.49
    cfg.system.moire.gate_distance_top = 151.18
    cfg = base_config.resolve(cfg)
    le = cfg.system.make_local_energy_kwargs
    self.assertNotIn('gate_distance', le)
    self.assertAlmostEqual(le['gate_distance_bottom'], 94.49)
    self.assertAlmostEqual(le['gate_distance_top'], 151.18)

    # Toggle gates and anisotropic dielectric back OFF -> both VMC and UHF
    # must return to ungated isotropic, and bilayer Jastrow must restore 5.7.
    cfg.system.moire.include_gates = False
    cfg.system.moire.dielectric_constant_parallel = None
    cfg.system.moire.dielectric_constant_perp = None
    cfg = base_config.resolve(cfg)
    le_off = cfg.system.make_local_energy_kwargs
    uhf_spec = uhf_pretrain._extract_hamiltonian_spec_from_cfg(cfg)
    self.assertFalse(le_off.get('include_gates', False))
    self.assertFalse(uhf_spec['include_gates'])
    for key in (
        'gate_distance',
        'gate_distance_bottom',
        'gate_distance_top',
        'dielectric_constant_parallel',
        'dielectric_constant_perp',
    ):
      self.assertNotIn(key, le_off)
      self.assertIsNone(uhf_spec.get(key))
    self.assertAlmostEqual(
        cfg.network.jastrow_kwargs['dielectric_constant'], 5.7, delta=1e-12
    )

  def test_direct_aniso_override_reconciles_bilayer_jastrow(self):
    cfg = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg.network.jastrow = 'bilayer'
    cfg.system.make_local_energy_kwargs.update({
        'include_gates': True,
        'gate_distance_bottom': 94.49,
        'gate_distance_top': 151.18,
        'dielectric_constant_parallel': 6.9,
        'dielectric_constant_perp': 3.8,
    })
    cfg = base_config.resolve(cfg)
    self.assertTrue(cfg.system.make_local_energy_kwargs['include_gates'])
    self.assertAlmostEqual(
        cfg.network.jastrow_kwargs['dielectric_constant'],
        math.sqrt(6.9 * 3.8),
        delta=1e-12,
    )

  @parameterized.named_parameters(
      ('symmetric', {'gate_distance': 113.38}),
      ('asymmetric', {'gate_distance_bottom': 94.49, 'gate_distance_top': 151.18}),
  )
  def test_direct_distances_survive_training_setup(self, direct_distances):
    cfg = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg.system.moire.include_gates = True
    cfg.system.make_local_energy_kwargs.update(direct_distances)
    cfg = base_config.resolve(cfg)
    # train.train runs these three hooks again after base_config.resolve.
    cfg = geometry.apply_moire_anisotropic_config(cfg)
    cfg = geometry.apply_moire_unit_cell_config(cfg)
    cfg = geometry.apply_moire_ewald_gates_config(cfg)
    for active in (True, False, True):
      cfg.system.moire.include_gates = active
      cfg = geometry.apply_moire_ewald_gates_config(cfg)
      le = cfg.system.make_local_energy_kwargs
      spec = uhf_pretrain._extract_hamiltonian_spec_from_cfg(cfg)
      self.assertEqual(le.get('include_gates', False), active)
      self.assertEqual(spec['include_gates'], active)
      for key, value in direct_distances.items():
        self.assertEqual(le.get(key), value)
        if active:
          self.assertEqual(spec.get(key), value)

  def test_bilayer_jastrow_after_direct_scalar_change(self):
    cfg = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg.network.jastrow = 'bilayer'
    cfg.system.moire.dielectric_constant_parallel = 6.9
    cfg.system.moire.dielectric_constant_perp = 3.8
    cfg = base_config.resolve(cfg)
    cfg.system.moire.dielectric_constant_parallel = None
    cfg.system.moire.dielectric_constant_perp = None
    cfg.system.make_local_energy_kwargs['dielectric_constant'] = 4.5
    cfg = base_config.resolve(cfg)
    self.assertEqual(cfg.system.make_local_energy_kwargs['dielectric_constant'], 4.5)
    self.assertEqual(cfg.network.jastrow_kwargs['dielectric_constant'], 4.5)

  def test_local_energy_positional_signature_preserved(self):
    sig = inspect.signature(moire_hamiltonian.local_energy)
    names = list(sig.parameters)
    self.assertEqual(
        names[names.index('allow_charged_capacitor') + 1], 'anisotropic'
    )
    for kw_name in (
        'include_gates',
        'gate_distance',
        'gate_distance_bottom',
        'gate_distance_top',
        'dielectric_constant_parallel',
        'dielectric_constant_perp',
    ):
      self.assertEqual(
          sig.parameters[kw_name].kind, inspect.Parameter.KEYWORD_ONLY
      )

  def test_float32_far_gate_no_catastrophic_cancellation(self):
    # Pre-combined cancellation-free capacitance energy prevents float32
    # +O(d_b) - O(d_b) precision loss even at d_b = d_t = 1e5 Bohr.
    ew = moire_ewald.BilayerEwaldSum(
        lattice=self.sim_lat,
        nspins=(2, 2),
        interlayer_distance=1.5,
        dielectric_constant=4.5,
        ewald_gmax=35,
        nlatvec=1,
        include_capacitor=True,
        include_gates=True,
        gate_distance=1.0e5,
    )
    e64 = float(ew.energy(self.pos_all.astype(jnp.float64)))
    e32 = float(ew.energy(self.pos_all.astype(jnp.float32)))
    self.assertAlmostEqual(e32, e64, delta=1e-7)

  def test_uhf_same_spin_asymmetric_fock_and_ungated_aniso_hbn(self):
    # Exercises w_intra0_r != w_intra1_r in Fock exchange for same-spin pairs
    # (2 electrons in block 0, 2 holes in block 1) AND direct mcfg fallback
    # without calling base_config.resolve().
    lat = geometry.triangular_lattice(30.0)
    cfg = base_config.default()
    with cfg.ignore_type():
      cfg.system.ndim = 2
      cfg.system.electrons = (2, 0, 2, 0)
      cfg.system.lattice = lat
      cfg.system.make_local_energy_fn = 'ferminet.moire.hamiltonian.local_energy'
      cfg.system.make_local_energy_kwargs = {
          'lattice': lat,
          'moire_lattice': lat,
          'mass_e': 0.7,
          'mass_h': 0.45,
          'interlayer_distance': 4.5,
          'dielectric_constant': 5.7,
          'v_e': 0.0,
          'v_h': -0.002,
          'phi_e': 0.0,
          'phi_h': 0.3,
          'ewald_gmax': 30,
          'nlatvec': 1,
          'include_capacitor': True,
          'include_gates': True,
          'gate_distance_bottom': 6.0,
          'gate_distance_top': 18.0,
          'dielectric_constant_parallel': 6.9,
          'dielectric_constant_perp': 3.8,
      }
    uhf_gated = uhf_pretrain.solve_moire_plane_wave_uhf(
        cfg, seed=3, grid_n=16, maxiter=40, seed_mode='bloch'
    )
    self.assertTrue(np.isfinite(uhf_gated.uhf_energy_hartree))
    self.assertLess(uhf_gated.exchange_energy_hartree, 0.0)

    # Verify ungated anisotropic hBN UHF also succeeds cleanly.
    with cfg.ignore_type():
      cfg.system.make_local_energy_kwargs['include_gates'] = False
    uhf_ug_aniso = uhf_pretrain.solve_moire_plane_wave_uhf(
        cfg, seed=3, grid_n=16, maxiter=40, seed_mode='bloch'
    )
    self.assertTrue(np.isfinite(uhf_ug_aniso.uhf_energy_hartree))
    self.assertNotAlmostEqual(
        uhf_gated.uhf_energy_hartree, uhf_ug_aniso.uhf_energy_hartree, places=4
    )


if __name__ == '__main__':
  absltest.main()
