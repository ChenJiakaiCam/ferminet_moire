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

"""Tests for AGP / AGPs FermiNet (Lou et al., PRX 14, 021030, 2024)."""

import copy
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
from ferminet import base_config
from ferminet import checkpoint
from ferminet import envelopes
from ferminet import jastrows
from ferminet import networks
from ferminet import train
from ferminet.configs import WSe2WS2_MoSe2_vh13_ve13_3shell_scaled
from ferminet.moire import geometry as moire_geometry
from ferminet.moire import hamiltonian as moire_hamiltonian
from ferminet.pbc import envelopes as pbc_envelopes
from ferminet.pbc import feature_layer as pbc_feature_layer
import jax
import jax.numpy as jnp
import numpy as np


def _make_moire_bilayer_setup(
    nspins,
    *,
    a_m: float = 150.0,
    supercell=(2, 2),
    d: float = 20.0,
    envelope_kind: str = 'multiwave',
    distinct_kpoints_init: bool = False,
    determinants: int = 4,
    hidden_dims=((16, 8), (16, 8)),
    full_det: bool = True,
    complex_output: bool = False,
    bias_orbitals: bool = False,
    use_last_layer: bool = False,
    separate_spin_channels: bool = False,
    schnet_ee=(),
    jastrow=jastrows.JastrowType.NONE,
    states: int = 0,
    agp: bool = True,
    agp_use_two_electron_stream: bool = True,
    agp_pairing: str = 'interlayer',
    agp_two_electron_symmetric: bool = True,
):
  """Builds a small 2D triangular moire bilayer network and sample walker."""
  prim_lattice = moire_geometry.triangular_lattice(a_m)
  sim_lattice = moire_geometry.supercell_lattice(
      prim_lattice, np.diag(supercell)
  )
  atoms = jnp.zeros((1, 2), dtype=jnp.float32)
  charges = jnp.ones((1,), dtype=jnp.float32)

  feature_layer = pbc_feature_layer.make_pbc_feature_layer(
      natoms=1,
      nspins=nspins,
      ndim=2,
      lattice=sim_lattice,
      include_r_ae=False,
      interlayer_distance=d,
      distance_scale=a_m,
  )

  if envelope_kind == 'multiwave':
    kpoints = pbc_envelopes.make_kpoints(sim_lattice, nspins, ndim=2)
    envelope = pbc_envelopes.make_multiwave_envelope(
        kpoints, distinct_kpoints_init=distinct_kpoints_init
    )
  elif envelope_kind == 'null':
    envelope = envelopes.make_null_envelope()
  elif envelope_kind == 'isotropic':
    envelope = envelopes.make_isotropic_envelope()
  elif envelope_kind == 'diagonal':
    envelope = envelopes.make_diagonal_envelope()
  elif envelope_kind == 'full':
    envelope = envelopes.make_full_envelope()
  elif envelope_kind == 'sto':
    envelope = envelopes.make_sto_envelope()
  else:
    raise ValueError(f'Unknown envelope_kind: {envelope_kind}')

  jastrow_kwargs = None
  if jastrow == jastrows.JastrowType.BILAYER:
    jastrow_kwargs = {
        'mass_e': 0.7,
        'mass_h': 0.45,
        'dielectric_constant': 5.7,
        'interlayer_distance': d,
    }

  net = networks.make_fermi_net(
      nspins,
      charges,
      ndim=2,
      lattice=sim_lattice,
      determinants=determinants,
      states=states,
      envelope=envelope,
      feature_layer=feature_layer,
      jastrow=jastrow,
      jastrow_kwargs=jastrow_kwargs,
      complex_output=complex_output,
      bias_orbitals=bias_orbitals,
      full_det=full_det,
      hidden_dims=hidden_dims,
      use_last_layer=use_last_layer,
      separate_spin_channels=separate_spin_channels,
      schnet_electron_electron_convolutions=schnet_ee,
      agp=agp,
      agp_use_two_electron_stream=agp_use_two_electron_stream,
      agp_pairing=agp_pairing,
      agp_two_electron_symmetric=agp_two_electron_symmetric,
  )
  return net, sim_lattice, prim_lattice, atoms, charges


def _random_positions(key, n_total: int, sim_lattice: jnp.ndarray):
  frac = jax.random.uniform(key, shape=(n_total, 2), minval=0.05, maxval=0.95)
  pos = (frac @ sim_lattice.T).reshape(-1)
  spins = jnp.zeros((n_total,), dtype=jnp.float32)
  return pos, spins


def _swap_particles(pos: jnp.ndarray, idx1: int, idx2: int, ndim: int = 2):
  coords = pos.reshape(-1, ndim)
  swapped = coords.at[idx1].set(coords[idx2]).at[idx2].set(coords[idx1])
  return swapped.reshape(-1)


class AgpFermiNetTest(parameterized.TestCase):

  def test_default_slater_exact_backwards_compatibility(self):
    """agp=False produces bit-for-bit identical params and outputs."""
    cfg = base_config.default()
    self.assertFalse(cfg.network.ferminet.agp)

    nspins = (2, 2, 2, 2)
    prim = moire_geometry.triangular_lattice(150.0)
    sim = moire_geometry.supercell_lattice(prim, np.diag((2, 2)))
    atoms = jnp.zeros((1, 2), dtype=jnp.float32)
    charges = jnp.ones((1,), dtype=jnp.float32)
    fl = pbc_feature_layer.make_pbc_feature_layer(
        natoms=1, nspins=nspins, ndim=2, lattice=sim, include_r_ae=False
    )
    env = pbc_envelopes.make_multiwave_envelope(
        pbc_envelopes.make_kpoints(sim, nspins, ndim=2)
    )

    net_default = networks.make_fermi_net(
        nspins,
        charges,
        ndim=2,
        lattice=sim,
        determinants=4,
        envelope=env,
        feature_layer=fl,
        hidden_dims=((16, 8), (16, 8)),
    )
    net_explicit_false = networks.make_fermi_net(
        nspins,
        charges,
        ndim=2,
        lattice=sim,
        determinants=4,
        envelope=env,
        feature_layer=fl,
        hidden_dims=((16, 8), (16, 8)),
        agp=False,
        agp_use_two_electron_stream=True,
        agp_pairing='interlayer',
        agp_two_electron_symmetric=True,
    )

    key = jax.random.PRNGKey(0)
    params_default = net_default.init(key)
    params_false = net_explicit_false.init(key)

    self.assertIn('orbital', params_default)
    self.assertNotIn('agp', params_default)
    # Last stream has no dead 'double' layer when agp=False & use_last_layer=False.
    self.assertNotIn('double', params_default['layers']['streams'][-1])
    self.assertEqual(
        jax.tree_util.tree_structure(params_default),
        jax.tree_util.tree_structure(params_false),
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(params_default),
        jax.tree_util.tree_leaves(params_false),
    ):
      np.testing.assert_array_equal(a, b)

    pos, spins = _random_positions(jax.random.PRNGKey(1), sum(nspins), sim)
    s0, l0 = net_default.apply(params_default, pos, spins, atoms, charges)
    s1, l1 = net_explicit_false.apply(params_false, pos, spins, atoms, charges)
    np.testing.assert_array_equal(s0, s1)
    np.testing.assert_array_equal(l0, l1)

  @parameterized.named_parameters(
      ('2ch_balanced_2e_real', (3, 3), True, True, 'interlayer', True, False),
      ('2ch_balanced_1e_real', (3, 3), True, False, 'interlayer', True, False),
      ('2ch_balanced_2e_complex', (3, 3), True, True, 'interlayer', True, True),
      ('2ch_balanced_2e_asym', (3, 3), True, True, 'interlayer', False, False),
      ('2ch_imbal_e_gt_h', (4, 2), True, True, 'interlayer', True, False),
      ('2ch_imbal_h_gt_e', (2, 4), True, True, 'interlayer', True, False),
      ('2ch_imbal_complex', (2, 4), True, True, 'interlayer', True, True),
      ('4ch_dense_balanced', (2, 2, 2, 2), True, True, 'interlayer', True, False),
      ('4ch_dense_1e_only', (2, 2, 2, 2), True, False, 'interlayer', True, False),
      ('4ch_dense_complex', (2, 2, 2, 2), True, True, 'interlayer', True, True),
      ('4ch_block_balanced', (2, 2, 2, 2), False, True, 'interlayer', True, False),
      ('4ch_spin_pol_dense', (3, 0, 3, 0), True, True, 'interlayer', True, False),
      ('4ch_spin_pol_block', (3, 0, 3, 0), False, True, 'interlayer', True, False),
      ('4ch_trion_dense', (1, 1, 2, 2), True, True, 'interlayer', True, False),
      ('4ch_trion_block', (1, 1, 2, 2), False, True, 'interlayer', True, False),
      ('4ch_e_rich_dense', (3, 2, 1, 1), True, True, 'interlayer', True, False),
      ('4ch_spin_imbal_eq_ch', (4, 0, 2, 2), True, True, 'interlayer', True, False),
      ('4ch_single_layer_slater_fallback', (0, 0, 3, 2), True, True, 'interlayer', True, False),
      ('4ch_intralayer_bcs', (2, 2, 3, 2), False, True, 'intralayer', True, False),
      ('6ch_intralayer_3valley', (2, 2, 2, 1, 1, 2), False, True, 'intralayer', True, False),
  )
  def test_antisymmetry_bosonic_exchange_and_pbc(
      self,
      nspins,
      full_det,
      use_2e,
      agp_pairing,
      two_e_sym,
      complex_output,
  ):
    """Checks exact intra-channel antisymmetry, pair bosonic symmetry, and PBC."""
    net, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins,
        d=0.0 if len(nspins) > 4 else 20.0,
        full_det=full_det,
        complex_output=complex_output,
        agp=True,
        agp_use_two_electron_stream=use_2e,
        agp_pairing=agp_pairing,
        agp_two_electron_symmetric=two_e_sym,
    )
    params = net.init(jax.random.PRNGKey(42))
    pos, spins = _random_positions(jax.random.PRNGKey(7), sum(nspins), sim)

    sign0, log0 = net.apply(params, pos, spins, atoms, charges)
    self.assertTrue(np.isfinite(float(log0)))

    # 1. Fermionic antisymmetry within every channel with >= 2 particles.
    offset = 0
    channel_ranges = []
    for n_c in nspins:
      channel_ranges.append((offset, offset + n_c))
      if n_c >= 2:
        pos_swapped = _swap_particles(pos, offset, offset + 1, ndim=2)
        sign1, log1 = net.apply(params, pos_swapped, spins, atoms, charges)
        np.testing.assert_allclose(log1, log0, rtol=1e-4, atol=1e-4)
        if complex_output:
          # Phase shifts by pi (mod 2pi).
          psi_ratio = np.exp(1j * float(sign1 - sign0))
          np.testing.assert_allclose(psi_ratio, -1.0, atol=1e-4)
        else:
          np.testing.assert_allclose(sign1, -sign0, atol=1e-5)
      offset += n_c

    # 2. Composite exciton bosonic symmetry (+1 under simultaneous e and h swap)
    # whenever two channels each have >= 2 particles.
    channels_ge2 = [i for i, n_c in enumerate(nspins) if n_c >= 2]
    if len(channels_ge2) >= 2:
      c1, c2 = channels_ge2[0], channels_ge2[-1]
      s1, _ = channel_ranges[c1]
      s2, _ = channel_ranges[c2]
      pos_both = _swap_particles(
          _swap_particles(pos, s1, s1 + 1, ndim=2), s2, s2 + 1, ndim=2
      )
      sign_b, log_b = net.apply(params, pos_both, spins, atoms, charges)
      np.testing.assert_allclose(log_b, log0, rtol=1e-4, atol=1e-4)
      if complex_output:
        psi_ratio = np.exp(1j * float(sign_b - sign0))
        np.testing.assert_allclose(psi_ratio, 1.0, atol=1e-4)
      else:
        np.testing.assert_allclose(sign_b, sign0, atol=1e-5)

    # 3. 2D periodic boundary conditions: shift a particle by L_1 - 2*L_2.
    coords = pos.reshape(-1, 2)
    shift = sim[:, 0] - 2.0 * sim[:, 1]
    pos_shifted = coords.at[0].add(shift).reshape(-1)
    sign_p, log_p = net.apply(params, pos_shifted, spins, atoms, charges)
    np.testing.assert_allclose(log_p, log0, rtol=1e-4, atol=1e-4)
    if complex_output:
      np.testing.assert_allclose(
          np.exp(1j * float(sign_p - sign0)), 1.0, atol=1e-4
      )
    else:
      np.testing.assert_allclose(sign_p, sign0, atol=1e-5)

  def test_no_spurious_opposite_spin_node_in_4ch_dense_agp(self):
    """Dense 4-channel AGP vanishes for same-spin coincidence but not opp-spin."""
    nspins = (2, 2, 2, 2)
    net, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins, full_det=True, agp=True, agp_use_two_electron_stream=True
    )
    params = net.init(jax.random.PRNGKey(11))
    pos, spins = _random_positions(jax.random.PRNGKey(12), sum(nspins), sim)
    coords = pos.reshape(-1, 2)

    # Coincident opposite-spin electrons (e_up[0] == e_dn[0]): must NOT vanish.
    pos_opp = coords.at[2].set(coords[0]).reshape(-1)
    _, log_opp = net.apply(params, pos_opp, spins, atoms, charges)
    self.assertTrue(np.isfinite(float(log_opp)))
    self.assertGreater(float(log_opp), -30.0)

    # Coincident same-spin electrons (e_up[0] == e_up[1]): MUST vanish.
    pos_same = coords.at[1].set(coords[0]).reshape(-1)
    mats_same = net.orbitals(params, pos_same, spins, atoms, charges)
    dets_same = jax.vmap(jnp.linalg.det)(mats_same[0])
    np.testing.assert_allclose(dets_same, 0.0, atol=1e-5)

  def test_reject_incompatible_agp_parameters(self):
    """Mismatched AGP/Slater parameter trees raise ValueError instead of truncating."""
    ns = (3, 3, 3, 3)
    dense, sim, _, atoms, charges = _make_moire_bilayer_setup(ns, full_det=True)
    block = _make_moire_bilayer_setup(ns, full_det=False)[0]
    one_only = _make_moire_bilayer_setup(
        ns, full_det=True, agp_use_two_electron_stream=False
    )[0]
    slater = _make_moire_bilayer_setup(ns, full_det=True, agp=False)[0]
    diff_dets = _make_moire_bilayer_setup(ns, full_det=True, determinants=2)[0]
    biased = _make_moire_bilayer_setup(ns, full_det=True, bias_orbitals=True)[0]
    imbal = _make_moire_bilayer_setup((1, 1, 2, 2), full_det=True)[0]
    imbal_other = _make_moire_bilayer_setup((2, 2, 1, 1), full_det=True)[0]

    pos, spins = _random_positions(jax.random.PRNGKey(111), sum(ns), sim)
    pos_imbal, spins_imbal = _random_positions(jax.random.PRNGKey(112), 6, sim)
    p_dense = dense.init(jax.random.PRNGKey(123))
    p_block = block.init(jax.random.PRNGKey(123))
    p_one_only = one_only.init(jax.random.PRNGKey(123))
    p_slater = slater.init(jax.random.PRNGKey(123))
    p_imbal = imbal.init(jax.random.PRNGKey(123))

    # Dense <-> block mismatch (would previously silently drop spin-down block).
    with self.assertRaisesRegex(ValueError, 'AGP block count mismatch'):
      block.apply(p_dense, pos, spins, atoms, charges)
    with self.assertRaisesRegex(ValueError, 'AGP block count mismatch'):
      dense.apply(p_block, pos, spins, atoms, charges)

    # 1e+2e <-> 1e-only mismatch (caught at final hidden layer when
    # use_last_layer=False, and at geminal params when use_last_layer=True).
    with self.assertRaisesRegex(ValueError, 'unexpected two-electron stream'):
      one_only.apply(p_dense, pos, spins, atoms, charges)
    with self.assertRaisesRegex(ValueError, 'two-electron stream layout'):
      dense.apply(p_one_only, pos, spins, atoms, charges)

    dense_ull = _make_moire_bilayer_setup(
        ns, full_det=True, use_last_layer=True, agp_use_two_electron_stream=True
    )[0]
    one_only_ull = _make_moire_bilayer_setup(
        ns, full_det=True, use_last_layer=True, agp_use_two_electron_stream=False
    )[0]
    p_dense_ull = dense_ull.init(jax.random.PRNGKey(126))
    with self.assertRaisesRegex(ValueError, 'AGP geminal parameter layout'):
      one_only_ull.apply(p_dense_ull, pos, spins, atoms, charges)

    # Slater params passed to AGP network.
    with self.assertRaisesRegex(ValueError, 'Missing AGP parameters'):
      dense.apply(p_slater, pos, spins, atoms, charges)

    # Determinant count and bias_orbitals mismatch.
    with self.assertRaisesRegex(ValueError, 'AGP geminal parameter layout'):
      diff_dets.apply(p_dense, pos, spins, atoms, charges)
    with self.assertRaisesRegex(ValueError, 'AGP geminal parameter layout'):
      biased.apply(p_dense, pos, spins, atoms, charges)

    # Unpaired orbital side mismatch (e-rich vs h-rich).
    with self.assertRaisesRegex(ValueError, 'AGP unpaired_a layout mismatch'):
      imbal_other.apply(p_imbal, pos_imbal, spins_imbal, atoms, charges)

    # Hidden-layer count mismatch (e.g. 4-layer checkpoint loaded as 3-layer).
    net_4l = _make_moire_bilayer_setup(
        ns, hidden_dims=((16, 8),) * 4, full_det=True
    )[0]
    net_3l = _make_moire_bilayer_setup(
        ns, hidden_dims=((16, 8),) * 3, full_det=True
    )[0]
    p_4l = net_4l.init(jax.random.PRNGKey(124))
    p_3l = net_3l.init(jax.random.PRNGKey(124))
    with self.assertRaisesRegex(ValueError, 'AGP layer stream count mismatch'):
      net_3l.apply(p_4l, pos, spins, atoms, charges)
    with self.assertRaisesRegex(ValueError, 'AGP layer stream count mismatch'):
      net_4l.apply(p_3l, pos, spins, atoms, charges)

    # Jastrow presence mismatch.
    net_j = _make_moire_bilayer_setup(
        ns, full_det=True, jastrow=jastrows.JastrowType.BILAYER
    )[0]
    p_j = net_j.init(jax.random.PRNGKey(125))
    with self.assertRaisesRegex(ValueError, 'AGP Jastrow parameter mismatch'):
      dense.apply(p_j, pos, spins, atoms, charges)
    with self.assertRaisesRegex(ValueError, 'AGP Jastrow parameter mismatch'):
      net_j.apply(p_dense, pos, spins, atoms, charges)

    # Shared agp_checkpoint_layout helper returns None for Slater and includes
    # hidden_dims + jastrow for AGP.
    self.assertIsNone(networks.agp_checkpoint_layout(ns, slater.options))
    layout_4l = networks.agp_checkpoint_layout(ns, net_4l.options)
    self.assertIsNotNone(layout_4l)
    self.assertEqual(layout_4l['hidden_dims'], [[16, 8]] * 4)
    self.assertEqual(layout_4l['jastrow'], 'NONE')

  def test_4ch_dense_agp_contains_block_diagonal_agp(self):
    """Balanced spin blocks: zeroing off-diagonal blocks in dense AGP gives block AGP."""
    nspins = (2, 2, 2, 2)
    net_dense, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins, full_det=True, agp=True, agp_use_two_electron_stream=True
    )
    net_block, _, _, _, _ = _make_moire_bilayer_setup(
        nspins, full_det=False, agp=True, agp_use_two_electron_stream=True
    )
    params_dense = net_dense.init(jax.random.PRNGKey(21))
    params_block = net_block.init(jax.random.PRNGKey(21))

    # In dense AGP for (0, 1) x (2, 3), geminal list order is:
    # 0: (0, 2) [e_up, h_up], 1: (0, 3) [e_up, h_dn],
    # 2: (1, 2) [e_dn, h_up], 3: (1, 3) [e_dn, h_dn].
    # Copy shared backbone & envelopes and set off-diagonal spin blocks to 0.
    p_d = copy.deepcopy(params_dense)
    p_b = copy.deepcopy(params_block)
    p_b['layers'] = p_d['layers']
    p_b['envelope'] = p_d['envelope']
    p_b['agp'][0]['geminal'][0] = p_d['agp'][0]['geminal'][0]
    p_b['agp'][1]['geminal'][0] = p_d['agp'][0]['geminal'][3]
    for off_idx in (1, 2):
      p_d['agp'][0]['geminal'][off_idx] = jax.tree_util.tree_map(
          jnp.zeros_like, p_d['agp'][0]['geminal'][off_idx]
      )

    pos, spins = _random_positions(jax.random.PRNGKey(22), sum(nspins), sim)
    sd, ld = net_dense.apply(p_d, pos, spins, atoms, charges)
    sb, lb = net_block.apply(p_b, pos, spins, atoms, charges)
    np.testing.assert_allclose(sd, sb, atol=1e-5)
    np.testing.assert_allclose(ld, lb, rtol=1e-5, atol=1e-5)

  def test_agp_contains_block_diagonal_slater_theorem(self):
    """Lou et al. (2024) Sec. IV.A: rank-p AGP equals block Slater product."""
    nspins = (3, 3)
    p = 3
    net_agp, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins,
        determinants=1,
        hidden_dims=((8, 4), (8, 4)),
        envelope_kind='null',
        full_det=False,
        agp=True,
        agp_use_two_electron_stream=False,
    )
    params = net_agp.init(jax.random.PRNGKey(31))
    # Set w_1 = [1, 1, 1, 0, 0, 0, 0, 0]^T so G_{ij} = sum_{m=0}^{p-1} h^a_{im} h^b_{jm}.
    w1 = jnp.zeros((8, 1), dtype=jnp.float32).at[:p, 0].set(1.0)
    params['agp'][0]['geminal'][0]['one']['w'] = w1

    pos, spins = _random_positions(jax.random.PRNGKey(32), sum(nspins), sim)
    # Extract raw layer-L one-electron stream features h_one.
    ae, ee, r_ae, r_ee = networks.construct_input_features(pos, atoms, ndim=2)
    _, layers_apply = networks.make_fermi_net_layers(
        nspins, charges.shape[0], net_agp.options, return_two_electron=False
    )
    h_one = layers_apply(
        params['layers'],
        ae=ae,
        r_ae=r_ae,
        ee=ee,
        r_ee=r_ee,
        spins=spins,
        charges=charges,
    )
    phi_a = h_one[:p, :p]
    phi_b = h_one[p:, :p]
    expected_det = jnp.linalg.det(phi_a) * jnp.linalg.det(phi_b)
    expected_sign = jnp.sign(expected_det)
    expected_log = jnp.log(jnp.abs(expected_det))

    sign_agp, log_agp = net_agp.apply(params, pos, spins, atoms, charges)
    np.testing.assert_allclose(sign_agp, expected_sign, atol=1e-5)
    np.testing.assert_allclose(log_agp, expected_log, rtol=1e-5, atol=1e-5)

  def test_two_electron_geminal_pair_swap_symmetry_flag(self):
    """agp_two_electron_symmetric controls pair-swap symmetry of the 2e term only.

    Lou et al. (2024) Eq. (19) uses h_two[i,j] * h_two[j,i], which is invariant
    under swapping (r_i^0, r_j^1) <-> (r_j^1, r_i^0) when isolated from the
    channel-ordered one-electron stream and independent envelopes.
    """
    nspins = (3, 3)
    net_sym, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins,
        d=0.0,
        envelope_kind='null',
        agp=True,
        agp_use_two_electron_stream=True,
        agp_two_electron_symmetric=True,
    )
    net_asym, _, _, _, _ = _make_moire_bilayer_setup(
        nspins,
        d=0.0,
        envelope_kind='null',
        agp=True,
        agp_use_two_electron_stream=True,
        agp_two_electron_symmetric=False,
    )
    params = net_sym.init(jax.random.PRNGKey(41))
    # Isolate the 2-electron geminal term (h_one mixes channel means in fixed
    # channel order, whereas h_two[i,j] * h_two[j,i] is strictly symmetric).
    params['agp'][0]['geminal'][0]['one']['w'] = jnp.zeros_like(
        params['agp'][0]['geminal'][0]['one']['w']
    )
    pos, spins = _random_positions(jax.random.PRNGKey(42), sum(nspins), sim)
    coords = pos.reshape(6, 2)
    pos_swap = jnp.concatenate([coords[3:], coords[:3]], axis=0).reshape(-1)

    s0, l0 = net_sym.apply(params, pos, spins, atoms, charges)
    s1, l1 = net_sym.apply(params, pos_swap, spins, atoms, charges)
    np.testing.assert_allclose(s1, s0, atol=1e-5)
    np.testing.assert_allclose(l1, l0, rtol=1e-4, atol=1e-4)

    # Asymmetric 2e geminal (raw h_two[a,b]) is not invariant under species swap.
    _, la0 = net_asym.apply(params, pos, spins, atoms, charges)
    _, la1 = net_asym.apply(params, pos_swap, spins, atoms, charges)
    self.assertGreater(abs(float(la1 - la0)), 1e-4)

  @parameterized.named_parameters(
      ('simple_ee_2ch_bal', (3, 3), jastrows.JastrowType.SIMPLE_EE, 0.0, True),
      ('simple_ee_2ch_imbal', (4, 2), jastrows.JastrowType.SIMPLE_EE, 0.0, True),
      ('bilayer_4ch_dpos_dense', (2, 2, 2, 2), jastrows.JastrowType.BILAYER, 20.0, True),
      ('bilayer_4ch_dpos_block', (2, 2, 2, 2), jastrows.JastrowType.BILAYER, 20.0, False),
      ('bilayer_4ch_dzero_imbal', (1, 1, 2, 2), jastrows.JastrowType.BILAYER, 0.0, True),
  )
  def test_jastrow_exact_log_additive_scaling(
      self, nspins, jastrow_type, d, full_det
  ):
    """Jastrow factor shifts log|Psi_AGP| by exact +J (not J/2)."""
    net_no_j, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins, d=d, full_det=full_det, jastrow=jastrows.JastrowType.NONE
    )
    net_j, _, _, _, _ = _make_moire_bilayer_setup(
        nspins, d=d, full_det=full_det, jastrow=jastrow_type
    )
    key = jax.random.PRNGKey(51)
    p_no_j = net_no_j.init(key)
    p_j = net_j.init(key)
    # Match all non-jastrow params exactly.
    p_j['layers'] = p_no_j['layers']
    p_j['envelope'] = p_no_j['envelope']
    p_j['agp'] = p_no_j['agp']

    pos, spins = _random_positions(jax.random.PRNGKey(52), sum(nspins), sim)
    s0, l0 = net_no_j.apply(p_no_j, pos, spins, atoms, charges)
    s1, l1 = net_j.apply(p_j, pos, spins, atoms, charges)

    _, ee, _, _ = networks.construct_input_features(pos, atoms, ndim=2)
    _, jastrow_apply = jastrows.get_jastrow(
        jastrow_type, sim, 2, net_j.options.jastrow_kwargs
    )
    expected_j = jastrow_apply(ee, p_j['jastrow'], nspins)

    np.testing.assert_allclose(s1, s0, atol=1e-5)
    np.testing.assert_allclose(l1 - l0, expected_j, rtol=1e-4, atol=1e-4)

  @parameterized.named_parameters(
      ('multiwave_default', 'multiwave', False, True, False, False, False, (), 0),
      ('multiwave_distinct_k', 'multiwave', True, True, False, False, False, (), 0),
      ('null_env', 'null', False, True, False, False, False, (), 0),
      ('isotropic_env', 'isotropic', False, True, False, False, False, (), 0),
      ('diagonal_env', 'diagonal', False, True, False, False, False, (), 0),
      ('full_env', 'full', False, True, False, False, False, (), 0),
      ('sto_env_1e', 'sto', False, False, False, False, False, (), 0),
      ('bias_orbitals', 'multiwave', False, True, True, False, False, (), 0),
      ('use_last_layer', 'multiwave', False, True, False, True, False, (), 0),
      ('separate_spin_2ch', 'multiwave', False, True, False, False, True, (), 0),
      ('schnet_ee_no_last', 'multiwave', False, True, False, False, False, (6, 6), 0),
      ('schnet_ee_with_last', 'multiwave', False, True, False, True, False, (6, 6, 6), 0),
      ('excited_states', 'multiwave', False, True, False, False, False, (), 2),
  )
  def test_envelopes_backbones_and_states_compatibility(
      self,
      envelope_kind,
      distinct_k,
      use_2e,
      bias_orbitals,
      use_last_layer,
      separate_spin,
      schnet_ee,
      states,
  ):
    """AGP works cleanly with all FermiNet envelopes, backbones, and states."""
    nspins = (2, 3) if separate_spin else (2, 1, 2, 2)
    is_obc_env = envelope_kind in ('isotropic', 'diagonal', 'full', 'sto')
    net, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins,
        a_m=2.0 if is_obc_env else 150.0,
        d=0.5 if is_obc_env else 20.0,
        envelope_kind=envelope_kind,
        distinct_kpoints_init=distinct_k,
        agp=True,
        agp_use_two_electron_stream=use_2e,
        bias_orbitals=bias_orbitals,
        use_last_layer=use_last_layer,
        separate_spin_channels=separate_spin,
        schnet_ee=schnet_ee,
        states=states,
    )
    params = net.init(jax.random.PRNGKey(61))
    if envelope_kind == 'sto':
      # make_sto_envelope initializes pi=0; set non-zero pi to test non-trivial output.
      params['envelope']['pi'] = jnp.ones_like(params['envelope']['pi'])
    pos, spins = _random_positions(jax.random.PRNGKey(62), sum(nspins), sim)

    # Verify migrate_multiwave_envelope_params (called by eval scripts) works.
    if envelope_kind == 'multiwave':
      migrated, changed = pbc_envelopes.migrate_multiwave_envelope_params(
          params['envelope']
      )
      self.assertFalse(changed)
      self.assertLen(migrated, len([s for s in nspins if s > 0]))

    sign, logabs = net.apply(params, pos, spins, atoms, charges)
    if states > 0:
      self.assertEqual(sign.shape, (states,))
      self.assertEqual(logabs.shape, (states,))
      self.assertTrue(np.all(np.isfinite(logabs)))
      # Verify state_scale hook compatibility.
      params_scaled = dict(params)
      params_scaled['state_scale'] = jnp.array([0.25, -0.5])
      s2, l2 = net.apply(params_scaled, pos, spins, atoms, charges)
      np.testing.assert_allclose(s2, sign, atol=1e-5)
      np.testing.assert_allclose(l2, logabs + params_scaled['state_scale'], atol=1e-5)
    else:
      self.assertEqual(sign.shape, ())
      self.assertEqual(logabs.shape, ())
      self.assertTrue(np.isfinite(float(logabs)))

  @parameterized.named_parameters(
      ('4ch_dense_2e', (2, 2, 2, 2), True, True, False, 'multiwave', jastrows.JastrowType.NONE),
      ('4ch_dense_1e', (2, 2, 2, 2), True, False, False, 'multiwave', jastrows.JastrowType.NONE),
      ('4ch_block_2e', (2, 2, 2, 2), False, True, False, 'multiwave', jastrows.JastrowType.NONE),
      ('4ch_trion_imbal', (1, 1, 2, 2), True, True, False, 'multiwave', jastrows.JastrowType.NONE),
      ('4ch_complex', (2, 2, 2, 2), True, True, True, 'multiwave', jastrows.JastrowType.NONE),
      ('4ch_null_env_jastrow', (2, 2, 2, 2), True, True, False, 'null', jastrows.JastrowType.BILAYER),
  )
  def test_folx_vs_default_laplacian_parity_on_moire_hamiltonian(
      self, nspins, full_det, use_2e, complex_output, envelope_kind, jastrow
  ):
    """folx forward Laplacian matches default Laplacian to high precision."""
    net, sim, prim, atoms, charges = _make_moire_bilayer_setup(
        nspins,
        full_det=full_det,
        complex_output=complex_output,
        envelope_kind=envelope_kind,
        jastrow=jastrow,
        agp=True,
        agp_use_two_electron_stream=use_2e,
    )
    params = net.init(jax.random.PRNGKey(71))
    pos, spins = _random_positions(jax.random.PRNGKey(72), sum(nspins), sim)
    data = networks.FermiNetData(
        positions=pos, spins=spins, atoms=atoms, charges=charges
    )

    common_kwargs = dict(
        f=net.apply,
        charges=charges,
        nspins=nspins,
        lattice=sim,
        moire_lattice=prim,
        mass_e=0.7,
        mass_h=0.45,
        interlayer_distance=20.0,
        dielectric_constant=5.7,
        v_e=0.0,
        v_h=(-2.8e-4, -2.6e-5, -1.6e-5),
        phi_e=0.0,
        phi_h=(-0.45, -3.07, 1.95),
        ewald_gmax=10,
        nlatvec=1,
        include_capacitor=False,
        complex_output=complex_output,
    )
    le_default = moire_hamiltonian.local_energy(
        **common_kwargs, laplacian_method='default'
    )
    le_folx = moire_hamiltonian.local_energy(
        **common_kwargs, laplacian_method='folx'
    )

    e_def, _ = le_default(params, jax.random.PRNGKey(0), data)
    e_flx, _ = le_folx(params, jax.random.PRNGKey(0), data)
    self.assertTrue(np.isfinite(np.real(e_def)) and np.isfinite(np.real(e_flx)))
    np.testing.assert_allclose(e_flx, e_def, rtol=1e-4, atol=1e-4)

  @parameterized.named_parameters(
      ('balanced_kfac_folx', (2, 2, 2, 2), True, True),
      ('imbalanced_trion_kfac_folx', (1, 1, 2, 2), True, True),
      ('block_diag_kfac_folx', (2, 2, 2, 2), False, True),
      ('1e_only_kfac_folx', (2, 2, 2, 2), True, False),
  )
  def test_end_to_end_moire_vmc_training_with_kfac_and_folx(
      self, nspins, full_det, use_2e
  ):
    """Runs end-to-end moire bilayer VMC training with KFAC + folx + AGP."""
    cfg = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg.system.moire.supercell_matrix = ((2, 0), (0, 2))
    cfg.system.moire.nspins = nspins
    cfg.system.moire.ewald_gmax = 8
    cfg.system.moire.include_capacitor = (sum(nspins[:2]) == sum(nspins[2:]))
    cfg.network.determinants = 2
    cfg.network.full_det = full_det
    cfg.network.ferminet.hidden_dims = ((16, 8), (16, 8))
    cfg.network.ferminet.agp = True
    cfg.network.ferminet.agp_use_two_electron_stream = use_2e
    cfg.optim.optimizer = 'kfac'
    cfg.optim.laplacian = 'folx'
    cfg.optim.iterations = 2
    cfg.batch_size = 8
    cfg.mcmc.burn_in = 1
    cfg.mcmc.steps = 2
    cfg.mcmc.pair_prob = 0.0
    cfg.pretrain.method = None
    cfg.pretrain.iterations = 0
    cfg.debug.deterministic = True
    cfg.debug.check_nan = True
    cfg = base_config.resolve(cfg)
    self.assertEqual(tuple(cfg.system.electrons), nspins)
    self.assertEqual(cfg.system.make_local_energy_kwargs['ewald_gmax'], 8)

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg.log.save_path = tmpdir
      cfg.log.save_frequency = 1.0
      train.train(cfg)

  def test_end_to_end_kfac_separate_spin_channels_and_ckpt_resume(self):
    """Tests 2-ch separate_spin_channels KFAC + AGP checkpoint restore/resume."""
    cfg = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg.system.moire.supercell_matrix = ((2, 0), (0, 2))
    cfg.system.moire.nspins = (2, 2)
    cfg.system.moire.ewald_gmax = 8
    cfg.network.determinants = 2
    cfg.network.ferminet.hidden_dims = ((16, 6), (16, 8))
    cfg.network.ferminet.separate_spin_channels = True
    cfg.network.ferminet.use_last_layer = False
    cfg.network.ferminet.agp = True
    cfg.network.ferminet.agp_use_two_electron_stream = True
    cfg.optim.optimizer = 'kfac'
    cfg.optim.laplacian = 'folx'
    cfg.optim.iterations = 2
    cfg.batch_size = 8
    cfg.mcmc.burn_in = 1
    cfg.mcmc.steps = 2
    cfg.mcmc.pair_prob = 0.0
    cfg.pretrain.method = None
    cfg.pretrain.iterations = 0
    cfg.debug.deterministic = True
    cfg.debug.check_nan = True
    cfg = base_config.resolve(cfg)
    self.assertEqual(tuple(cfg.system.electrons), (2, 2))

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg.log.save_path = tmpdir
      cfg.log.save_frequency = 0.0  # save checkpoint every step
      train.train(cfg)

      # Standalone checkpoint.restore(filename) without expected_agp_layout
      # continues to work, and passing networks.agp_checkpoint_layout() enforces
      # full metadata checks (hidden_dims, 2e symmetry, pairing, jastrow).
      ckpt_file = checkpoint.find_last_checkpoint(tmpdir)
      self.assertIsNotNone(ckpt_file)
      with np.load(ckpt_file, allow_pickle=True) as raw_ckpt:
        self.assertIn('agp_layout', raw_ckpt)
      restored = checkpoint.restore(ckpt_file)
      self.assertIn('agp', restored[2])

      net_ok, _, _, _, _ = _make_moire_bilayer_setup(
          (2, 2),
          determinants=2,
          hidden_dims=((16, 6), (16, 8)),
          separate_spin_channels=True,
          use_last_layer=False,
          agp=True,
          agp_use_two_electron_stream=True,
          agp_two_electron_symmetric=True,
      )
      good_layout = networks.agp_checkpoint_layout((2, 2), net_ok.options)
      restored_checked = checkpoint.restore(
          ckpt_file, expected_agp_layout=good_layout
      )
      self.assertIn('agp', restored_checked[2])

      # Standalone check rejects both 2e symmetry mismatch and depth mismatch.
      bad_sym_layout = dict(good_layout, agp_two_electron_symmetric=False)
      with self.assertRaisesRegex(ValueError, 'AGP checkpoint layout mismatch'):
        checkpoint.restore(ckpt_file, expected_agp_layout=bad_sym_layout)
      bad_depth_layout = dict(good_layout, hidden_dims=[[16, 6]])
      with self.assertRaisesRegex(ValueError, 'AGP checkpoint layout mismatch'):
        checkpoint.restore(ckpt_file, expected_agp_layout=bad_depth_layout)

      # Resuming via train.py with mismatched hidden_dims is also rejected.
      cfg_bad_depth = copy.deepcopy(cfg)
      cfg_bad_depth.network.ferminet.hidden_dims = ((16, 6),)
      cfg_bad_depth.optim.optimizer = 'none'
      cfg_bad_depth.optim.iterations = 3
      with self.assertRaisesRegex(ValueError, 'AGP checkpoint layout mismatch'):
        train.train(cfg_bad_depth)

      # Resume from saved checkpoint (t_init > 0), even if config carries
      # pretrain settings from an inherited template.
      cfg_resume = copy.deepcopy(cfg)
      cfg_resume.optim.iterations = 3
      cfg_resume.pretrain.method = 'uhf'
      cfg_resume.pretrain.iterations = 5
      train.train(cfg_resume)

      # Mismatched 2e symmetry convention (identical tensor shapes) is rejected.
      cfg_bad_sym = copy.deepcopy(cfg)
      cfg_bad_sym.network.ferminet.agp_two_electron_symmetric = False
      cfg_bad_sym.optim.optimizer = 'none'
      cfg_bad_sym.optim.iterations = 3
      with self.assertRaisesRegex(ValueError, 'AGP checkpoint layout mismatch'):
        train.train(cfg_bad_sym)

      # Restoring an AGP checkpoint into a Slater run is rejected in train.py.
      cfg_slater = copy.deepcopy(cfg)
      cfg_slater.network.ferminet.agp = False
      cfg_slater.optim.optimizer = 'none'
      cfg_slater.optim.iterations = 3
      with self.assertRaisesRegex(ValueError, 'contains AGP parameters'):
        train.train(cfg_slater)

  def test_checkpoint_rejects_pairing_mode_and_slater_to_agp_mismatches(self):
    """Checks agp_layout guards for pairing mode and Slater->AGP restores."""
    # 1. Shape-identical 4-channel full_det=False interlayer vs intralayer.
    cfg_inter = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
    cfg_inter.system.moire.supercell_matrix = ((2, 0), (0, 2))
    cfg_inter.system.moire.nspins = (2, 2, 2, 2)
    cfg_inter.system.moire.ewald_gmax = 8
    cfg_inter.network.determinants = 2
    cfg_inter.network.full_det = False
    cfg_inter.network.ferminet.hidden_dims = ((16, 8),)
    cfg_inter.network.ferminet.agp = True
    cfg_inter.network.ferminet.agp_pairing = 'interlayer'
    cfg_inter.optim.optimizer = 'adam'
    cfg_inter.optim.laplacian = 'folx'
    cfg_inter.optim.iterations = 1
    cfg_inter.batch_size = 4
    cfg_inter.mcmc.burn_in = 1
    cfg_inter.mcmc.steps = 1
    cfg_inter.mcmc.pair_prob = 0.0
    cfg_inter.pretrain.method = None
    cfg_inter.pretrain.iterations = 0
    cfg_inter.debug.deterministic = True
    cfg_inter = base_config.resolve(cfg_inter)

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg_inter.log.save_path = tmpdir
      cfg_inter.log.save_frequency = 0.0
      train.train(cfg_inter)

      cfg_intra = copy.deepcopy(cfg_inter)
      cfg_intra.network.ferminet.agp_pairing = 'intralayer'
      cfg_intra.optim.optimizer = 'none'
      cfg_intra.optim.iterations = 2
      with self.assertRaisesRegex(ValueError, 'AGP checkpoint layout mismatch'):
        train.train(cfg_intra)

      cfg_dense = copy.deepcopy(cfg_inter)
      cfg_dense.network.full_det = True
      cfg_dense.optim.optimizer = 'none'
      cfg_dense.optim.iterations = 2
      with self.assertRaisesRegex(ValueError, 'AGP checkpoint layout mismatch'):
        train.train(cfg_dense)

    # 2. Slater checkpoint has no agp_layout key and cannot restore into AGP.
    cfg_slater = copy.deepcopy(cfg_inter)
    cfg_slater.network.ferminet.agp = False
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg_slater.log.save_path = tmpdir
      cfg_slater.log.save_frequency = 0.0
      train.train(cfg_slater)

      ckpt_file = checkpoint.find_last_checkpoint(tmpdir)
      self.assertIsNotNone(ckpt_file)
      with np.load(ckpt_file, allow_pickle=True) as raw_ckpt:
        self.assertNotIn('agp_layout', raw_ckpt)

      cfg_agp = copy.deepcopy(cfg_slater)
      cfg_agp.network.ferminet.agp = True
      cfg_agp.optim.optimizer = 'none'
      cfg_agp.optim.iterations = 2
      with self.assertRaisesRegex(ValueError, 'Expected AGP parameters'):
        train.train(cfg_agp)

  @parameterized.named_parameters(
      ('1x1_2ch_real', (1, 1), True, False, 0),
      ('1x1_2ch_complex', (1, 1), True, True, 0),
      ('1x1_4ch_pol', (1, 0, 1, 0), True, False, 0),
      ('1x1_4ch_block_states', (1, 1, 1, 1), False, False, 2),
      ('1x1_mixed_4ch_block', (1, 2, 1, 2), False, True, 0),
  )
  def test_one_by_one_agp_determinants(
      self, nspins, full_det, complex_output, states
  ):
    """Checks 1x1 AGP blocks through logdet_matmul's det1d fast path."""
    net, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins,
        full_det=full_det,
        complex_output=complex_output,
        states=states,
        agp=True,
        agp_use_two_electron_stream=True,
    )
    params = net.init(jax.random.PRNGKey(81))
    pos, spins = _random_positions(jax.random.PRNGKey(82), sum(nspins), sim)
    sign, logabs = net.apply(params, pos, spins, atoms, charges)
    expected_shape = (states,) if states > 0 else ()
    self.assertEqual(sign.shape, expected_shape)
    self.assertEqual(logabs.shape, expected_shape)
    self.assertTrue(np.all(np.isfinite(logabs)))

  @parameterized.named_parameters(
      ('4ch_dense_2e', (2, 2, 2, 2), True, True, False, False, False, (), ((16, 8), (16, 8))),
      ('4ch_block_2e', (2, 2, 2, 2), False, True, False, False, False, (), ((16, 8), (16, 8))),
      ('4ch_trion_imbal', (1, 1, 2, 2), True, True, True, False, False, (), ((16, 8), (16, 8))),
      ('4ch_single_layer_fallback', (0, 0, 2, 2), True, True, False, False, False, (), ((16, 8), (16, 8))),
      ('2ch_sep_spin_mismatched_2e', (2, 2), True, True, False, False, True, (), ((16, 6), (16, 8))),
      ('2ch_sep_spin_use_last', (2, 2), True, True, False, True, True, (), ((16, 6), (16, 8))),
      ('2ch_1e_only', (2, 3), True, False, True, False, False, (), ((16, 8), (16, 8))),
      ('4ch_schnet_ee', (2, 1, 2, 1), True, True, False, False, False, (6, 6), ((16, 8), (16, 8))),
  )
  def test_all_agp_parameters_have_nonzero_gradients(
      self,
      nspins,
      full_det,
      use_2e,
      bias_orbitals,
      use_last_layer,
      separate_spin,
      schnet_ee,
      hidden_dims,
  ):
    """Every parameter leaf receives finite, non-zero gradient (no dead params)."""
    net, sim, _, atoms, charges = _make_moire_bilayer_setup(
        nspins,
        full_det=full_det,
        hidden_dims=hidden_dims,
        bias_orbitals=bias_orbitals,
        use_last_layer=use_last_layer,
        separate_spin_channels=separate_spin,
        schnet_ee=schnet_ee,
        agp=True,
        agp_use_two_electron_stream=use_2e,
    )
    params = net.init(jax.random.PRNGKey(91))
    pos, spins = _random_positions(jax.random.PRNGKey(92), sum(nspins), sim)

    def loss_fn(p):
      _, logabs = net.apply(p, pos, spins, atoms, charges)
      return logabs

    grads = jax.grad(loss_fn)(params)
    for path, grad_leaf in jax.tree_util.tree_leaves_with_path(grads):
      path_str = ''.join(str(k) for k in path)
      self.assertTrue(
          np.all(np.isfinite(grad_leaf)), f'Non-finite grad at {path_str}'
      )
      self.assertGreater(
          float(jnp.linalg.norm(grad_leaf)),
          0.0,
          f'Dead (zero-gradient) parameter at {path_str}',
      )

  def test_train_rejects_pretrain_with_agp(self):
    """train.train fails fast if HF or UHF pretraining is combined with AGP."""
    for method in ('hf', 'uhf'):
      cfg = WSe2WS2_MoSe2_vh13_ve13_3shell_scaled.get_config()
      cfg.system.moire.supercell_matrix = ((2, 0), (0, 2))
      cfg.system.moire.nspins = (2, 0, 2, 0)
      cfg.system.moire.ewald_gmax = 8
      cfg.network.ferminet.hidden_dims = ((16, 8),)
      cfg.network.ferminet.agp = True
      cfg.pretrain.method = method
      cfg.pretrain.iterations = 5
      cfg.optim.iterations = 1
      cfg.batch_size = 4
      cfg = base_config.resolve(cfg)
      with tempfile.TemporaryDirectory() as tmpdir:
        cfg.log.save_path = tmpdir
        with self.assertRaisesRegex(ValueError, 'pretraining is not supported'):
          train.train(cfg)

  def test_validation_errors(self):
    """Checks clear ValueError diagnostics for invalid AGP options."""
    charges = jnp.ones((1,), dtype=jnp.float32)

    with self.assertRaisesRegex(ValueError, 'agp_pairing'):
      networks.make_fermi_net(
          (2, 2), charges, ndim=2, hidden_dims=((8, 4),), agp=True,
          agp_pairing='invalid',
      )

    with self.assertRaisesRegex(ValueError, '2 or 4 fermion channels'):
      networks.make_fermi_net(
          (1, 1, 1, 1, 1, 1), charges, ndim=2, hidden_dims=((8, 4),), agp=True,
          agp_pairing='interlayer',
      )

    with self.assertRaisesRegex(ValueError, 'even number'):
      networks.make_fermi_net(
          (1, 1, 1), charges, ndim=2, hidden_dims=((8, 4),), agp=True,
          agp_pairing='intralayer',
      )

    with self.assertRaisesRegex(ValueError, 'PRE_ORBITAL'):
      networks.make_fermi_net(
          (2, 2), charges, ndim=2, hidden_dims=((8, 4),),
          envelope=envelopes.make_sto_envelope(),
          agp=True, agp_use_two_electron_stream=True,
      )

    with self.assertRaisesRegex(ValueError, 'positive two-electron'):
      networks.make_fermi_net(
          (2, 2), charges, ndim=2, hidden_dims=((8, 0),),
          agp=True, agp_use_two_electron_stream=True,
      )


if __name__ == '__main__':
  absltest.main()
