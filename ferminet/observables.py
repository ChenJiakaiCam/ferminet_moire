# Copyright 2023 DeepMind Technologies Limited.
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

"""Monte Carlo evaluation of quantum observables."""
from typing import Any, Callable, Optional, Tuple

import chex
from ferminet import constants
from ferminet import density
from ferminet import mcmc
from ferminet import networks
from ferminet.utils import scf
import jax
import jax.numpy as jnp
import kfac_jax
import ml_collections
import numpy as np


@chex.dataclass
class DensityState:
  """The state of the MCMC chain used to compute the density matrix.

  Attributes:
    t: time step, not distributed over devices
    positions: walker positions, shape (devices, nelectrons, ndim).
    probabilities: walker probabilities, shape (devices, nelectrons)
    move_width: MCMC move width, shape (devices)
    pmove: probability of move being accepted, shape (update_frequency)
    mo_coeff: coefficients of Scf approximation, needed for checkpointing. Not
      distributed over devices.
  """

  # Similarly to networks.FermiNetData, this dataclass needs to be used for
  # vmap/pmap in_axes arguments, and so the types need to be flexible.
  t: Any  # int
  positions: Any  # array
  probabilities: Any  # array
  move_width: Any  # array
  pmove: Any  # array
  mo_coeff: Any  # array


Observable = Callable[[networks.ParamTree,
                       networks.FermiNetData,
                       Optional[DensityState]],
                      jnp.ndarray]

DensityUpdate = Callable[[Any,
                          networks.ParamTree,
                          networks.FermiNetData,
                          DensityState],
                         DensityState]


def make_observable_fns(fns, pmap: bool = True):
  """Transform batchless functions to functions averaged over a batch.

  Args:
    fns: arbitrary structure of functions with signatures fn(params, x) ->
      results, where params is the network parameters, x is a configuration of
      electron positions, and result is a scalar.
    pmap: if true, also apply a pmap transformation and take the mean over the
      pmap.

  Returns:
    corresponding structure of functions which act on a batch of electron
    configurations and return the mean over the batch.
  """

  def transform(fn):
    data_axes = networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0)
    batch_fn = jax.vmap(fn, in_axes=(None, data_axes, 0))
    if pmap:
      def mean_fn(params, data, state):
        batch_vals = batch_fn(params, data, state)
        mean_vals = jax.tree_util.tree_map(
            lambda x: jnp.nanmean(x, axis=0), batch_vals
        )
        return constants.pmean(mean_vals)

      # only return from first device, since pmean makes them all the same
      return lambda *args: jax.tree_util.tree_map(
          lambda x: x[0], constants.pmap(mean_fn)(*args)
      )
    else:
      return lambda *args: jax.tree_util.tree_map(
          lambda x: jnp.nanmean(x, axis=0), batch_fn(*args)
      )

  return jax.tree_util.tree_map(transform, fns)


def make_s2(
    signed_network: networks.FermiNetLike,
    nspins: Tuple[int, ...],
    assign_spin: bool = True,
    states: int = 0,
) -> Observable:
  """Evaluates the S^2 operator of a wavefunction.

  See Wang et al, J. Chem. Phys. 102, 3477 (1995).

  Args:
    signed_network: network callable which takes the network parameters and a
      single (batchless) configuration of electrons and returns the sign and log
      of the network.
    nspins: tuple of spin up and down electrons.
    assign_spin: True if the spin configuration (S_z) is fixed, false if sampled
    states: Number of excited states (0 if doing conventional ground state VMC,
      1 if doing ground state VMC using machinery for excited states).

  Returns:
    callable with same arguments as the network and returns the contribution to
    the Monte Carlo estimate of the S^2 expectation value of the wavefunction at
    the given configuration of electrons.
  """

  def s2_estimator(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      state: Optional[DensityState] = None,
  ) -> jnp.ndarray:
    """Returns the S^2 contribution from a single electron configuration x."""
    del state  # only included for consistency in the interface

    if sum(nspins) == 1:  # one-electron case is trivial - always singlet
      return jnp.eye(states) * 0.75 if states else jnp.asarray(0.75)

    if assign_spin:
      # Without loss of generality, N_a >= N_b.
      # <S^2> = (N_a - N_b)/2 ((N_a - N_b)/2 +1) + N_b
      #          + 2 \int \Gamma^{abba}(r_1 r_2|r_1 r_2) dr_1 dr_2
      # For S=M_s, M_s = (N_a - N_b)/2, the first term is the exact value of
      # S^2. The spin contamination is hence the incomplete cancellation of
      # the second and third terms.
      # Compute the contribution to S^2 from the diagonal pair densities.
      na, nb = sorted(nspins, reverse=True)
      s2_diagonal = (na - nb) / 2 * ((na - nb) / 2 + 1) + nb
      s2 = s2_diagonal
    else:
      # Following Löwdin 1955, the action of S^2 on psi with generic spins is
      # given by -N(N-4)/4 psi + \sum_{i<j} psi_ij, where psi_ij is the
      # wavef'n with spins of i and j swapped.
      n = sum(nspins)
      s2 = -n * (n - 4) / 4

    if states:
      state_matrix_network = networks.make_state_matrix(signed_network, states)
      sign_psi, log_psi = state_matrix_network(
          params, data.positions, data.spins, data.atoms, data.charges)
      log_psi_max = jnp.max(log_psi)
      psi = sign_psi * jnp.exp(log_psi - log_psi_max)  # avoid underflow
    else:
      sign_psi, log_psi = signed_network(params, data.positions, data.spins,
                                         data.atoms, data.charges)

    if assign_spin:
      if states:
        # Instead of evaluating local operator E_x[\psi^-1(x) O \psi(x)],
        # evaluate the matrices A_ij = O \psi_i(x_j) and B_ij = \psi_i(x_j) and
        # return E[A @ B^-1], analogous to how the matrix of local energies is
        # computed.
        s2 = s2 * psi  # promote s2 from a scalar to a matrix  # pyrefly: ignore[unbound-name]
        xa, xb = jnp.split(
            jnp.reshape(data.positions, (states, sum(nspins), -1)),
            nspins[:1], axis=-2)
        def _inner(ib, val):
          ia, s2 = val
          xx = xa.at[:, ia].set(xb[:, ib]), xb.at[:, ib].set(xa[:, ia])
          xx = jnp.reshape(jnp.concatenate(xx, axis=1), -1)
          sign_psi_swap, log_psi_swap = state_matrix_network(
              params, xx, data.spins, data.atoms, data.charges)
          # Minus sign from reordering electron positions such that alpha
          # electrons come first.
          # out to be numerically unstable.
          s2 -= sign_psi_swap * jnp.exp(log_psi_swap - log_psi_max)
          return ia, s2
      else:
        # Convert to (nalpha, ndim) and (nbeta, ndim) tensors.
        xa, xb = jnp.split(
            jnp.reshape(data.positions, (sum(nspins), -1)), nspins[:1], axis=-2)
        def _inner(ib, val):
          ia, s2 = val
          xx = xa.at[ia].set(xb[ib]), xb.at[ib].set(xa[ia])
          xx = jnp.reshape(jnp.concatenate(xx), -1)
          sign_psi_swap, log_psi_swap = signed_network(params, xx, data.spins,
                                                       data.atoms, data.charges)
          # Minus sign from reordering electron positions such that alpha
          # electrons come first.
          s2 -= sign_psi * sign_psi_swap * jnp.exp(log_psi_swap - log_psi)
          return ia, s2

      def _outer(ia, s2):
        return jax.lax.fori_loop(0, nspins[1], _inner, (ia, s2))[1]

      s2 = jax.lax.fori_loop(0, nspins[0], _outer, s2)

      if states:
        s2 = jnp.linalg.solve(psi, s2)
    else:
      if states:
        raise NotImplementedError('S^2 estimation for excited states is only '
                                  'implemented for spin-assigned wavefunctions')
      def _inner(ib, val):
        ia, s2 = val
        xx = data.spins.at[ia].set(data.spins[ib])
        xx = xx.at[ib].set(data.spins[ia])
        sign_psi_swap, log_psi_swap = signed_network(
            params, data.positions, xx, data.atoms, data.charges)
        # Unlike in the fixed-spin case, the wavefunction has no privileged
        # ordering of electrons due to their spin.
        s2 += sign_psi * sign_psi_swap * jnp.exp(log_psi_swap - log_psi)
        return ia, s2

      def _outer(ia, s2):
        return jax.lax.fori_loop(0, ia, _inner, (ia, s2))[1]

      s2 = jax.lax.fori_loop(0, n, _outer, s2)  # pyrefly: ignore[unbound-name]

    return s2

  return s2_estimator


def make_dipole(
    signed_network: networks.FermiNetLike,
    states: int = 0,
) -> Observable:
  """Evaluates the dipole moment of a wavefunction.

  Args:
    signed_network: network callable which takes the network parameters and a
      single (batchless) configuration of electrons and returns the sign and log
      of the network.
    states: Number of excited states (0 if doing conventional ground state VMC,
      1 if doing ground state VMC using machinery for excited states).

  Returns:
    callable with same arguments as the network and returns the contribution to
    the Monte Carlo estimate of the dipole moment of the wavefunction at the
    given configuration of electrons.
  """

  def dipole_estimator(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      state: Optional[DensityState] = None,
  ) -> jnp.ndarray:
    """Returns the dipole moment from a single electron configuration x."""
    del state  # only included for consistency in the interface
    if states:
      state_matrix_network = networks.make_state_matrix(signed_network, states)
      sign_psi, log_psi = state_matrix_network(
          params, data.positions, data.spins, data.atoms, data.charges)
      log_psi_max = jnp.max(log_psi)
      psi = sign_psi * jnp.exp(log_psi - log_psi_max)  # avoid underflow
      mean_pos = jnp.sum(jnp.reshape(data.positions, (states, -1, 3)), axis=1)
      moment = jnp.linalg.solve(
          psi[None], jnp.einsum('ij,ik->jik', mean_pos, psi))
    else:
      # the dipole moment is trivial in this case - it's just the expected
      # position of an electron, or the center of mass of the electron density
      moment = jnp.sum(jnp.reshape(data.positions, (-1, 3)), axis=0)

    return moment

  return dipole_estimator


def make_density_matrix(
    signed_network: networks.FermiNetLike,
    pos: jnp.ndarray,
    cfg: ml_collections.ConfigDict,
    ckpt_state: Optional[DensityState] = None) -> Tuple[
        DensityState, DensityUpdate, Observable]:
  """Evaluates the density matrix of a wavefunction.

  Args:
    signed_network: network callable which takes the network parameters and a
      single (batchless) configuration of electrons and returns the sign and log
      of the network.
    pos: Position of the electron walkers, used to initialize a parallel chain
      of walkers needed for Monte Carlo estimates of the one-electron reduced
      density matrix.
    cfg: Config for the experiment.
    ckpt_state: Optional state loaded from checkpoint

  Returns:
    The initial state of the parallel MCMC chain, a function to update the chain
    and a function that computes a single sample of the Monte Carlo estimate at
    a given electron position and parallel chain position.
  """

  nstates = cfg.system.states or 1
  device_batch_size = pos.shape[1]

  scf_approx = scf.Scf(
      molecule=cfg.system.molecule,
      restricted=False,  # compute dm for both spins
      nelectrons=cfg.system.electrons,
      basis=cfg.observables.density_basis)
  scf_approx.run()
  scf_approx.mo_coeff = jax.experimental.multihost_utils.broadcast_one_to_all(
      scf_approx.mo_coeff
  )

  if ckpt_state is not None:
    t = ckpt_state.t
    rprime_pos = ckpt_state.positions
    rprime_prob = ckpt_state.probabilities
    move_width = ckpt_state.move_width
    pmove = ckpt_state.pmove
    scf_approx.mo_coeff = ckpt_state.mo_coeff
  else:
    t = 0
    pos = pos.copy().reshape(-1, 3)
    data_shape = (jax.local_device_count(), device_batch_size * nstates)
    idx = np.random.randint(
        low=0,
        high=pos.shape[0] - 1,
        size=np.prod(data_shape),
    )

    # r' positions
    # In the case of excited states, keep the array flat
    rprime_pos = pos[idx].reshape(*data_shape, -1)
    rprime_pos = kfac_jax.utils.broadcast_all_local_devices(
        rprime_pos, axis_name=constants.PMAP_AXIS_NAME)
    rprime_prob = jnp.ones(rprime_pos.shape[:-1])
    rprime_prob = kfac_jax.utils.broadcast_all_local_devices(
        rprime_prob, axis_name=constants.PMAP_AXIS_NAME)
    # MCMC move width for r' Monte Carlo sampling
    move_width = kfac_jax.utils.replicate_all_local_devices(
        jnp.asarray([0.1]), axis_name=constants.PMAP_AXIS_NAME
    )
    pmove = np.zeros(cfg.mcmc.adapt_frequency)

  density_state = DensityState(t=t,
                               positions=rprime_pos,
                               probabilities=rprime_prob,
                               move_width=move_width,
                               pmove=pmove,
                               mo_coeff=scf_approx.mo_coeff)

  rprime_step = density.make_rprime_mcmc_step(
      steps=cfg.mcmc.steps,
      ndim=cfg.system.ndim,
      blocks=1,
      nspins=cfg.system.electrons,
      device_batch_size=device_batch_size * nstates,
      scf_approx=scf_approx,
  )

  if cfg.system.states:
    signed_net = networks.make_state_matrix(signed_network, cfg.system.states)
  else:
    signed_net = signed_network
  batch_signed_net = jax.vmap(
      signed_net, in_axes=(None, 0, 0, 0, 0), out_axes=0,)

  def density_update(key,
                     params: networks.ParamTree,
                     data: networks.FermiNetData,
                     state: DensityState) -> DensityState:
    for _ in range(1000 if state.t == 0 else 1):  # burn-in on the first step
      key, mcmc_key = kfac_jax.utils.p_split(key)

      rprime_data = networks.FermiNetData(
          positions=state.positions,
          spins=data.spins,
          atoms=data.atoms,
          charges=data.charges,
      )

      rprime_data, rprime_probs, rprime_pmove = rprime_step(
          params=params,
          data=rprime_data,
          mcmc_key=mcmc_key,
          mcmc_width=state.move_width)

      move_width, pmoves = mcmc.update_mcmc_width(state.t,
                                                  state.move_width,
                                                  cfg.mcmc.adapt_frequency,
                                                  rprime_pmove,
                                                  state.pmove)
    return DensityState(t=state.t+1,
                        positions=rprime_data.positions,  # pyrefly: ignore[unbound-name]
                        probabilities=rprime_probs,  # pyrefly: ignore[unbound-name]
                        move_width=move_width,  # pyrefly: ignore[unbound-name]
                        pmove=pmoves,  # pyrefly: ignore[unbound-name]
                        mo_coeff=state.mo_coeff)

  def density_estimator(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      state: Optional[DensityState] = None,
  ) -> jnp.ndarray:
    assert state is not None
    return density.get_rho(
        batch_signed_net,
        params,
        cfg.system.ndim,
        data.positions,
        data.spins,
        data.charges,
        cfg.system.electrons,
        data.atoms,
        state.positions,
        state.probabilities,
        scf_approx)

  return density_state, density_update, density_estimator


def make_layer_pseudospin(
    signed_network: networks.FermiNetLike,
    nspins: Tuple[int, ...],
) -> Observable:
  """Evaluates mean per-particle layer pseudospin ``(<sigma_x>, <sigma_y>, <sigma_z>)``.

  Uses the exact continuous-spin derivative identities (Li et al.,
  arXiv:2503.11756, SI Sec. IV):
    - ``(sigma_i^z Psi) / Psi = -i d(log Psi) / d s_i``
    - ``(sigma_i^+ Psi) / Psi = exp(+2 i s_i) (1 + i d(log Psi) / d s_i) / 2``
    - ``(sigma_i^- Psi) / Psi = exp(-2 i s_i) (1 - i d(log Psi) / d s_i) / 2``
    - ``sigma_x = sigma^+ + sigma^-``, ``sigma_y = -i (sigma^+ - sigma^-)``.

  Returns an array of shape ``(3,)`` containing ``(sigma_x, sigma_y, sigma_z)``
  averaged over all ``N = sum(nspins)`` particles for a single walker.
  """
  from ferminet.moire import spinor_hamiltonian  # pylint: disable=g-import-not-at-top
  from ferminet.moire import tmd_homobilayer  # pylint: disable=g-import-not-at-top

  counts = tuple(
      tmd_homobilayer.require_strict_int(x, f'nspins[{i}]', min_value=0)
      for i, x in enumerate(nspins)
  )
  n_tot = sum(counts)
  if n_tot <= 0:
    raise ValueError(f'nspins must contain at least one particle, got {nspins}.')

  def _layer_pseudospin(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      state: Optional[DensityState] = None,
  ) -> jnp.ndarray:
    del state
    p_b, p_t, s_plus, s_minus = spinor_hamiltonian.continuous_spin_pauli_ratios(
        signed_network,
        params,
        data.positions,
        data.spins,
        data.atoms,
        data.charges,
    )
    sx = jnp.real(jnp.mean(s_plus + s_minus))
    sy = jnp.real(jnp.mean(-1.0j * (s_plus - s_minus)))
    sz = jnp.real(jnp.mean(p_b - p_t))
    return jnp.stack([sx, sy, sz], axis=0)

  return _layer_pseudospin


def make_channel_layer_pseudospin(
    signed_network: networks.FermiNetLike,
    nspins: Tuple[int, ...],
) -> Observable:
  """Evaluates per-spin/valley-channel layer pseudospin.

  For length-1 or length-2 ``nspins``, returns shape ``(2, 3)`` (rows: up, down;
  zeros for an unoccupied channel). For multi-valley ``len(nspins) >= 2``,
  returns shape ``(len(nspins), 3)`` (one row per channel).
  """
  from ferminet.moire import spinor_hamiltonian  # pylint: disable=g-import-not-at-top
  from ferminet.moire import tmd_homobilayer  # pylint: disable=g-import-not-at-top

  counts = tuple(
      tmd_homobilayer.require_strict_int(x, f'nspins[{i}]', min_value=0)
      for i, x in enumerate(nspins)
  )
  if not counts or sum(counts) <= 0:
    raise ValueError(
        f'nspins must contain at least one particle, got {nspins!r}.'
    )
  padded_counts = counts if len(counts) >= 2 else (counts[0], 0)

  def _channel_pseudospin(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      state: Optional[DensityState] = None,
  ) -> jnp.ndarray:
    del state
    p_b, p_t, s_plus, s_minus = spinor_hamiltonian.continuous_spin_pauli_ratios(
        signed_network,
        params,
        data.positions,
        data.spins,
        data.atoms,
        data.charges,
    )
    sx = jnp.real(s_plus + s_minus)
    sy = jnp.real(-1.0j * (s_plus - s_minus))
    sz = jnp.real(p_b - p_t)
    zero3 = jnp.zeros((3,), dtype=data.positions.dtype)
    rows = []
    offset = 0
    for count in padded_counts:
      if count > 0:
        sl = slice(offset, offset + count)
        rows.append(
            jnp.stack(
                [jnp.mean(sx[sl]), jnp.mean(sy[sl]), jnp.mean(sz[sl])],
                axis=0,
            )
        )
        offset += count
      else:
        rows.append(zero3)
    return jnp.stack(rows, axis=0)

  return _channel_pseudospin


def make_chern_polarization(
    lattice: jnp.ndarray | np.ndarray,
    nspins: Tuple[int, ...],
) -> Observable:
  """Evaluates single-point many-body Chern polarization operators ``Z_alpha(G)``.

  Implements Eq. (6)-(7) of Li et al. (arXiv:2503.11756) / Kang et al.
  (PRL 126, 016402, 2021) / Gilardoni et al. (PRB 106, L161106, 2022):

    ``Z_alpha(G) = exp(i G . sum_{i in alpha} r_i^alpha)``
    ``rho_alpha = <Z_alpha(G_1 + G_2)> / (<Z_alpha(G_1)> <Z_alpha(G_2)>)``
    ``Arg[rho_alpha] / pi -> C_alpha mod 2`` (in the thermodynamic limit).

  Returns a real array of shape ``(2, 6)`` for ``alpha in (up, down)`` where
  each row holds:
    ``[Re Z(G_1), Im Z(G_1), Re Z(G_2), Im Z(G_2), Re Z(G_1+G_2), Im Z(G_1+G_2)]``
  (all zeros for an unoccupied spin channel).

  IMPORTANT:
    1. The single-point Chern marker formula ``Arg[rho_alpha]/pi -> C_alpha mod 2``
       is designed for **integer per-spin fillings** ``N_alpha % N_cell == 0``
       (which is sufficient for ``N_alpha M^-1 in Z^{2x2}``, ``L_sim = L_prim @ M``).
       Under primitive translations, ``Z_alpha(G_j)`` is symmetry-allowed in a
       translation eigenstate iff row ``j`` of ``N_alpha M^-1`` is integer;
       however, symmetry allowance alone at fractional filling does NOT guarantee
       a quantized single-point Chern number (and translation-symmetry-breaking
       states can exhibit nonzero ``<Z>`` even when translation eigenstates vanish).
    2. For production Chern evaluation, ALWAYS average the logged complex
       ``Z_alpha(G)`` components over equilibrated inference steps FIRST and
       then call ``chern_marker_from_polarizations`` on the averaged ``Z``.
       Do NOT average per-step ``Arg[rho_alpha] / pi`` values.
  """
  from ferminet.moire import tmd_homobilayer  # pylint: disable=g-import-not-at-top

  lat_np = np.asarray(lattice, dtype=np.float64)
  if lat_np.shape != (2, 2):
    raise ValueError(
        f'make_chern_polarization expects a (2, 2) lattice, got {lat_np.shape}.'
    )
  counts = tuple(
      tmd_homobilayer.require_strict_int(x, f'nspins[{i}]', min_value=0)
      for i, x in enumerate(nspins)
  )
  if not counts or sum(counts) <= 0:
    raise ValueError(
        f'nspins must contain at least one particle, got {nspins!r}.'
    )
  padded_counts = counts if len(counts) >= 2 else (counts[0], 0)
  n_tot = sum(padded_counts)

  # Supercell reciprocal lattice vectors G_1, G_2 (rows of 2 pi L^-1).
  rec_np = 2.0 * np.pi * np.linalg.inv(lat_np)
  g_mat_np = np.stack([rec_np[0], rec_np[1], rec_np[0] + rec_np[1]], axis=0)

  def _eval_channel(r_sum: jnp.ndarray, g_mat: jnp.ndarray) -> jnp.ndarray:
    phases = g_mat @ r_sum  # (3,)
    c = jnp.cos(phases)
    s = jnp.sin(phases)
    return jnp.stack([c[0], s[0], c[1], s[1], c[2], s[2]], axis=0)

  def _chern_pol(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      state: Optional[DensityState] = None,
  ) -> jnp.ndarray:
    del params, state
    coords = jnp.reshape(data.positions, (n_tot, 2))
    g_mat = jnp.asarray(g_mat_np, dtype=coords.dtype)
    zero6 = jnp.zeros((6,), dtype=coords.dtype)
    rows = []
    offset = 0
    for count in padded_counts:
      if count > 0:
        rows.append(
            _eval_channel(jnp.sum(coords[offset : offset + count], axis=0), g_mat)
        )
        offset += count
      else:
        rows.append(zero6)
    return jnp.stack(rows, axis=0)

  return _chern_pol


def make_spatial_exchange_parity(
    signed_network: networks.FermiNetLike,
    nspins: Tuple[int, ...],
    ndim: int = 2,
    species: str = 'both',
    complex_output: bool = False,
) -> Callable[
    [networks.ParamTree, networks.FermiNetData, Optional[DensityState]],
    dict[str, jnp.ndarray],
]:
  """Evaluates exact local opposite-spin spatial exchange parity estimators.

  For a fixed-spin wavefunction ``Psi(R)`` whose opposite-spin electrons occupy
  channels ``(0, 1)`` with ``(1, 1)`` occupancy and/or whose opposite-spin holes
  occupy channels ``(2, 3)`` with ``(1, 1)`` occupancy, computes the local
  exchange estimator ``P_s(R) = Re[Psi(P_s R) / Psi(R)]`` (holding ``spins``
  fixed) and the corresponding exchange-odd weight estimator
  ``w_odd,s(R) = (1 - P_s(R)) / 2``, satisfying:
    - ``E_{|Psi|^2}[P_s(R)] = <Psi|P_s|Psi> / <Psi|Psi>``
    - ``E_{|Psi|^2}[w_odd,s(R)] = ||(1 - P_s) Psi / 2||^2 / ||Psi||^2``.

  Args:
    signed_network: Batchless wavefunction callable returning ``(sign, logabs)``
      (or ``(phase, logabs)`` when ``complex_output=True``).
    nspins: Particle counts per fermion channel.
    ndim: Spatial dimension of each particle coordinate (default 2).
    species: Which opposite-spin species to evaluate: ``'e'`` (channels 0 & 1),
      ``'h'`` (channels 2 & 3), or ``'both'`` (both e and h).
    complex_output: Set True when ``signed_network`` returns ``(phase, logabs)``
      from a complex wavefunction.

  Returns:
    Observable callable ``(params, data, state=None)`` returning a dict with:
      - ``{'p_e', 'odd_e'}`` when ``species='e'``,
      - ``{'p_h', 'odd_h'}`` when ``species='h'``,
      - ``{'p_e', 'p_h', 'odd_e', 'odd_h'}`` when ``species='both'``.
  """
  if isinstance(ndim, bool) or not isinstance(ndim, (int, np.integer)) or int(ndim) < 1:
    raise ValueError(f'ndim must be a positive integer, got {ndim!r}.')
  ndim_int = int(ndim)

  if not isinstance(species, str):
    raise ValueError(
        f"species must be one of 'e', 'h', or 'both', got {species!r}."
    )
  species_norm = species.strip().lower()
  if species_norm not in ('e', 'h', 'both'):
    raise ValueError(
        f"Unknown species={species!r}; expected one of 'e', 'h', or 'both'."
    )

  counts = []
  for i, n in enumerate(nspins):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
      raise ValueError(
          f'nspins[{i}] must be a non-negative integer, got {n!r}.'
      )
    counts.append(int(n))
  counts_t = tuple(counts)
  n_ch = len(counts_t)
  n_total = sum(counts_t)

  do_e = species_norm in ('e', 'both')
  do_h = species_norm in ('h', 'both')

  if do_e and not (n_ch in (2, 4, 6) and counts_t[0] == 1 and counts_t[1] == 1):
    raise ValueError(
        f"species='{species_norm}' requires electron channels (0, 1) to have "
        f'(1, 1) occupancy with len(nspins) in (2, 4, 6), got nspins={counts_t}.'
    )
  if do_h and not (n_ch in (4, 6) and counts_t[2] == 1 and counts_t[3] == 1):
    raise ValueError(
        f"species='{species_norm}' requires hole channels (2, 3) to have "
        f'(1, 1) occupancy with len(nspins) in (4, 6), got nspins={counts_t}.'
    )

  e0, e1 = 0, 1
  h0 = counts_t[0] + counts_t[1] if n_ch >= 4 else 0
  h1 = h0 + 1

  def _swap_coords(pos: jnp.ndarray, i: int, j: int) -> jnp.ndarray:
    coords = jnp.reshape(pos, (n_total, ndim_int))
    swapped = coords.at[i].set(coords[j]).at[j].set(coords[i])
    return jnp.reshape(swapped, pos.shape)

  def _local_ratio(
      sign_0: jnp.ndarray,
      log_0: jnp.ndarray,
      sign_p: jnp.ndarray,
      log_p: jnp.ndarray,
  ) -> jnp.ndarray:
    exp_diff = jnp.exp(log_p - log_0)
    if jnp.iscomplexobj(sign_0) or jnp.iscomplexobj(sign_p):
      return jnp.real(sign_p * jnp.conj(sign_0)) * exp_diff
    if complex_output:
      return jnp.cos(sign_p - sign_0) * exp_diff
    return (sign_0 * sign_p) * exp_diff

  def _exchange_parity_estimator(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      state: Optional[DensityState] = None,
  ) -> dict[str, jnp.ndarray]:
    del state
    sign_0, log_0 = signed_network(
        params, data.positions, data.spins, data.atoms, data.charges
    )
    out: dict[str, jnp.ndarray] = {}
    if do_e:
      pos_e = _swap_coords(data.positions, e0, e1)
      sign_e, log_e = signed_network(
          params, pos_e, data.spins, data.atoms, data.charges
      )
      p_e = _local_ratio(sign_0, log_0, sign_e, log_e)
      out['p_e'] = p_e
      out['odd_e'] = 0.5 * (1.0 - p_e)
    if do_h:
      pos_h = _swap_coords(data.positions, h0, h1)
      sign_h, log_h = signed_network(
          params, pos_h, data.spins, data.atoms, data.charges
      )
      p_h = _local_ratio(sign_0, log_0, sign_h, log_h)
      out['p_h'] = p_h
      out['odd_h'] = 0.5 * (1.0 - p_h)
    return out

  return _exchange_parity_estimator


def chern_marker_from_polarizations(
    z_mean: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
  """Computes ``(rho_alpha, Arg[rho_alpha] / pi)`` from averaged ``Z_alpha``.

  Args:
    z_mean: Averaged output of ``make_chern_polarization``, shape ``(2, 6)``
      (or ``(6,)`` for a single channel).

  Returns:
    ``(rho, arg_over_pi)`` complex128 and float64 arrays of shape ``(2,)``
    (or scalars if input was 1D), with ``nan`` for unoccupied / zero-denominator
    channels.
  """
  arr = np.asarray(z_mean, dtype=np.float64)
  is_1d = arr.ndim == 1
  if is_1d:
    arr = arr[None, :]
  z1 = arr[:, 0] + 1.0j * arr[:, 1]
  z2 = arr[:, 2] + 1.0j * arr[:, 3]
  z12 = arr[:, 4] + 1.0j * arr[:, 5]
  denom = z1 * z2
  valid = np.abs(denom) > 1e-15
  rho = np.full((arr.shape[0],), np.nan + 1.0j * np.nan, dtype=np.complex128)
  arg_over_pi = np.full((arr.shape[0],), np.nan, dtype=np.float64)
  rho[valid] = z12[valid] / denom[valid]
  arg_over_pi[valid] = np.angle(rho[valid]) / np.pi
  if is_1d:
    return rho[0], arg_over_pi[0]
  return rho, arg_over_pi
