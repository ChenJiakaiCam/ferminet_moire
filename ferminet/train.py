# Copyright 2020 DeepMind Technologies Limited.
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

"""Core training loop for neural QMC in JAX."""

import contextlib
import functools
import importlib
import os
import time
from typing import Mapping, Optional, Sequence, Tuple, Union

from absl import logging
import chex
from ferminet import checkpoint
from ferminet import constants
from ferminet import curvature_tags_and_blocks
from ferminet import envelopes
from ferminet import hamiltonian
from ferminet import loss as qmc_loss_functions
from ferminet import mcmc
from ferminet import networks
from ferminet import observables
from ferminet import pretrain
from ferminet import psiformer
from ferminet.pbc import envelopes as pbc_envelopes
from ferminet.pbc import feature_layer as pbc_feature_layer
from ferminet.pbc import hamiltonian as pbc_hamiltonian
from ferminet.utils import statistics
from ferminet.utils import system
from ferminet.utils import utils
from ferminet.utils import writers
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import kfac_jax
import ml_collections
import numpy as np
import optax
from typing_extensions import Protocol


def _assign_spin_configuration(
    nelectrons: Union[int, Sequence[int]], #For bilayers this should be (N_e_up, N_e_down, N_h_up, N_h_down)
    nbeta: Optional[int] = None, #Just to support the original input for spin down electrons, omit it for our 4-fermion case.
    batch_size: int = 1,
) -> jnp.ndarray:
  """Returns the spin/species configuration for a fixed particle partition."""
  if isinstance(nelectrons, int):
    if nbeta is None:
      raise ValueError('nbeta must be provided when nelectrons is an int.')
    nelectrons = (nelectrons, nbeta)
  if len(nelectrons) == 2:
    spins = jnp.concatenate((jnp.ones(nelectrons[0]), -jnp.ones(nelectrons[1])))
  else:
    spins = jnp.repeat(
        jnp.arange(len(nelectrons), dtype=jnp.float32),
        jnp.asarray(nelectrons),
    ) #Convert nelectrons to array with length nelectrons and spin labels. E.g. nelectrons = (2,1,2,3) gives spins = (0,0,1,2,2,3,3,3)
    
  return jnp.tile(spins[None], reps=(batch_size, 1)) # Copy the same spins to each batch_size number of walkers.


def init_electrons(  
    key,
    molecule: Sequence[system.Atom],
    electrons: Sequence[int],
    batch_size: int,
    init_width: float,
    core_electrons: Mapping[str, int] = {},
    max_iter: int = 10_000,
    ndim: int = 3,
    lattice: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Initializes electron positions around each atom or uniformly in a PBC cell.

  Args:
    key: JAX RNG state.
    molecule: system.Atom objects making up the molecule.
    electrons: Number of particles in each spin/species channel. For ordinary
      electron systems, (N_up, N_down). For electron-hole bilayers, either
      (N_e, N_h) for two channels or (N_e_up, N_e_down, N_h_up, N_h_down)
      for four channels. For periodic systems, counts are per simulation
      supercell.
    batch_size: total number of MCMC configurations to generate across all
      devices.
    init_width: width of (atom-centred) Gaussian used to generate initial
      electron configurations.
    core_electrons: mapping of element symbol to number of core electrons
      included in the pseudopotential.
    max_iter: maximum number of iterations to try to find a valid initial
        electron configuration for each atom. If reached, all electrons are
        initialised from a Gaussian distribution centred on the origin.
        
    ndim: dimensionality of the space.
    lattice: optional (ndim, ndim) periodic cell matrix (columns are cell
      vectors). If provided and the molecule has zero total nuclear charge
      (e.g., a ghost atom in HEG or 2D moire systems), walkers are initialized
      uniformly in fractional cell coordinates.

  Returns:
    array of (batch_size, (nalpha+nbeta)*ndim) of initial (random) electron
    positions in the initial MCMC configurations and ndim is the dimensionality
    of the space (i.e. typically 3), and array of (batch_size, (nalpha+nbeta))
    of spin configurations, where 1 and -1 indicate alpha and beta electrons
    respectively.
  """
  total_electrons = sum(atom.charge - core_electrons.get(atom.symbol, 0)
                        for atom in molecule) #i.e. total number of electrons from atoms, excluding added free electrons
  
  if lattice is not None and total_electrons == 0:
    #If there's no atoms in PBC, assign electron positions uniformly in the unit cell
    lat = jnp.asarray(lattice)
    cell_ndim = lat.shape[0]
    nelectrons = sum(electrons)
    key, subkey = jax.random.split(key)
    fractional = jax.random.uniform(
        subkey, shape=(batch_size, nelectrons, cell_ndim)
    )
    electron_positions = jnp.reshape(
        fractional @ lat.T, (batch_size, nelectrons * cell_ndim)
    )
    electron_spins = _assign_spin_configuration(
        electrons, batch_size=batch_size
    )
    return electron_positions, electron_spins

  niter = 0
  
  if total_electrons != sum(electrons):
    if len(molecule) == 1:
      atomic_spin_configs = [electrons]
    else:
      raise NotImplementedError('No initialization policy yet '
                                'exists for charged molecules.')
  else:
    atomic_spin_configs = [
        (atom.element.nalpha - core_electrons.get(atom.symbol, 0) // 2,
         atom.element.nbeta - core_electrons.get(atom.symbol, 0) // 2)
        for atom in molecule
    ]
    assert sum(sum(x) for x in atomic_spin_configs) == sum(electrons)
    while (
        tuple(sum(x) for x in zip(*atomic_spin_configs)) != electrons
        and niter < max_iter
    ):
      i = np.random.randint(len(atomic_spin_configs))
      nalpha, nbeta = atomic_spin_configs[i]
      atomic_spin_configs[i] = nbeta, nalpha
      niter += 1

  if tuple(sum(x) for x in zip(*atomic_spin_configs)) == electrons:
    # Assign each electron to an atom initially.
    electron_positions = []
    for i in range(len(electrons)):
      for j in range(len(molecule)):
        atom_position = jnp.asarray(molecule[j].coords)
        electron_positions.append(
            jnp.tile(atom_position, atomic_spin_configs[j][i]))
    electron_positions = jnp.concatenate(electron_positions)
  else:
    logging.warning(
        'Failed to find a valid initial electron configuration after %i'
        ' iterations. Initializing all electrons from a Gaussian distribution'
        ' centred on the origin. This might require increasing the number of'
        ' iterations used for pretraining and MCMC burn-in. Consider'
        ' implementing a custom initialisation.',
        niter,
    )
    electron_positions = jnp.zeros(shape=(ndim * sum(electrons),))

  # Create a batch of configurations with a Gaussian distribution about each
  # atom.
  key, subkey = jax.random.split(key)
  electron_positions += (
      jax.random.normal(subkey, shape=(batch_size, electron_positions.size))
      * init_width
  )

  electron_spins = _assign_spin_configuration(
      electrons, batch_size=batch_size
  )

  return electron_positions, electron_spins


# All optimizer states (KFAC and optax-based).
OptimizerState = Union[optax.OptState, kfac_jax.Optimizer.State]
OptUpdateResults = Tuple[networks.ParamTree, Optional[OptimizerState],
                         jnp.ndarray,
                         Optional[qmc_loss_functions.AuxiliaryLossData]]


class OptUpdate(Protocol):

  def __call__(
      self,
      params: networks.ParamTree,
      data: networks.FermiNetData,
      opt_state: optax.OptState | None,
      key: chex.PRNGKey,
  ) -> OptUpdateResults:
    """Evaluates the loss and gradients and updates the parameters accordingly.

    Args:
      params: network parameters.
      data: electron positions, spins and atomic positions.
      opt_state: optimizer internal state.
      key: RNG state.

    Returns:
      Tuple of (params, opt_state, loss, aux_data), where params and opt_state
      are the updated parameters and optimizer state, loss is the evaluated loss
      and aux_data auxiliary data (see AuxiliaryLossData docstring).
    """


StepResults = Tuple[
    networks.FermiNetData,
    networks.ParamTree,
    Optional[optax.OptState],
    jnp.ndarray,
    qmc_loss_functions.AuxiliaryLossData,
    jnp.ndarray,
]


class Step(Protocol):

  def __call__(
      self,
      data: networks.FermiNetData,
      params: networks.ParamTree,
      state: OptimizerState,
      key: chex.PRNGKey,
      mcmc_width: jnp.ndarray,
  ) -> StepResults:
    """Performs one set of MCMC moves and an optimization step.

    Args:
      data: batch of MCMC configurations, spins and atomic positions.
      params: network parameters.
      state: optimizer internal state.
      key: JAX RNG state.
      mcmc_width: width of MCMC move proposal. See mcmc.make_mcmc_step.

    Returns:
      Tuple of (data, params, state, loss, aux_data, pmove).
        data: Updated MCMC configurations drawn from the network given the
          *input* network parameters.
        params: updated network parameters after the gradient update.
        state: updated optimization state.
        loss: energy of system based on input network parameters averaged over
          the entire set of MCMC configurations.
        aux_data: AuxiliaryLossData object also returned from evaluating the
          loss of the system.
        pmove: probability that a proposed MCMC move was accepted.
    """


def null_update(
    params: networks.ParamTree,
    data: networks.FermiNetData,
    opt_state: Optional[optax.OptState],
    key: chex.PRNGKey,
) -> OptUpdateResults:
  """Performs an identity operation with an OptUpdate interface."""
  del data, key
  return params, opt_state, jnp.zeros(1), None


def make_opt_update_step(evaluate_loss: qmc_loss_functions.LossFn,
                         optimizer: optax.GradientTransformation) -> OptUpdate:
  """Returns an OptUpdate function for performing a parameter update."""

  # Differentiate wrt parameters (argument 0)
  loss_and_grad = jax.value_and_grad(evaluate_loss, argnums=0, has_aux=True)

  def opt_update(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      opt_state: Optional[optax.OptState],
      key: chex.PRNGKey,
  ) -> OptUpdateResults:
    """Evaluates the loss and gradients and updates the parameters using optax."""
    assert opt_state is not None
    (loss, aux_data), grad = loss_and_grad(params, key, data)
    grad = constants.pmean(grad)
    updates, opt_state = optimizer.update(grad, opt_state, params)
    params = optax.apply_updates(params, updates)  # pyrefly: ignore[bad-assignment]
    return params, opt_state, loss, aux_data

  return opt_update


def make_loss_step(evaluate_loss: qmc_loss_functions.LossFn) -> OptUpdate:
  """Returns an OptUpdate function for evaluating the loss."""

  def loss_eval(
      params: networks.ParamTree,
      data: networks.FermiNetData,
      opt_state: Optional[optax.OptState],
      key: chex.PRNGKey,
  ) -> OptUpdateResults:
    """Evaluates just the loss and gradients with an OptUpdate interface."""
    loss, aux_data = evaluate_loss(params, key, data)
    return params, opt_state, loss, aux_data

  return loss_eval


def make_training_step(
    mcmc_step,
    optimizer_step: OptUpdate,
    reset_if_nan: bool = False,
) -> Step:
  """Factory to create traning step for non-KFAC optimizers.

  Args:
    mcmc_step: Callable which performs the set of MCMC steps. See make_mcmc_step
      for creating the callable.
    optimizer_step: OptUpdate callable which evaluates the forward and backward
      passes and updates the parameters and optimizer state, as required.
    reset_if_nan: If true, reset the params and opt state to the state at the
      previous step when the loss is NaN

  Returns:
    step, a callable which performs a set of MCMC steps and then an optimization
    update. See the Step protocol for details.
  """
  @functools.partial(constants.pmap, donate_argnums=(0, 1, 2))
  def step(
      data: networks.FermiNetData,
      params: networks.ParamTree,
      state: Optional[optax.OptState],
      key: chex.PRNGKey,
      mcmc_width: jnp.ndarray,
  ) -> StepResults:
    """A full update iteration (except for KFAC): MCMC steps + optimization."""
    # MCMC loop
    mcmc_key, loss_key = jax.random.split(key, num=2)
    data, pmove = mcmc_step(params, data, mcmc_key, mcmc_width)

    # Optimization step
    new_params, new_state, loss, aux_data = optimizer_step(
        params=params,
        data=data,
        opt_state=state,
        key=loss_key,
    )
    if reset_if_nan:
      new_params = jax.lax.cond(jnp.isnan(loss),
                                lambda: params,
                                lambda: new_params)
      new_state = jax.lax.cond(jnp.isnan(loss),
                               lambda: state,
                               lambda: new_state)
    return data, new_params, new_state, loss, aux_data, pmove  # pyrefly: ignore[bad-return]

  return step


def make_kfac_training_step(
    mcmc_step,
    damping: float,
    optimizer: kfac_jax.Optimizer,
    reset_if_nan: bool = False) -> Step:
  """Factory to create traning step for KFAC optimizers.

  Args:
    mcmc_step: Callable which performs the set of MCMC steps. See make_mcmc_step
      for creating the callable.
    damping: value of damping to use for each KFAC update step.
    optimizer: KFAC optimizer instance.
    reset_if_nan: If true, reset the params and opt state to the state at the
      previous step when the loss is NaN

  Returns:
    step, a callable which performs a set of MCMC steps and then an optimization
    update. See the Step protocol for details.
  """
  mcmc_step = constants.pmap(mcmc_step, donate_argnums=1)
  shared_mom = kfac_jax.utils.replicate_all_local_devices(
      jnp.zeros([]), axis_name=constants.PMAP_AXIS_NAME
  )
  shared_damping = kfac_jax.utils.replicate_all_local_devices(
      jnp.asarray(damping), axis_name=constants.PMAP_AXIS_NAME
  )
  # Due to some KFAC cleverness related to donated buffers, need to do this
  # to make state resettable
  copy_tree = constants.pmap(
      functools.partial(jax.tree_util.tree_map,
                        lambda x: (1.0 * x).astype(x.dtype)))

  def step(
      data: networks.FermiNetData,
      params: networks.ParamTree,
      state: kfac_jax.Optimizer.State,
      key: chex.PRNGKey,
      mcmc_width: jnp.ndarray,
  ) -> StepResults:
    """A full update iteration for KFAC: MCMC steps + optimization."""
    # KFAC requires control of the loss and gradient eval, so everything called
    # here must be already pmapped.

    # MCMC loop
    mcmc_keys, loss_keys = kfac_jax.utils.p_split(key)
    data, pmove = mcmc_step(params, data, mcmc_keys, mcmc_width)

    if reset_if_nan:
      old_params = copy_tree(params)
      old_state = copy_tree(state)

    # Optimization step
    new_params, new_state, stats = optimizer.step(  # pyrefly: ignore[bad-unpacking]
        params=params,
        state=state,
        rng=loss_keys,
        batch=data,
        momentum=shared_mom,
        damping=shared_damping,
    )

    if reset_if_nan and jnp.any(jnp.isnan(stats['loss'])):
      new_params = old_params  # pyrefly: ignore[unbound-name]
      new_state = old_state  # pyrefly: ignore[unbound-name]
    return data, new_params, new_state, stats['loss'], stats['aux'], pmove  # pyrefly: ignore[bad-return]

  return step  # pyrefly: ignore[bad-return]


def train(cfg: ml_collections.ConfigDict, writer_manager=None):
  """Runs training loop for QMC.

  Args:
    cfg: ConfigDict containing the system and training parameters to run on. See
      base_config.default for more details.
    writer_manager: context manager with a write method for logging output. If
      None, a default writer (ferminet.utils.writers.Writer) is used.

  Raises:
    ValueError: if an illegal or unsupported value in cfg is detected.
  """
  # Device logging
  num_devices = jax.local_device_count()
  num_hosts = jax.device_count() // num_devices
  num_states = cfg.system.get('states', 0) or 1  # avoid 0/1 confusion
  logging.info('Starting QMC with %i XLA devices per host '
               'across %i hosts.', num_devices, num_hosts)
  if cfg.batch_size % (num_devices * num_hosts) != 0:
    raise ValueError('Batch size must be divisible by number of devices, '
                     f'got batch size {cfg.batch_size} for '
                     f'{num_devices * num_hosts} devices.')
  host_batch_size = cfg.batch_size // num_hosts  # batch size per host
  total_host_batch_size = host_batch_size * num_states
  device_batch_size = host_batch_size // num_devices  # batch size per device
  data_shape = (num_devices, device_batch_size)

  # Check if mol is a pyscf molecule and convert to internal representation
  if cfg.system.pyscf_mol:
    cfg.update(
        system.pyscf_mol_to_internal_representation(cfg.system.pyscf_mol))

  from ferminet.moire import geometry as moire_geometry  # pylint: disable=g-import-not-at-top
  from ferminet.moire import uhf_pretrain  # pylint: disable=g-import-not-at-top
  cfg = moire_geometry.apply_moire_anisotropic_config(cfg)
  cfg = moire_geometry.apply_moire_unit_cell_config(cfg)

  # Convert mol config into array of atomic positions and charges
  atoms = jnp.stack([jnp.array(atom.coords) for atom in cfg.system.molecule])
  charges = jnp.array([atom.charge for atom in cfg.system.molecule])
  nspins = cfg.system.electrons

  # Generate atomic configurations for each walker
  batch_atoms = jnp.tile(atoms[None, ...], [device_batch_size, 1, 1])
  batch_atoms = kfac_jax.utils.replicate_all_local_devices(
      batch_atoms, axis_name=constants.PMAP_AXIS_NAME
  )
  batch_charges = jnp.tile(charges[None, ...], [device_batch_size, 1])
  batch_charges = kfac_jax.utils.replicate_all_local_devices(
      batch_charges, axis_name=constants.PMAP_AXIS_NAME
  )

  if cfg.debug.deterministic:
    seed = 23
  else:
    seed = jnp.asarray([1e6 * time.time()])
    seed = int(multihost_utils.broadcast_one_to_all(seed)[0])
  key = jax.random.PRNGKey(seed)

  # extract number of electrons of each spin around each atom removed because
  # of pseudopotentials
  if cfg.system.pyscf_mol:
    cfg.system.pyscf_mol.build()
    core_electrons = {
        atom: ecp_table[0]
        for atom, ecp_table in cfg.system.pyscf_mol._ecp.items()  # pylint: disable=protected-access
    }
    ecp = cfg.system.pyscf_mol.ecp
  else:
    ecp = {}
    core_electrons = {}

  # Create parameters, network, and vmaped/pmaped derivations

  is_agp_network = (
      cfg.network.network_type == 'ferminet'
      and bool(cfg.network.ferminet.get('agp', False))
  )
  use_continuous_spin = bool(cfg.network.get('continuous_spin', False))
  wants_pretrain = (
      bool(cfg.pretrain.method)
      and str(cfg.pretrain.method).lower() != 'none'
      and (cfg.pretrain.iterations or 0) > 0
  )

  if use_continuous_spin:
    if not cfg.network.get('complex', False):
      raise ValueError(
          'cfg.network.continuous_spin=True requires cfg.network.complex=True.'
      )
    if is_agp_network:
      raise ValueError(
          'cfg.network.continuous_spin=True is not supported together with '
          'cfg.network.ferminet.agp=True.'
      )
    if wants_pretrain:
      raise ValueError(
          'Hartree-Fock / UHF pretraining is not supported with '
          'cfg.network.continuous_spin=True. Set cfg.pretrain.method = None '
          'and cfg.pretrain.iterations = 0.'
      )
    if cfg.optim.objective == 'wqmc':
      raise ValueError(
          "cfg.optim.objective='wqmc' is not supported with "
          "cfg.network.continuous_spin=True; use cfg.optim.objective='vmc'."
      )
    if cfg.observables.get('s2', False):
      raise ValueError(
          'cfg.observables.s2=True is not compatible with '
          'cfg.network.continuous_spin=True because data.spins stores '
          'continuous layer-pseudospin angles rather than discrete physical '
          'spins.'
      )
    if cfg.optim.get('spin_energy', 0.0) > 0.0:
      raise ValueError(
          'cfg.optim.spin_energy > 0 is not compatible with '
          'cfg.network.continuous_spin=True.'
      )
    if cfg.system.get('states', 0):
      raise ValueError(
          'Excited states (cfg.system.states > 0) are not yet supported with '
          'cfg.network.continuous_spin=True.'
      )
    if (
        cfg.mcmc.get('scale_by_nuclear_distance', False)
        and cfg.system.get('lattice') is not None
    ):
      raise ValueError(
          'cfg.mcmc.scale_by_nuclear_distance=True is not supported with '
          'periodic cfg.network.continuous_spin=True because cell wrapping '
          'violates detailed balance for nuclear-distance-scaled proposals.'
      )
    if (
        isinstance(cfg.mcmc.steps, bool)
        or not isinstance(cfg.mcmc.steps, (int, np.integer))
        or int(cfg.mcmc.steps) < 1
    ):
      raise ValueError(
          'cfg.mcmc.steps must be a positive integer (>= 1) when '
          f'cfg.network.continuous_spin=True, got {cfg.mcmc.steps!r}.'
      )
    if (
        cfg.mcmc.move_width is None
        or not np.isfinite(float(cfg.mcmc.move_width))
        or float(cfg.mcmc.move_width) <= 0.0
    ):
      raise ValueError(
          'cfg.mcmc.move_width must be finite and positive when '
          f'cfg.network.continuous_spin=True, got {cfg.mcmc.move_width!r}.'
      )
    raw_spin_w = cfg.mcmc.get('spin_move_width', 0.5)
    if (
        raw_spin_w is None
        or not np.isfinite(float(raw_spin_w))
        or float(raw_spin_w) <= 0.0
    ):
      raise ValueError(
          'cfg.mcmc.spin_move_width must be finite and positive when '
          f'cfg.network.continuous_spin=True, got {raw_spin_w!r}.'
      )

  if (
      not is_agp_network
      and not use_continuous_spin
      and cfg.pretrain.method == 'hf'
      and cfg.pretrain.iterations > 0
  ):
    hartree_fock = pretrain.get_hf(
        pyscf_mol=cfg.system.get('pyscf_mol'),
        molecule=cfg.system.molecule,
        nspins=nspins,
        restricted=False,
        basis=cfg.pretrain.basis,
        ecp=ecp,
        core_electrons=core_electrons,
        states=cfg.system.states,
        excitation_type=cfg.pretrain.get('excitation_type', 'ordered'))
    # broadcast the result of PySCF from host 0 to all other hosts
    hartree_fock.mean_field.mo_coeff = multihost_utils.broadcast_one_to_all(
        hartree_fock.mean_field.mo_coeff
    )

  if (
      cfg.system.lattice is not None
      and 'lattice' not in cfg.network.make_feature_layer_kwargs
  ):
    with cfg.ignore_type():
      cfg.network.make_feature_layer_kwargs['lattice'] = cfg.system.lattice
      
  if cfg.network.make_feature_layer_fn:
    feature_layer_module, feature_layer_fn = (
        cfg.network.make_feature_layer_fn.rsplit('.', maxsplit=1))
    feature_layer_module = importlib.import_module(feature_layer_module)
    make_feature_layer: networks.MakeFeatureLayer = getattr(
        feature_layer_module, feature_layer_fn
    )
  elif cfg.system.lattice is not None:
    make_feature_layer = pbc_feature_layer.make_pbc_feature_layer
  else:
    make_feature_layer = networks.make_ferminet_features
  feature_layer = make_feature_layer(
      natoms=charges.shape[0],
      nspins=cfg.system.electrons,
      ndim=cfg.system.ndim,
      rescale_inputs=cfg.network.get('rescale_inputs', False),
      **cfg.network.make_feature_layer_kwargs,
  )

  if cfg.network.make_envelope_fn:
    envelope_module, envelope_fn = (
        cfg.network.make_envelope_fn.rsplit('.', maxsplit=1))
    envelope_module = importlib.import_module(envelope_module)
    make_envelope = getattr(envelope_module, envelope_fn)
    envelope = make_envelope(**cfg.network.make_envelope_kwargs)  # type: envelopes.Envelope
  elif cfg.system.lattice is not None:
    kpoints = pbc_envelopes.make_kpoints(
        cfg.system.lattice, cfg.system.electrons, ndim=cfg.system.ndim
    )
    envelope = pbc_envelopes.make_multiwave_envelope(
        kpoints, **cfg.network.make_envelope_kwargs
    )
  else:
    envelope = envelopes.make_isotropic_envelope()

  use_complex = cfg.network.get('complex', False)
  com_momentum = cfg.network.get('com_momentum', None)
  com_shifts = cfg.network.get('com_shifts', None)
  spatial_exchange_symmetrize = cfg.network.get(
      'spatial_exchange_symmetrize', None
  )
  if cfg.network.network_type == 'ferminet':
    network = networks.make_fermi_net(
        nspins,
        charges,
        ndim=cfg.system.ndim,
        lattice=cfg.system.lattice,
        determinants=cfg.network.determinants,
        states=cfg.system.states,
        envelope=envelope,
        feature_layer=feature_layer,
        jastrow=cfg.network.get('jastrow', 'default'),
        jastrow_kwargs=cfg.network.get('jastrow_kwargs', None),
        bias_orbitals=cfg.network.bias_orbitals,
        full_det=cfg.network.full_det,
        rescale_inputs=cfg.network.get('rescale_inputs', False),
        complex_output=use_complex,
        continuous_spin=use_continuous_spin,
        com_momentum=com_momentum,
        com_shifts=com_shifts,
        spatial_exchange_symmetrize=spatial_exchange_symmetrize,
        **cfg.network.ferminet,
    )
  elif cfg.network.network_type == 'psiformer':
    if (
        spatial_exchange_symmetrize is not None
        and str(spatial_exchange_symmetrize).strip().lower() != 'none'
    ):
      raise ValueError(
          'spatial_exchange_symmetrize is currently supported only for '
          'network_type="ferminet".'
      )
    network = psiformer.make_fermi_net(
        nspins,
        charges,
        ndim=cfg.system.ndim,
        lattice=cfg.system.lattice,
        determinants=cfg.network.determinants,
        states=cfg.system.states,
        envelope=envelope,
        feature_layer=feature_layer,
        jastrow=cfg.network.get('jastrow', 'default'),
        jastrow_kwargs=cfg.network.get('jastrow_kwargs', None),
        bias_orbitals=cfg.network.bias_orbitals,
        rescale_inputs=cfg.network.get('rescale_inputs', False),
        complex_output=use_complex,
        continuous_spin=use_continuous_spin,
        com_momentum=com_momentum,
        com_shifts=com_shifts,
        **cfg.network.psiformer,
    )
  else:
    raise ValueError(
        f'Not a recognized network_type: {cfg.network.network_type!r}'
    )
  key, subkey = jax.random.split(key)
  params = network.init(subkey)  # pyrefly: ignore[unbound-name]
  params = kfac_jax.utils.replicate_all_local_devices(
      params, axis_name=constants.PMAP_AXIS_NAME
  )
  signed_network = network.apply
  # Often just need log|psi(x)|.
  if cfg.system.get('states', 0):
    if cfg.optim.objective == 'vmc_overlap':
      logabs_network = networks.make_state_trace(signed_network,
                                                 cfg.system.states)
    else:
      logabs_network = utils.select_output(
          networks.make_total_ansatz(signed_network,
                                     cfg.system.get('states', 0),
                                     complex_output=use_complex), 1)
  else:
    logabs_network = lambda *args, **kwargs: signed_network(*args, **kwargs)[1]
  batch_network = jax.vmap(
      logabs_network, in_axes=(None, 0, 0, 0, 0), out_axes=0
  )  # batched network

  # Exclusively when computing the gradient wrt the energy for complex
  # wavefunctions, it is necessary to have log(psi) rather than log(|psi|).
  # This is unused if the wavefunction is real-valued.
  if cfg.system.get('states', 0):
    if cfg.optim.objective == 'vmc_overlap':
      # In the case of a penalty method, we actually need all outputs
      # to compute the gradient
      log_network_for_loss = networks.make_state_matrix(signed_network,
                                                        cfg.system.states)
      def log_network(*args, **kwargs):
        phase, mag = log_network_for_loss(*args, **kwargs)
        return mag + 1.j * phase
    else:
      def log_network(*args, **kwargs):
        if not use_complex:
          raise ValueError('This function should never be used if the '
                           'wavefunction is real-valued.')
        meta_net = networks.make_total_ansatz(signed_network,
                                              cfg.system.get('states', 0),
                                              complex_output=True)
        phase, mag = meta_net(*args, **kwargs)
        return mag + 1.j * phase
  else:
    def log_network(*args, **kwargs):
      if not use_complex:
        raise ValueError('This function should never be used if the '
                         'wavefunction is real-valued.')
      phase, mag = signed_network(*args, **kwargs)
      return mag + 1.j * phase

  # Set up checkpointing and restore params/data if necessary
  # Mirror behaviour of checkpoints in TF FermiNet.
  # Checkpoints are saved to save_path.
  # When restoring, we first check for a checkpoint in save_path. If none are
  # found, then we check in restore_path.  This enables calculations to be
  # started from a previous calculation but then resume from their own
  # checkpoints in the event of pre-emption.

  ckpt_save_path = checkpoint.create_save_path(cfg.log.save_path)
  ckpt_restore_path = checkpoint.get_restore_path(cfg.log.restore_path)

  ckpt_restore_filename = (
      checkpoint.find_last_checkpoint(ckpt_save_path) or
      checkpoint.find_last_checkpoint(ckpt_restore_path))

  agp_layout = networks.agp_checkpoint_layout(nspins, network.options)

  moire_uhf = None
  if ckpt_restore_filename:
    (t_init,
     data,
     params,
     opt_state_ckpt,
     mcmc_width_ckpt,
     density_state_ckpt) = checkpoint.restore(
         ckpt_restore_filename,
         cfg.batch_size,
         expected_agp_layout=agp_layout,
     )
    if not is_agp_network and isinstance(params, dict) and 'agp' in params:
      raise ValueError(
          'Restored checkpoint contains AGP parameters, but AGP is disabled '
          '(cfg.network.ferminet.agp=False).'
      )
    if t_init == 0 and is_agp_network and wants_pretrain:
      raise ValueError(
          'Hartree-Fock / UHF orbital pretraining is not supported with AGP '
          'FermiNet (cfg.network.ferminet.agp=True). Set '
          'cfg.pretrain.method = None and cfg.pretrain.iterations = 0 '
          '(as in Lou et al., Phys. Rev. X 14, 021030, 2024).'
      )
  else:
    if is_agp_network and wants_pretrain:
      raise ValueError(
          'Hartree-Fock / UHF orbital pretraining is not supported with AGP '
          'FermiNet (cfg.network.ferminet.agp=True). Set '
          'cfg.pretrain.method = None and cfg.pretrain.iterations = 0 '
          '(as in Lou et al., Phys. Rev. X 14, 021030, 2024).'
      )
    logging.info('No checkpoint found. Training new model.')
    if (
        uhf_pretrain.is_uhf_pretrain_method(cfg.pretrain.method)
        and cfg.pretrain.iterations > 0
    ):
      moire_uhf = uhf_pretrain.solve_and_broadcast_moire_uhf(cfg, seed=seed)
    key, subkey = jax.random.split(key)
    # make sure data on each host is initialized differently
    subkey = jax.random.fold_in(subkey, jax.process_index())
    # create electron state (position and spin)
    if moire_uhf is not None and bool(
        cfg.pretrain.get('init_walkers_from_uhf', True)
    ):
      pos = moire_uhf.sample_initial_positions(
          subkey,
          batch_size=total_host_batch_size,
          burn_in_steps=int(cfg.pretrain.get('init_walker_burn_in', 50)),
      )
      spins = _assign_spin_configuration(
          cfg.system.electrons, batch_size=total_host_batch_size
      )
    else:
      if use_continuous_spin:
        # Split subkey BEFORE calling init_electrons so position and continuous
        # spin-angle draws use completely disjoint PRNG streams (note:
        # init_electrons calls jax.random.split(key) internally, where
        # split(k)[1] == fold_in(k, 1)). When use_continuous_spin is False,
        # subkey is passed unchanged for bit-for-bit backward compatibility.
        pos_key, spin_key = jax.random.split(subkey)
      else:
        pos_key = subkey
        spin_key = None
      pos, spins = init_electrons(
          pos_key,
          cfg.system.molecule,
          cfg.system.electrons,
          batch_size=total_host_batch_size,
          init_width=cfg.mcmc.init_width,
          core_electrons=core_electrons,
          ndim=cfg.system.ndim,
          lattice=cfg.system.lattice,
      )
      if use_continuous_spin:
        # Uniform continuous layer-spin angles s_i in [0, 2 pi) (Li et al.,
        # arXiv:2503.11756, Sec. IV.E).
        spins = jax.random.uniform(
            spin_key,
            shape=(total_host_batch_size, sum(cfg.system.electrons)),
            minval=0.0,
            maxval=2.0 * jnp.pi,
        )

    # If PBC, map electrons back to the simulation cell
    if cfg.system.lattice is not None:
      rec = 2 * jnp.pi * jnp.linalg.inv(cfg.system.lattice)
      pos = mcmc.map_to_simulation_cell(
          pos, cfg.system.lattice, rec, cfg.system.ndim
      )

    # For excited states, each device has a batch of walkers, where each walker
    # is nstates * nelectrons. The vmap over nstates is handled in the function
    # created in make_total_ansatz
    pos = jnp.reshape(pos, data_shape + (-1,))
    pos = kfac_jax.utils.broadcast_all_local_devices(
        pos, axis_name=constants.PMAP_AXIS_NAME
    )
    spins = jnp.reshape(spins, data_shape + (-1,))
    spins = kfac_jax.utils.broadcast_all_local_devices(
        spins, axis_name=constants.PMAP_AXIS_NAME
    )
    data = networks.FermiNetData(
        positions=pos, spins=spins, atoms=batch_atoms, charges=batch_charges
    )

    t_init = 0
    opt_state_ckpt = None
    mcmc_width_ckpt = None
    density_state_ckpt = None
    
  is_host_zero = jax.process_index() == 0

  # Set up logging and observables
  pair_prob = float(cfg.mcmc.get('pair_prob', 0.0))
  pair_width_scale = float(cfg.mcmc.get('pair_width_scale', 1.0))
  pair_min_fraction = float(cfg.mcmc.get('pair_min_fraction', 2.0 / 3.0))
  use_multiscale_pair_mcmc = bool(
      cfg.mcmc.get('multiscale_pair_mcmc', False)
  )
  n_e_mcmc, n_h_mcmc = mcmc._resolve_layer_counts(nspins, None)
  use_pair_mcmc = (pair_prob > 0.0) and (n_e_mcmc > 0) and (n_h_mcmc > 0)
  if use_continuous_spin and use_pair_mcmc:
    raise ValueError(
        'cfg.network.continuous_spin=True cannot be combined with '
        'cfg.mcmc.pair_prob > 0.'
    )
  if use_continuous_spin and use_multiscale_pair_mcmc:
    raise ValueError(
        'cfg.network.continuous_spin=True cannot be combined with '
        'cfg.mcmc.multiscale_pair_mcmc=True.'
    )
  if use_multiscale_pair_mcmc and pair_prob > 0.0:
    raise ValueError(
        'cfg.mcmc.multiscale_pair_mcmc=True cannot be combined with '
        'cfg.mcmc.pair_prob > 0.'
    )
  train_schema = ['step', 'energy', 'ewmean', 'ewvar', 'pmove']
  if use_pair_mcmc:
    train_schema += [
        'pmove_normal',
        'pmove_pair',
        'pmove_pair_active',
        'pair_map_reject_rate',
        'pair_mh_reject_rate',
        'mean_num_pairs',
        'width_normal',
        'width_pair',
    ]
  elif use_multiscale_pair_mcmc:
    train_schema += [
        'pmove_normal',
        'pmove_rel',
        'pmove_com',
        'pmove_unp',
        'mean_eh_min_dist',
        'width_normal',
        'width_rel',
        'width_com',
        'width_unp',
    ]
  elif use_continuous_spin:
    train_schema += [
        'pmove_pos',
        'pmove_spin',
        'pmove_joint',
        'width_pos',
        'width_spin',
    ]

  if cfg.system.states and is_host_zero:
    energy_matrix_file = open(
        os.path.join(ckpt_save_path, 'energy_matrix.npy'), 'ab')

  observable_fns = {}
  observable_states = {}  # only relevant for density matrix
  if cfg.observables.s2:
    observable_fns['s2'] = observables.make_s2(
        signed_network,
        nspins,
        states=cfg.system.states)
    observable_states['s2'] = None
    train_schema += ['s2']
    if cfg.system.states and is_host_zero:
      s2_matrix_file = open(
          os.path.join(ckpt_save_path, 's2_matrix.npy'), 'ab')
  if cfg.observables.dipole:
    observable_fns['dipole'] = observables.make_dipole(
        signed_network,
        states=cfg.system.states)
    observable_states['dipole'] = None
    train_schema += ['mu_x', 'mu_y', 'mu_z']
    if cfg.system.states and is_host_zero:
      dipole_matrix_file = open(
          os.path.join(ckpt_save_path, 'dipole_matrix.npy'), 'ab')
  if cfg.observables.get('layer_pseudospin', False):
    if not use_continuous_spin:
      raise ValueError(
          'cfg.observables.layer_pseudospin=True requires '
          'cfg.network.continuous_spin=True.'
      )
    if cfg.system.get('states', 0):
      raise ValueError(
          'cfg.observables.layer_pseudospin=True is not supported with '
          'excited states (cfg.system.states > 0).'
      )
    observable_fns['layer_pseudospin'] = observables.make_layer_pseudospin(
        signed_network, nspins
    )
    observable_states['layer_pseudospin'] = None
    train_schema += ['sigma_x', 'sigma_y', 'sigma_z']
  moire_lat_for_chern = None
  if (
      cfg.system.get('make_local_energy_kwargs')
      and 'moire_lattice' in cfg.system.make_local_energy_kwargs
  ):
    moire_lat_for_chern = cfg.system.make_local_energy_kwargs['moire_lattice']
  raw_chern_pol = cfg.observables.get('chern_polarization', False)
  if raw_chern_pol is None:
    if (
        moire_lat_for_chern is not None
        and cfg.system.lattice is not None
        and cfg.system.ndim == 2
    ):
      from ferminet.moire import tmd_homobilayer as _tmd_chern  # pylint: disable=g-import-not-at-top
      use_chern_pol = _tmd_chern.is_chern_polarization_well_defined(
          moire_lat_for_chern, cfg.system.lattice, nspins
      )
    else:
      use_chern_pol = False
  else:
    use_chern_pol = bool(raw_chern_pol)

  chern_channel_names = (
      ('up', 'dn')
      if len(nspins) <= 2
      else tuple(f'ch{i}' for i in range(len(nspins)))
  )
  if use_chern_pol:
    if cfg.system.lattice is None or cfg.system.ndim != 2:
      raise ValueError(
          'cfg.observables.chern_polarization=True requires a 2D periodic '
          'cfg.system.lattice.'
      )
    if cfg.system.get('states', 0):
      raise ValueError(
          'cfg.observables.chern_polarization=True is not supported with '
          'excited states (cfg.system.states > 0).'
      )
    if moire_lat_for_chern is not None:
      from ferminet.moire import tmd_homobilayer as _tmd_chern  # pylint: disable=g-import-not-at-top
      if not _tmd_chern.is_chern_polarization_well_defined(
          moire_lat_for_chern, cfg.system.lattice, nspins
      ):
        trans_ok = _tmd_chern.chern_polarization_translation_allowed(
            moire_lat_for_chern, cfg.system.lattice, nspins
        )
        logging.warning(
            'cfg.observables.chern_polarization=True is enabled for nspins=%s '
            'with fractional per-spin filling (N_alpha %% N_cell != 0). The '
            'single-point Chern marker is only guaranteed to quantize for '
            'integer per-spin fillings; per-channel primitive-translation '
            'allowance for (Z1, Z2, Z12) is %s (channels with False vanish in '
            'translation eigenstates unless translation symmetry is broken). '
            'Always average complex z_* columns over equilibrated inference '
            'steps before calling observables.chern_marker_from_polarizations.',
            nspins,
            trans_ok,
        )
    observable_fns['chern_polarization'] = observables.make_chern_polarization(
        cfg.system.lattice, nspins
    )
    observable_states['chern_polarization'] = None
    for ch_name in chern_channel_names:
      train_schema.append(f'chern_arg_{ch_name}')
    for ch_name in chern_channel_names:
      train_schema += [
          f'z_{ch_name}_g1_re',
          f'z_{ch_name}_g1_im',
          f'z_{ch_name}_g2_re',
          f'z_{ch_name}_g2_im',
          f'z_{ch_name}_g12_re',
          f'z_{ch_name}_g12_im',
      ]
  # Do this *before* creating density matrix function, as that is a special case
  observable_fns = observables.make_observable_fns(observable_fns)

  if cfg.observables.density:
    (observable_states['density'],
     density_update,
     observable_fns['density']) = observables.make_density_matrix(
         signed_network, data.positions, cfg, density_state_ckpt)
    # Because the density matrix can be quite large, even without excited
    # states, we always save it directly to .npy file instead of writing to CSV
    if is_host_zero:
      density_matrix_file = open(
          os.path.join(ckpt_save_path, 'density_matrix.npy'), 'ab')
    # custom pmaping just for density matrix function
    pmap_density_axes = observables.DensityState(t=None,
                                                 positions=0,
                                                 probabilities=0,
                                                 move_width=0,
                                                 pmove=None,
                                                 mo_coeff=None)
    density_estimator = observable_fns['density']
    def _mean_density(params, data, state):
      return constants.pmean(density_estimator(params, data, state))
    pmap_fn = constants.pmap(_mean_density,
                             in_axes=(0, 0, pmap_density_axes))
    observable_fns['density'] = lambda *a, **kw: pmap_fn(*a, **kw)[0]

  # Initialisation done. We now want to have different PRNG streams on each
  # device. Shard the key over devices
  sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

  # Pretraining to match Hartree-Fock

  if (
      t_init == 0
      and cfg.pretrain.method == 'hf'
      and cfg.pretrain.iterations > 0
  ):
    pretrain_spins = spins[0, 0]  # pyrefly: ignore[unbound-name]
    batch_orbitals = jax.vmap(
        network.orbitals, in_axes=(None, 0, 0, 0, 0), out_axes=0
    )
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    params, data.positions = pretrain.pretrain_hartree_fock(
        params=params,
        positions=data.positions,
        spins=pretrain_spins,
        atoms=data.atoms,
        charges=data.charges,
        batch_network=batch_network,  # pyrefly: ignore[bad-argument-type]
        batch_orbitals=batch_orbitals,
        network_options=network.options,
        sharded_key=subkeys,
        electrons=cfg.system.electrons,
        scf_approx=hartree_fock,  # pyrefly: ignore[unbound-name]
        iterations=cfg.pretrain.iterations,
        batch_size=device_batch_size,
        scf_fraction=cfg.pretrain.get('scf_fraction', 0.0),
        states=cfg.system.states,
    )
  elif (
      t_init == 0
      and moire_uhf is not None
      and cfg.pretrain.iterations > 0
  ):
    pretrain_spins = spins[0, 0]  # pyrefly: ignore[unbound-name]
    batch_orbitals = jax.vmap(
        network.orbitals, in_axes=(None, 0, 0, 0, 0), out_axes=0
    )
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    params, data.positions = uhf_pretrain.pretrain_moire_uhf(
        params=params,
        positions=data.positions,
        spins=pretrain_spins,
        atoms=data.atoms,
        charges=data.charges,
        batch_network=batch_network,
        batch_orbitals=batch_orbitals,
        network_options=network.options,
        sharded_key=subkeys,
        uhf_scf=moire_uhf,
        iterations=cfg.pretrain.iterations,
        batch_size=device_batch_size,
        lr=float(cfg.pretrain.get('lr', 3.0e-4)),
        scf_fraction=float(cfg.pretrain.get('scf_fraction', 1.0)),
        mcmc_steps=int(cfg.pretrain.get('mcmc_steps', 10)),
        adapt_frequency=int(cfg.mcmc.get('adapt_frequency', 25)),
    )

  # Main training

  # Construct MCMC step
  atoms_to_mcmc = atoms if cfg.mcmc.scale_by_nuclear_distance else None
  pair_prob = float(cfg.mcmc.get('pair_prob', 0.0))
  pair_radius = float(cfg.mcmc.get('pair_radius', 0.0))
  pair_lattice = cfg.mcmc.get('pair_lattice', None)
  moire_cfg = cfg.system.get('moire')
  if not use_multiscale_pair_mcmc and pair_prob > 0.0 and pair_radius <= 0.0:
    interlayer_d = 0.0
    if (
        moire_cfg is not None
        and moire_cfg.get('interlayer_distance') is not None
    ):
      interlayer_d = float(moire_cfg.interlayer_distance)
    elif 'interlayer_distance' in cfg.system.make_local_energy_kwargs:
      interlayer_d = float(
          cfg.system.make_local_energy_kwargs['interlayer_distance']
      )
    if interlayer_d > 0.0:
      pair_radius = 1.5 * interlayer_d
  if not use_multiscale_pair_mcmc and pair_prob > 0.0 and pair_lattice is None:
    if 'moire_lattice' in cfg.system.make_local_energy_kwargs:
      pair_lattice = np.asarray(
          cfg.system.make_local_energy_kwargs['moire_lattice'],
          dtype=np.float64,
      )
    elif moire_cfg is not None:
      if moire_cfg.get('primitive_lattice') is not None:
        pair_lattice = np.asarray(
            moire_cfg.primitive_lattice, dtype=np.float64
        )
      elif moire_cfg.get('lattice_constant') is not None:
        from ferminet.moire import geometry as moire_geometry  # pylint: disable=g-import-not-at-top
        pair_lattice = moire_geometry.triangular_lattice(
            float(moire_cfg.lattice_constant)
        )
    elif (
        cfg.network.get('make_feature_layer_kwargs')
        and 'primitive_lattice' in cfg.network.make_feature_layer_kwargs
    ):
      pair_lattice = np.asarray(
          cfg.network.make_feature_layer_kwargs['primitive_lattice'],
          dtype=np.float64,
      )
  spin_move_prob = float(cfg.mcmc.get('spin_move_prob', 0.25))
  raw_joint_move_prob = cfg.mcmc.get('joint_move_prob', None)
  joint_move_prob = (
      None if raw_joint_move_prob is None else float(raw_joint_move_prob)
  )
  spin_move_width = float(cfg.mcmc.get('spin_move_width', 0.5))
  rel_move_prob = float(cfg.mcmc.get('rel_move_prob', 0.25))
  com_move_prob = float(cfg.mcmc.get('com_move_prob', 0.25))
  unpaired_move_prob = float(cfg.mcmc.get('unpaired_move_prob', 0.25))
  rel_move_width = float(cfg.mcmc.get('rel_move_width', 0.0))
  com_move_width = float(cfg.mcmc.get('com_move_width', 0.0))
  unpaired_move_width = float(cfg.mcmc.get('unpaired_move_width', 0.0))
  pair_select_radius = float(cfg.mcmc.get('pair_select_radius', 0.0))
  pair_select_radii = cfg.mcmc.get('pair_select_radii', None)
  unpaired_bias = float(cfg.mcmc.get('unpaired_bias', 10.0))
  particle_masses = cfg.mcmc.get('particle_masses', None)
  n_electrons_mcmc = cfg.mcmc.get('n_electrons', None)
  if use_multiscale_pair_mcmc:
    if rel_move_prob == 1.0 or com_move_prob == 1.0:
      raise ValueError(
          'Pure relative or COM moves can leave a collective coordinate '
          'frozen. Mix the two or enable normal or unpaired moves.'
      )
    le_kw = cfg.system.make_local_energy_kwargs
    if particle_masses is None:
      if le_kw.get('masses') is not None:
        raw_masses = tuple(float(m) for m in le_kw['masses'])
        if len(raw_masses) == len(nspins):
          particle_masses = raw_masses
        elif len(nspins) >= 4 and len(nspins) == 2 * len(raw_masses):
          particle_masses = tuple(m for m in raw_masses for _ in range(2))
        elif len(raw_masses) == 2:
          particle_masses = raw_masses
      elif 'mass_e' in le_kw or 'mass_h' in le_kw:
        m_e = float(le_kw.get('mass_e', 1.0))
        m_h = float(le_kw.get('mass_h', 1.0))
        if len(nspins) == 3 and le_kw.get('mass_q3') is not None:
          particle_masses = (m_e, m_h, float(le_kw['mass_q3']))
        elif len(nspins) == 6 and le_kw.get('mass_q3') is not None:
          m_q3 = float(le_kw['mass_q3'])
          particle_masses = (m_e, m_e, m_h, m_h, m_q3, m_q3)
        elif len(nspins) in (2, 4):
          particle_masses = (m_e, m_h)
    if pair_select_radius <= 0.0 and pair_select_radii is None:
      eps_r = float(le_kw.get('dielectric_constant', 1.0))
      r0_est = float(le_kw.get('screening_length', 0.0))
      if r0_est <= 0.0 and le_kw.get('r_star') is not None:
        r0_est = float(le_kw['r_star']) / max(eps_r, 1e-12)
      if r0_est <= 0.0 and le_kw.get('screening_lengths') is not None:
        r0_est = max(float(x) for x in le_kw['screening_lengths'])
      if r0_est <= 0.0 and le_kw.get('r_stars') is not None:
        r0_est = max(float(x) for x in le_kw['r_stars']) / max(eps_r, 1e-12)
      d_est = float(le_kw.get('interlayer_distance', 0.0))
      pair_select_radius = max(
          2.0 * r0_est, 1.5 * d_est, 5.0 * float(cfg.mcmc.move_width)
      )
  mcmc_step = mcmc.make_mcmc_step(
      batch_network,
      device_batch_size,
      steps=cfg.mcmc.steps,
      atoms=atoms_to_mcmc,
      blocks=cfg.mcmc.blocks * num_states,
      ndim=cfg.system.ndim,
      lattice=cfg.system.lattice,
      nspins=nspins,
      pair_prob=0.0 if use_multiscale_pair_mcmc else pair_prob,
      pair_radius=pair_radius,
      pair_width_scale=pair_width_scale,
      pair_min_fraction=pair_min_fraction,
      pair_lattice=None if use_multiscale_pair_mcmc else pair_lattice,
      return_stats=(
          use_pair_mcmc or use_continuous_spin or use_multiscale_pair_mcmc
      ),
      continuous_spin=use_continuous_spin,
      spin_move_prob=spin_move_prob,
      joint_move_prob=joint_move_prob,
      multiscale_pair_mcmc=use_multiscale_pair_mcmc,
      rel_move_prob=rel_move_prob,
      com_move_prob=com_move_prob,
      unpaired_move_prob=unpaired_move_prob,
      pair_select_radius=pair_select_radius,
      pair_select_radii=pair_select_radii,
      unpaired_bias=unpaired_bias,
      particle_masses=particle_masses,
      n_electrons=n_electrons_mcmc,
  )

  # Construct loss and optimizer
  if (
      cfg.system.lattice is not None
      and 'lattice' not in cfg.system.make_local_energy_kwargs
  ):
    with cfg.ignore_type():
      cfg.system.make_local_energy_kwargs['lattice'] = cfg.system.lattice
  if (
      bool(cfg.system.get('intralayer', False))
      and 'intralayer' not in cfg.system.make_local_energy_kwargs
      and (cfg.system.make_local_energy_fn or '').endswith(
          'moire.hamiltonian.local_energy'
      )
  ):
    with cfg.ignore_type():
      cfg.system.make_local_energy_kwargs['intralayer'] = True
  if cfg.system.make_local_energy_fn:
    local_energy_module, local_energy_fn = (
        cfg.system.make_local_energy_fn.rsplit('.', maxsplit=1))
    local_energy_module = importlib.import_module(local_energy_module)
    make_local_energy = getattr(local_energy_module, local_energy_fn)  # type: hamiltonian.MakeLocalEnergy
  elif cfg.system.lattice is not None:
    make_local_energy = pbc_hamiltonian.local_energy
  else:
    make_local_energy = hamiltonian.local_energy
  laplacian_method = cfg.optim.get('laplacian', 'default')
  pp_symbols = cfg.system.get('pp', {'symbols': None}).get('symbols')
  local_energy_fn = make_local_energy(
      f=signed_network,
      charges=charges,
      nspins=nspins,
      use_scan=False,
      ndim=cfg.system.ndim,
      complex_output=use_complex,
      laplacian_method=laplacian_method,
      states=cfg.system.get('states', 0),
      state_specific=(cfg.optim.objective == 'vmc_overlap'),
      pp_type=cfg.system.get('pp', {'type': 'ccecp'}).get('type'),
      pp_symbols=pp_symbols if cfg.system.get('use_pp') else None,
      **cfg.system.make_local_energy_kwargs,
  )

  if cfg.optim.get('spin_energy', 0.0) > 0.0:
    # Minimize <H + c * S^2> instead of just <H>
    # Create a new local_energy function that takes the weighted sum of
    # the local energy and the local spin magnitude.
    local_s2_fn = observables.make_s2(
        signed_network,
        nspins=nspins,
        states=cfg.system.states)
    def local_energy_and_s2_fn(params, keys, data):
      local_energy, aux_data = local_energy_fn(params, keys, data)
      s2 = local_s2_fn(params, data, None)
      weight = cfg.optim.get('spin_energy', 0.0)
      if cfg.system.states:
        aux_data = aux_data + weight * s2
        local_energy_and_s2 = local_energy + weight * jnp.trace(s2)
      else:
        local_energy_and_s2 = local_energy + weight * s2
      return local_energy_and_s2, aux_data
    local_energy = local_energy_and_s2_fn
  else:
    local_energy = local_energy_fn

  from ferminet.moire import geometry as moire_geometry  # pylint: disable=g-import-not-at-top
  energy_scale = moire_geometry.resolve_moire_energy_scale(cfg)
  if energy_scale != 1.0 and is_host_zero:
    logging.info(
        'Scaling optimization objective by energy_scale=%0.6e E_h '
        '(1 / energy_scale = %0.6e E_h^-1)',
        energy_scale,
        1.0 / energy_scale,
    )

  if cfg.optim.objective == 'vmc':
    evaluate_loss = qmc_loss_functions.make_loss(
        log_network if use_complex else logabs_network,  # pyrefly: ignore[bad-argument-type]
        local_energy,  # pyrefly: ignore[bad-argument-type]
        clip_local_energy=cfg.optim.clip_local_energy,
        clip_from_median=cfg.optim.clip_median,
        center_at_clipped_energy=cfg.optim.center_at_clip,
        complex_output=use_complex,
        max_vmap_batch_size=cfg.optim.get('max_vmap_batch_size', 0),
        energy_scale=energy_scale,
    )
  elif cfg.optim.objective == 'wqmc':
    evaluate_loss = qmc_loss_functions.make_wqmc_loss(
        log_network if use_complex else logabs_network,  # pyrefly: ignore[bad-argument-type]
        local_energy,  # pyrefly: ignore[bad-argument-type]
        clip_local_energy=cfg.optim.clip_local_energy,
        clip_from_median=cfg.optim.clip_median,
        center_at_clipped_energy=cfg.optim.center_at_clip,
        complex_output=use_complex,
        max_vmap_batch_size=cfg.optim.get('max_vmap_batch_size', 0),
        vmc_weight=cfg.optim.get('vmc_weight', 1.0),
        energy_scale=energy_scale,
    )
  elif cfg.optim.objective == 'vmc_overlap':
    if not cfg.system.states:
      raise ValueError('Overlap penalty only works with excited states')
    if cfg.optim.overlap.weights is None:
      overlap_weight = tuple([1./(1.+x) for x in range(cfg.system.states)])
      overlap_weight = tuple([x/sum(overlap_weight) for x in overlap_weight])
    else:
      assert len(cfg.optim.overlap.weights) == cfg.system.states
      overlap_weight = cfg.optim.overlap.weights
    evaluate_loss = qmc_loss_functions.make_energy_overlap_loss(
        log_network_for_loss,  # pyrefly: ignore[bad-argument-type, unbound-name]
        local_energy,  # pyrefly: ignore[bad-argument-type]
        clip_local_energy=cfg.optim.clip_local_energy,
        clip_from_median=cfg.optim.clip_median,
        center_at_clipped_energy=cfg.optim.center_at_clip,
        overlap_penalty=cfg.optim.overlap.penalty,
        overlap_weight=overlap_weight,
        complex_output=cfg.network.get('complex', False),
        max_vmap_batch_size=cfg.optim.get('max_vmap_batch_size', 0),
        energy_scale=energy_scale,
    )
  else:
    raise ValueError(f'Not a recognized objective: {cfg.optim.objective}')

  # Compute the learning rate
  def learning_rate_schedule(t_: jnp.ndarray) -> jnp.ndarray:
    return cfg.optim.lr.rate * jnp.power(
        (1.0 / (1.0 + (t_/cfg.optim.lr.delay))), cfg.optim.lr.decay)

  # Construct and setup optimizer
  if cfg.optim.optimizer == 'none':
    optimizer = None
  elif cfg.optim.optimizer == 'adam':
    optimizer = optax.chain(
        optax.scale_by_adam(**cfg.optim.adam),
        optax.scale_by_schedule(learning_rate_schedule),  # pyrefly: ignore[bad-argument-type]
        optax.scale(-1.))
  elif cfg.optim.optimizer == 'lamb':
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.scale_by_adam(eps=1e-7),
        optax.scale_by_trust_ratio(),
        optax.scale_by_schedule(learning_rate_schedule),  # pyrefly: ignore[bad-argument-type]
        optax.scale(-1))
  elif cfg.optim.optimizer == 'kfac':
    # Differentiate wrt parameters (argument 0)
    val_and_grad = jax.value_and_grad(evaluate_loss, argnums=0, has_aux=True)
    optimizer = kfac_jax.Optimizer(
        val_and_grad,
        l2_reg=cfg.optim.kfac.l2_reg,
        norm_constraint=cfg.optim.kfac.norm_constraint,
        value_func_has_aux=True,
        value_func_has_rng=True,
        learning_rate_schedule=learning_rate_schedule,  # pyrefly: ignore[bad-argument-type]
        curvature_ema=cfg.optim.kfac.cov_ema_decay,
        inverse_update_period=cfg.optim.kfac.invert_every,
        min_damping=cfg.optim.kfac.min_damping,
        num_burnin_steps=0,
        register_only_generic=cfg.optim.kfac.register_only_generic,
        estimation_mode='fisher_exact',
        multi_device=True,
        pmap_axis_name=constants.PMAP_AXIS_NAME,
        auto_register_kwargs=dict(
            graph_patterns=curvature_tags_and_blocks.GRAPH_PATTERNS,
        ),
        # debug=True
    )
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    opt_state = optimizer.init(params, subkeys, data)
    opt_state = opt_state_ckpt or opt_state  # avoid overwriting ckpted state
  else:
    raise ValueError(f'Not a recognized optimizer: {cfg.optim.optimizer}')

  if not optimizer:
    opt_state = None
    step = make_training_step(
        mcmc_step=mcmc_step,
        optimizer_step=make_loss_step(evaluate_loss))
  elif isinstance(optimizer, optax.GradientTransformation):
    # optax/optax-compatible optimizer (ADAM, LAMB, ...)
    opt_state = jax.pmap(optimizer.init)(params)
    if opt_state_ckpt is not None:
      opt_state = tuple(opt_state_ckpt)
    step = make_training_step(
        mcmc_step=mcmc_step,
        optimizer_step=make_opt_update_step(evaluate_loss, optimizer),
        reset_if_nan=cfg.optim.reset_if_nan)
  elif isinstance(optimizer, kfac_jax.Optimizer):
    step = make_kfac_training_step(
        mcmc_step=mcmc_step,
        damping=cfg.optim.kfac.damping,
        optimizer=optimizer,
        reset_if_nan=cfg.optim.reset_if_nan)
  else:
    raise ValueError(f'Unknown optimizer: {optimizer}')

  if use_pair_mcmc:
    is_inference = cfg.optim.optimizer == 'none'
    use_interwell_pair_hops = pair_lattice is not None
    pair_hop_distance = (
        float(
            jnp.linalg.norm(
                mcmc._make_moire_hop_vectors(
                    pair_lattice, ndim=cfg.system.ndim
                )[0]
            )
        )
        if use_interwell_pair_hops
        else None
    )
    if mcmc_width_ckpt is not None:
      dist_sq_fn_ckpt = mcmc._make_minimum_image_dist_sq_fn(cfg.system.lattice)
      nelec_mcmc = n_e_mcmc + n_h_mcmc
      pos_ckpt_3d = jnp.reshape(
          data.positions, [-1, nelec_mcmc, cfg.system.ndim]
      )
      _, is_paired_ckpt = mcmc._find_mutual_eh_pairs(
          pos_ckpt_3d[:, :n_e_mcmc, :],
          pos_ckpt_3d[:, n_e_mcmc:, :],
          pair_radius,
          dist_sq_fn_ckpt,
      )
      ckpt_mean_pairs = float(
          jnp.mean(jnp.sum(is_paired_ckpt.astype(jnp.float32), axis=-1))
      )
      ckpt_meets_pair_threshold = ckpt_mean_pairs >= (
          pair_min_fraction * float(min(n_e_mcmc, n_h_mcmc))
      )
      w_ckpt = jnp.asarray(mcmc_width_ckpt[0], dtype=jnp.float32)
      # A multiscale checkpoint stores four distinct proposal scales.
      # Only the ordinary width has the same meaning in the legacy sampler.
      if w_ckpt.shape == (4,):
        w_ckpt = w_ckpt[0]
      if w_ckpt.ndim == 0:
        init_enabled = (
            1.0
            if (
                is_inference
                or pair_min_fraction <= 0.0
                or ckpt_meets_pair_threshold
            )
            else 0.0
        )
        wp_init = (
            pair_hop_distance
            if pair_hop_distance is not None
            else w_ckpt * pair_width_scale
        )
        w_init = jnp.asarray(
            [w_ckpt, wp_init, init_enabled], dtype=jnp.float32
        )
      elif w_ckpt.shape[-1] == 2:
        init_enabled = (
            1.0
            if (
                is_inference
                or pair_min_fraction <= 0.0
                or ckpt_meets_pair_threshold
                or t_init > 0
            )
            else 0.0
        )
        wp_init = (
            pair_hop_distance if pair_hop_distance is not None else w_ckpt[1]
        )
        w_init = jnp.asarray(
            [w_ckpt[0], wp_init, init_enabled], dtype=jnp.float32
        )
      else:
        w_init = w_ckpt
        if pair_hop_distance is not None:
          w_init = w_init.at[1].set(pair_hop_distance)
        if (
            is_inference
            or pair_min_fraction <= 0.0
            or ckpt_meets_pair_threshold
        ):
          w_init = w_init.at[-1].set(1.0)
      mcmc_width = kfac_jax.utils.replicate_all_local_devices(
          w_init, axis_name=constants.PMAP_AXIS_NAME
      )
    else:
      w_init = mcmc.init_pair_mcmc_width(
          cfg.mcmc.move_width,
          pair_width_scale=pair_width_scale,
          pair_min_fraction=pair_min_fraction,
          pair_moves_enabled=(is_inference or pair_min_fraction <= 0.0),
          pair_hop_distance=pair_hop_distance,
      )
      mcmc_width = kfac_jax.utils.replicate_all_local_devices(
          w_init, axis_name=constants.PMAP_AXIS_NAME
      )
    pair_adapt_state = mcmc.init_pair_mcmc_adaptation_state(
        cfg.mcmc.adapt_frequency,
        pair_moves_enabled=bool(np.asarray(w_init[-1]) > 0.5),
        adapt_pair_width=(not use_interwell_pair_hops),
    )
    ms_pair_adapt_state = None
    cspin_adapt_state = None
    pmoves = None
  elif use_multiscale_pair_mcmc:
    if mcmc_width_ckpt is not None:
      w_ckpt = jnp.asarray(mcmc_width_ckpt[0], dtype=jnp.float32)
      if w_ckpt.ndim == 1 and w_ckpt.shape[-1] == 4:
        w_init = w_ckpt
      else:
        base_w = float(w_ckpt) if w_ckpt.ndim == 0 else float(w_ckpt[0])
        w_init = mcmc.init_multiscale_pair_mcmc_width(
            base_w,
            rel_move_width=rel_move_width,
            com_move_width=com_move_width,
            unpaired_move_width=unpaired_move_width,
        )
    else:
      w_init = mcmc.init_multiscale_pair_mcmc_width(
          cfg.mcmc.move_width,
          rel_move_width=rel_move_width,
          com_move_width=com_move_width,
          unpaired_move_width=unpaired_move_width,
      )
    mcmc_width = kfac_jax.utils.replicate_all_local_devices(
        w_init, axis_name=constants.PMAP_AXIS_NAME
    )
    ms_pair_adapt_state = mcmc.init_multiscale_pair_mcmc_adaptation_state(
        cfg.mcmc.adapt_frequency
    )
    ms_max_width = (
        float(
            np.max(
                np.linalg.norm(
                    np.asarray(cfg.system.lattice, dtype=np.float64), axis=0
                )
            )
        )
        if cfg.system.lattice is not None
        else None
    )
    pair_adapt_state = None
    cspin_adapt_state = None
    pmoves = None
  elif use_continuous_spin:
    if mcmc_width_ckpt is not None:
      w_ckpt = jnp.asarray(mcmc_width_ckpt[0], dtype=jnp.float32)
      if w_ckpt.ndim == 0:
        w_init = mcmc.init_continuous_spin_mcmc_width(
            float(w_ckpt), spin_move_width=spin_move_width
        )
      elif w_ckpt.shape[-1] == 2:
        w_init = w_ckpt
      else:
        w_init = mcmc.init_continuous_spin_mcmc_width(
            float(w_ckpt[0]), spin_move_width=spin_move_width
        )
    else:
      w_init = mcmc.init_continuous_spin_mcmc_width(
          cfg.mcmc.move_width, spin_move_width=spin_move_width
      )
    mcmc_width = kfac_jax.utils.replicate_all_local_devices(
        w_init, axis_name=constants.PMAP_AXIS_NAME
    )
    cspin_adapt_state = mcmc.init_continuous_spin_adaptation_state(
        cfg.mcmc.adapt_frequency
    )
    pair_adapt_state = None
    ms_pair_adapt_state = None
    pmoves = None
  else:
    if mcmc_width_ckpt is not None:
      # Restoring a vector into a scalar sampler can accidentally broadcast
      # four widths over the four spatial coordinates of an exciton.
      w_init = jnp.asarray(mcmc_width_ckpt[0])
      if w_init.ndim:
        w_init = w_init[0]
    else:
      w_init = jnp.asarray(cfg.mcmc.move_width)
    mcmc_width = kfac_jax.utils.replicate_all_local_devices(
        w_init, axis_name=constants.PMAP_AXIS_NAME
    )
    pmoves = np.zeros(cfg.mcmc.adapt_frequency)
    pair_adapt_state = None
    ms_pair_adapt_state = None
    cspin_adapt_state = None

  if t_init == 0:
    logging.info('Burning in MCMC chain for %d steps', cfg.mcmc.burn_in)

    burn_in_step = make_training_step(
        mcmc_step=mcmc_step, optimizer_step=null_update)

    for t in range(cfg.mcmc.burn_in):
      sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
      data, params, *_ = burn_in_step(
          data,
          params,
          state=None,  # pyrefly: ignore[bad-argument-type]
          key=subkeys,
          mcmc_width=mcmc_width)
    logging.info('Completed burn-in MCMC steps')
    sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
    ptotal_energy = constants.pmap(evaluate_loss)
    initial_energy, _ = ptotal_energy(params, subkeys, data)
    if energy_scale == 1.0:
      logging.info('Initial energy: %03.4f E_h', initial_energy[0])
    else:
      logging.info(
          'Initial energy: %03.4f E_0 (%03.6f E_h, E_0=%0.6e E_h)',
          initial_energy[0],
          initial_energy[0] * energy_scale,
          energy_scale,
      )

  time_of_last_ckpt = time.time()
  weighted_stats = None

  if cfg.optim.optimizer == 'none' and opt_state_ckpt is not None:
    # If opt_state_ckpt is None, then we're restarting from a previous inference
    # run (most likely due to preemption) and so should continue from the last
    # iteration in the checkpoint. Otherwise, starting an inference run from a
    # training run.
    logging.info('No optimizer provided. Assuming inference run.')
    logging.info('Setting initial iteration to 0.')
    t_init = 0

    # Excited states inference only: rescale each state to be roughly
    # comparable, to avoid large outlier values in the local energy matrix.
    # This is not a factor in training, as the outliers are only off-diagonal.
    # This only becomes a significant factor for systems with >25 electrons.
    if cfg.system.states > 0 and 'state_scale' not in params:
      state_matrix = utils.select_output(
          networks.make_state_matrix(signed_network,
                                     cfg.system.states), 1)
      batch_state_matrix = jax.vmap(state_matrix, (None, 0, 0, 0, 0))
      pmap_state_matrix = constants.pmap(batch_state_matrix)
      log_psi_vals = pmap_state_matrix(
          params, data.positions, data.spins, data.atoms, data.charges)
      state_scale = np.mean(log_psi_vals, axis=[0, 1, 2])  # pyrefly: ignore[no-matching-overload]
      state_scale = jax.experimental.multihost_utils.broadcast_one_to_all(
          state_scale)
      state_scale = np.tile(state_scale[None], [jax.local_device_count(), 1])
      if isinstance(params, dict):  # Always true, but prevents type errors
        params['state_scale'] = -state_scale

  if writer_manager is None:
    if is_host_zero:
      writer_manager = writers.Writer(
          name='train_stats',
          schema=train_schema,
          directory=ckpt_save_path,
          iteration_key=None,
          log=False)
    else:
      writer_manager = contextlib.nullcontext()
  with writer_manager as writer:
    # Main training loop
    num_resets = 0  # used if reset_if_nan is true
    for t in range(t_init, cfg.optim.iterations):
      sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
      data, params, opt_state, loss, aux_data, pmove = step(
          data,
          params,
          opt_state,  # pyrefly: ignore[bad-argument-type, unbound-name]
          subkeys,
          mcmc_width)

      # due to pmean, loss, and pmove should be the same across
      # devices.
      loss = loss[0]
      # per batch variance isn't informative. Use weighted mean and variance
      # instead.
      weighted_stats = statistics.exponentialy_weighted_stats(
          alpha=0.1, observation=loss, previous_stats=weighted_stats)
      if use_pair_mcmc:
        mcmc_stats = pmove
        pmove = mcmc_stats['pmove'][0]
        pmove_normal = mcmc_stats['pmove_normal'][0]
        pmove_pair = mcmc_stats['pmove_pair'][0]
        pmove_pair_active = mcmc_stats['pmove_pair_active'][0]
        pair_map_reject_rate = mcmc_stats['pair_map_reject_rate'][0]
        pair_mh_reject_rate = mcmc_stats['pair_mh_reject_rate'][0]
        mean_num_pairs = mcmc_stats['mean_num_pairs'][0]
      elif use_multiscale_pair_mcmc:
        mcmc_stats = pmove
        pmove = mcmc_stats['pmove'][0]
        pmove_normal = mcmc_stats['pmove_normal'][0]
        pmove_rel = mcmc_stats['pmove_rel'][0]
        pmove_com = mcmc_stats['pmove_com'][0]
        pmove_unp = mcmc_stats['pmove_unp'][0]
        mean_eh_min_dist = mcmc_stats['mean_eh_min_dist'][0]
      elif use_continuous_spin:
        mcmc_stats = pmove
        pmove = mcmc_stats['pmove'][0]
        pmove_pos = mcmc_stats['pmove_pos'][0]
        pmove_spin = mcmc_stats['pmove_spin'][0]
        pmove_joint = mcmc_stats['pmove_joint'][0]
      else:
        mcmc_stats = None
        pmove = pmove[0]

      # Update observables
      observable_data = {
          key: fn(params, data, observable_states[key])
          for key, fn in observable_fns.items()
      }
      if cfg.observables.density:
        sharded_key, subkeys = kfac_jax.utils.p_split(sharded_key)
        observable_states['density'] = density_update(  # pyrefly: ignore[unbound-name]
            subkeys, params, data, observable_states['density'])

      # Update MCMC move width
      if use_pair_mcmc:
        mcmc_width, pair_adapt_state = mcmc.update_pair_mcmc_widths(
            t,
            mcmc_width,
            cfg.mcmc.adapt_frequency,
            mcmc_stats,  # pyrefly: ignore[bad-argument-type]
            pair_adapt_state,  # pyrefly: ignore[bad-argument-type]
            freeze_pair_schedule=(cfg.optim.optimizer == 'none'),
            adapt_pair_width=(not use_interwell_pair_hops),  # pyrefly: ignore[unbound-name]
        )
      elif use_multiscale_pair_mcmc:
        mcmc_width, ms_pair_adapt_state = (
            mcmc.update_multiscale_pair_mcmc_widths(
                t,
                mcmc_width,
                cfg.mcmc.adapt_frequency,
                mcmc_stats,  # pyrefly: ignore[bad-argument-type]
                ms_pair_adapt_state,  # pyrefly: ignore[bad-argument-type]
                freeze_adaptation=(cfg.optim.optimizer == 'none'),
                max_width=ms_max_width,  # pyrefly: ignore[unbound-name]
            )
        )
      elif use_continuous_spin:
        mcmc_width, cspin_adapt_state = mcmc.update_continuous_spin_mcmc_widths(
            t,
            mcmc_width,
            cfg.mcmc.adapt_frequency,
            mcmc_stats,  # pyrefly: ignore[bad-argument-type]
            cspin_adapt_state,  # pyrefly: ignore[bad-argument-type]
        )
      else:
        mcmc_width, pmoves = mcmc.update_mcmc_width(
            t, mcmc_width, cfg.mcmc.adapt_frequency, pmove, pmoves)  # pyrefly: ignore[bad-argument-type]

      if cfg.debug.check_nan:
        tree = {'params': params, 'loss': loss}
        if cfg.optim.optimizer != 'none':
          tree['optim'] = opt_state  # pyrefly: ignore[bad-assignment]
        try:
          chex.assert_tree_all_finite(tree)
          num_resets = 0  # Reset counter if check passes
        except AssertionError as e:
          if cfg.optim.reset_if_nan:  # Allow a certain number of NaNs
            num_resets += 1
            if num_resets > 100:
              raise e
          else:
            raise e

      # Logging
      if t % cfg.log.stats_frequency == 0 and is_host_zero:
        if energy_scale == 1.0:
          logging_str = (
              'Step %05d: %03.4f E_h, exp. variance=%03.4f E_h^2, pmove=%0.2f'
          )
          logging_args = t, loss, weighted_stats.variance, pmove
        else:
          logging_str = (
              'Step %05d: %03.4f E_0 (%03.6f E_h), '
              'exp. variance=%03.4f E_0^2, pmove=%0.2f'
          )
          logging_args = (
              t,
              loss,
              loss * energy_scale,
              weighted_stats.variance,
              pmove,
          )
        writer_kwargs = {
            'step': t,
            'energy': np.asarray(loss),
            'ewmean': np.asarray(weighted_stats.mean),
            'ewvar': np.asarray(weighted_stats.variance),
            'pmove': np.asarray(pmove),
        }
        if use_pair_mcmc:
          width_normal_val = np.asarray(mcmc_width[0, 0])
          width_pair_val = np.asarray(mcmc_width[0, 1])
          logging_str += (
              ', pmove_n=%0.2f, pmove_p=%0.2f, pmove_p_act=%0.2f, '
              'map_rej=%0.2f, mh_rej=%0.2f, pairs=%0.2f, '
              'width_n=%0.3f, width_p=%0.3f'
          )
          logging_args += (
              pmove_normal,  # pyrefly: ignore[unbound-name]
              pmove_pair,  # pyrefly: ignore[unbound-name]
              pmove_pair_active,  # pyrefly: ignore[unbound-name]
              pair_map_reject_rate,  # pyrefly: ignore[unbound-name]
              pair_mh_reject_rate,  # pyrefly: ignore[unbound-name]
              mean_num_pairs,  # pyrefly: ignore[unbound-name]
              width_normal_val,
              width_pair_val,
          )
          writer_kwargs['pmove_normal'] = np.asarray(pmove_normal)  # pyrefly: ignore[unbound-name]
          writer_kwargs['pmove_pair'] = np.asarray(pmove_pair)  # pyrefly: ignore[unbound-name]
          writer_kwargs['pmove_pair_active'] = np.asarray(pmove_pair_active)  # pyrefly: ignore[unbound-name]
          writer_kwargs['pair_map_reject_rate'] = np.asarray(
              pair_map_reject_rate  # pyrefly: ignore[unbound-name]
          )
          writer_kwargs['pair_mh_reject_rate'] = np.asarray(
              pair_mh_reject_rate  # pyrefly: ignore[unbound-name]
          )
          writer_kwargs['mean_num_pairs'] = np.asarray(mean_num_pairs)  # pyrefly: ignore[unbound-name]
          writer_kwargs['width_normal'] = width_normal_val
          writer_kwargs['width_pair'] = width_pair_val
        elif use_multiscale_pair_mcmc:
          width_normal_val = np.asarray(mcmc_width[0, 0])
          width_rel_val = np.asarray(mcmc_width[0, 1])
          width_com_val = np.asarray(mcmc_width[0, 2])
          width_unp_val = np.asarray(mcmc_width[0, 3])
          logging_str += (
              ', pmove_n=%0.2f, pmove_rel=%0.2f, pmove_com=%0.2f, '
              'pmove_unp=%0.2f, r_eh=%0.2f, width_n=%0.3f, width_rel=%0.3f, '
              'width_com=%0.3f, width_unp=%0.3f'
          )
          logging_args += (
              pmove_normal,  # pyrefly: ignore[unbound-name]
              pmove_rel,  # pyrefly: ignore[unbound-name]
              pmove_com,  # pyrefly: ignore[unbound-name]
              pmove_unp,  # pyrefly: ignore[unbound-name]
              mean_eh_min_dist,  # pyrefly: ignore[unbound-name]
              width_normal_val,
              width_rel_val,
              width_com_val,
              width_unp_val,
          )
          writer_kwargs['pmove_normal'] = np.asarray(pmove_normal)  # pyrefly: ignore[unbound-name]
          writer_kwargs['pmove_rel'] = np.asarray(pmove_rel)  # pyrefly: ignore[unbound-name]
          writer_kwargs['pmove_com'] = np.asarray(pmove_com)  # pyrefly: ignore[unbound-name]
          writer_kwargs['pmove_unp'] = np.asarray(pmove_unp)  # pyrefly: ignore[unbound-name]
          writer_kwargs['mean_eh_min_dist'] = np.asarray(mean_eh_min_dist)  # pyrefly: ignore[unbound-name]
          writer_kwargs['width_normal'] = width_normal_val
          writer_kwargs['width_rel'] = width_rel_val
          writer_kwargs['width_com'] = width_com_val
          writer_kwargs['width_unp'] = width_unp_val
        elif use_continuous_spin:
          width_pos_val = np.asarray(mcmc_width[0, 0])
          width_spin_val = np.asarray(mcmc_width[0, 1])
          logging_str += (
              ', pmove_r=%0.2f, pmove_s=%0.2f, pmove_j=%0.2f, '
              'width_r=%0.3f, width_s=%0.3f'
          )
          logging_args += (
              pmove_pos,  # pyrefly: ignore[unbound-name]
              pmove_spin,  # pyrefly: ignore[unbound-name]
              pmove_joint,  # pyrefly: ignore[unbound-name]
              width_pos_val,
              width_spin_val,
          )
          writer_kwargs['pmove_pos'] = np.asarray(pmove_pos)  # pyrefly: ignore[unbound-name]
          writer_kwargs['pmove_spin'] = np.asarray(pmove_spin)  # pyrefly: ignore[unbound-name]
          writer_kwargs['pmove_joint'] = np.asarray(pmove_joint)  # pyrefly: ignore[unbound-name]
          writer_kwargs['width_pos'] = width_pos_val
          writer_kwargs['width_spin'] = width_spin_val
        for key in observable_data:
          obs_data = observable_data[key]
          if cfg.system.states:
            obs_data = np.trace(obs_data, axis1=-1, axis2=-2)
          if key == 'dipole':
            writer_kwargs['mu_x'] = obs_data[0]
            writer_kwargs['mu_y'] = obs_data[1]
            writer_kwargs['mu_z'] = obs_data[2]
          elif key == 'density':
            pass
          elif key == 's2':
            writer_kwargs[key] = obs_data
            logging_str += ', <S^2>=%03.4f'
            logging_args += obs_data,
          elif key == 'layer_pseudospin':
            writer_kwargs['sigma_x'] = obs_data[0]
            writer_kwargs['sigma_y'] = obs_data[1]
            writer_kwargs['sigma_z'] = obs_data[2]
            logging_str += ', <sigma_z>=%03.4f'
            logging_args += obs_data[2],
          elif key == 'chern_polarization':
            z_arr = np.asarray(obs_data, dtype=np.float64)
            _, arg_over_pi = observables.chern_marker_from_polarizations(z_arr)
            for ch_idx, ch_name in enumerate(chern_channel_names):
              writer_kwargs[f'chern_arg_{ch_name}'] = arg_over_pi[ch_idx]
              writer_kwargs[f'z_{ch_name}_g1_re'] = z_arr[ch_idx, 0]
              writer_kwargs[f'z_{ch_name}_g1_im'] = z_arr[ch_idx, 1]
              writer_kwargs[f'z_{ch_name}_g2_re'] = z_arr[ch_idx, 2]
              writer_kwargs[f'z_{ch_name}_g2_im'] = z_arr[ch_idx, 3]
              writer_kwargs[f'z_{ch_name}_g12_re'] = z_arr[ch_idx, 4]
              writer_kwargs[f'z_{ch_name}_g12_im'] = z_arr[ch_idx, 5]
              if ch_idx < len(nspins) and nspins[ch_idx] > 0:
                logging_str += f', Arg(rho_{ch_name})/pi=%03.3f'
                logging_args += arg_over_pi[ch_idx],
        logging.info(logging_str, *logging_args)
        writer.write(t, **writer_kwargs)  # pyrefly: ignore[missing-attribute]

      # Log data about observables too big to fit in a CSV
      if cfg.system.states:
        energy_matrix = aux_data.local_energy_mat
        energy_matrix = np.nanmean(np.nanmean(energy_matrix, axis=0), axis=0)  # pyrefly: ignore[no-matching-overload]
        energy_matrix = np.mean(
            multihost_utils.process_allgather(
                np.asarray(energy_matrix), tiled=False
            ),
            axis=0,
        )
        if is_host_zero:
          np.save(energy_matrix_file, energy_matrix)  # pyrefly: ignore[unbound-name]
          if cfg.observables.s2:
            np.save(s2_matrix_file, observable_data['s2'])  # pyrefly: ignore[unbound-name]
          if cfg.observables.dipole:
            np.save(dipole_matrix_file, observable_data['dipole'])  # pyrefly: ignore[unbound-name]
      if cfg.observables.density and is_host_zero:
        np.save(density_matrix_file, observable_data['density'])  # pyrefly: ignore[unbound-name]

      # Checkpointing (synchronized decision across all hosts)
      should_save = bool(
          multihost_utils.broadcast_one_to_all(
              jnp.asarray(
                  time.time() - time_of_last_ckpt > cfg.log.save_frequency * 60
              )
          )
      )
      if should_save:
        host_data = jax.tree_util.tree_map(np.asarray, data)
        gathered_data = multihost_utils.process_allgather(host_data, tiled=True)
        gathered_density_state = None
        if (
            cfg.observables.density
            and observable_states.get('density') is not None
        ):
          ds = observable_states['density']
          gathered_density_state = observables.DensityState(
              t=ds.t,
              positions=multihost_utils.process_allgather(
                  np.asarray(ds.positions), tiled=True
              ),
              probabilities=multihost_utils.process_allgather(
                  np.asarray(ds.probabilities), tiled=True
              ),
              move_width=np.asarray(ds.move_width),
              pmove=np.asarray(ds.pmove),
              mo_coeff=np.asarray(ds.mo_coeff),
          )
        if is_host_zero:
          writer.flush()  # pyrefly: ignore[missing-attribute]
          checkpoint.save(
              ckpt_save_path,
              t,
              gathered_data,
              params,
              opt_state,
              mcmc_width,
              density_state=gathered_density_state,
              agp_layout=agp_layout,
          )
        time_of_last_ckpt = time.time()

    # Shut down logging at end
    if cfg.system.states and is_host_zero:
      energy_matrix_file.close()  # pyrefly: ignore[unbound-name]
      if cfg.observables.s2:
        s2_matrix_file.close()  # pyrefly: ignore[unbound-name]
      if cfg.observables.dipole:
        dipole_matrix_file.close()  # pyrefly: ignore[unbound-name]
    if cfg.observables.density and is_host_zero:
      density_matrix_file.close()  # pyrefly: ignore[unbound-name]
