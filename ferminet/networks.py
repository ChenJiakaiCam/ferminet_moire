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

"""Implementation of Fermionic Neural Network in JAX."""
import enum
from typing import Any, Callable, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import attr
import chex
from ferminet import envelopes
from ferminet import jastrows
from ferminet import network_blocks
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import Protocol


FermiLayers = Tuple[Tuple[int, int], ...]
ParamTree = Union[
    jnp.ndarray, Sequence['ParamTree'], Mapping[str, 'ParamTree']
]
# Parameters for a single part of the network are just a dict.
Param = MutableMapping[str, jnp.ndarray]


@chex.dataclass
class FermiNetData:
  """Data passed to network.

  Shapes given for an unbatched element (i.e. a single MCMC configuration).

  NOTE:
    the networks are written in batchless form. Typically one then maps
    (pmap+vmap) over every attribute of FermiNetData (nb this is required if
    using KFAC, as it assumes the FIM is estimated over a batch of data), but
    this is not strictly required. If some attributes are not mapped, then JAX
    simply broadcasts them to the mapped dimensions (i.e. those attributes are
    treated as identical for every MCMC configuration.

  Attributes:
    positions: walker positions, shape (nelectrons*ndim).
    spins: spins of each walker, shape (nelectrons).
    atoms: atomic positions, shape (natoms*ndim).
    charges: atomic charges, shape (natoms).
  """

  # We need to be able to construct instances of this with leaf nodes as jax
  # arrays (for the actual data) and as integers (to use with in_axes for
  # jax.vmap etc). We can type the struct to be either all arrays or all ints
  # using Generic, it just slightly complicates the type annotations in a few
  # functions (i.e. requires FermiNetData[jnp.ndarray] annotation).
  positions: Any
  spins: Any
  atoms: Any
  charges: Any


## Interfaces (public) ##


class InitFermiNet(Protocol):

  def __call__(self, key: chex.PRNGKey) -> ParamTree:
    """Returns initialized parameters for the network.

    Args:
      key: RNG state
    """


class FermiNetLike(Protocol):

  def __call__(
      self,
      params: ParamTree,
      electrons: jnp.ndarray,
      spins: jnp.ndarray,
      atoms: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Returns the sign and log magnitude of the wavefunction.

    Args:
      params: network parameters.
      electrons: electron positions, shape (nelectrons*ndim), where ndim is the
        dimensionality of the system.
      spins: 1D array specifying the spin state of each electron.
      atoms: positions of nuclei, shape: (natoms, ndim).
      charges: nuclei charges, shape: (natoms).
    """


class LogFermiNetLike(Protocol):

  def __call__(
      self,
      params: ParamTree,
      electrons: jnp.ndarray,
      spins: jnp.ndarray,
      atoms: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> jnp.ndarray:
    """Returns the log magnitude of the wavefunction.

    Args:
      params: network parameters.
      electrons: electron positions, shape (nelectrons*ndim), where ndim is the
        dimensionality of the system.
      spins: 1D array specifying the spin state of each electron.
      atoms: positions of nuclei, shape: (natoms, ndim).
      charges: nuclear charges, shape: (natoms).
    """


class OrbitalFnLike(Protocol):

  def __call__(
      self,
      params: ParamTree,
      pos: jnp.ndarray,
      spins: jnp.ndarray,
      atoms: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> Sequence[jnp.ndarray]:
    """Forward evaluation of the Fermionic Neural Network up to the orbitals.

    Args:
      params: network parameter tree.
      pos: The electron positions, a 3N dimensional vector.
      spins: The electron spins, an N dimensional vector.
      atoms: Array with positions of atoms.
      charges: Array with atomic charges.

    Returns:
      Sequence of orbitals.
    """


class InitLayersFn(Protocol):

  def __call__(self, key: chex.PRNGKey) -> Tuple[int, ParamTree]:
    """Returns output dim and initialized parameters for the interaction layers.

    Args:
      key: RNG state
    """


class ApplyLayersFn(Protocol):

  def __call__(
      self,
      params: ParamTree,
      ae: jnp.ndarray,
      r_ae: jnp.ndarray,
      ee: jnp.ndarray,
      r_ee: jnp.ndarray,
      spins: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> jnp.ndarray:
    """Forward evaluation of the equivariant interaction layers.

    Args:
      params: parameters for the interaction and permutation-equivariant layers.
      ae: electron-nuclear vectors.
      r_ae: electron-nuclear distances.
      ee: electron-electron vectors.
      r_ee: electron-electron distances.
      spins: spin of each electron.
      charges: nuclear charges.

    Returns:
      Array of shape (nelectron, output_dim), where the output dimension,
      output_dim, is given by init, and is suitable for projection into orbital
      space.
    """


## Interfaces (network components) ##


class FeatureInit(Protocol):

  def __call__(self) -> Tuple[Tuple[int, int], Param]:
    """Creates the learnable parameters for the feature input layer.

    Returns:
      Tuple of ((x, y), params), where x and y are the number of one-electron
      features per electron and number of two-electron features per pair of
      electrons respectively, and params is a (potentially empty) mapping of
      learnable parameters associated with the feature construction layer.
    """


class FeatureApply(Protocol):

  def __call__(
      self,
      ae: jnp.ndarray,
      r_ae: jnp.ndarray,
      ee: jnp.ndarray,
      r_ee: jnp.ndarray,
      **params: jnp.ndarray,
  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Creates the features to pass into the network.

    Args:
      ae: electron-atom vectors. Shape: (nelectron, natom, 3).
      r_ae: electron-atom distances. Shape: (nelectron, natom, 1).
      ee: electron-electron vectors. Shape: (nelectron, nelectron, 3).
      r_ee: electron-electron distances. Shape: (nelectron, nelectron).
      **params: learnable parameters, as initialised in the corresponding
        FeatureInit function.
    """


@attr.s(auto_attribs=True)
class FeatureLayer:
  init: FeatureInit
  apply: FeatureApply


class FeatureLayerType(enum.Enum):
  STANDARD = enum.auto()


class MakeFeatureLayer(Protocol):

  def __call__(
      self,
      natoms: int,
      nspins: Sequence[int],
      ndim: int,
      **kwargs: Any,
  ) -> FeatureLayer:
    """Builds the FeatureLayer object.

    Args:
      natoms: number of atoms.
      nspins: tuple of the number of spin-up and spin-down electrons.
      ndim: dimension of the system.
      **kwargs: additional kwargs to use for creating the specific FeatureLayer.
    """


## Network settings ##


@attr.s(auto_attribs=True, kw_only=True)
class BaseNetworkOptions:
  """Options controlling the overall network architecture.

  Attributes:
    ndim: dimension of system. Change only with caution.
    determinants: Number of determinants to use.
    lattice: If None, assume OBC. Otherwise matrix with supercell lattice
      vectors.
    states: Number of outputs, one per excited (or ground) state. Ignored if 0.
    full_det: If true, evaluate determinants over all electrons. Otherwise,
      block-diagonalise determinants into spin channels.
    rescale_inputs: If true, rescale the inputs so they grow as log(|r|).
    bias_orbitals: If true, include a bias in the final linear layer to shape
      the outputs into orbitals.
    envelope: Envelope object to create and apply the multiplicative envelope.
    feature_layer: Feature object to create and apply the input features for the
      one- and two-electron layers.
    jastrow: Type of Jastrow factor if used, or 'none' if no Jastrow factor.
    complex_output: If true, the network outputs complex numbers.
    continuous_spin: If true, represent a two-component dynamical layer
      pseudospin via the continuous-spin spinor ansatz (Li et al.
      arXiv:2503.11756; Melton & Mitas PRE 96, 043305, 2017):
      ``phi_k(r_i, s_i; r_{!=i}) = phi_k^b(r_i; r_{!=i}) exp(+i s_i)
      + phi_k^t(r_i; r_{!=i}) exp(-i s_i)`` with ``s_i = data.spins[i] in
      [0, 2 pi)``. Spatial orbitals ``phi^{b/t}`` do not depend on ``s``,
      keeping the wavefunction strictly inside the exact physical spinor
      Hilbert space. Requires ``complex_output=True``. Defaults to False.
    com_momentum: Optional center-of-mass crystal momentum ``k_p`` of shape
      ``(ndim,)`` in ``Bohr^-1`` for translation-symmetrized wavefunctions
      (Li et al., arXiv:2503.11756 Eq. (9)). Must be paired with ``com_shifts``.
    com_shifts: Optional array of primitive lattice shifts ``l`` inside the
      simulation supercell, shape ``(n_shifts, ndim)`` in Bohr, used with
      ``com_momentum`` to project onto the ``k_p`` momentum sector.
    spatial_exchange_symmetrize: Optional explicit spatial exchange projection
      mode: ``None``/``'none'`` (disabled), ``'e_singlet'`` (``(1+P_e)/2``),
      ``'e_triplet'`` (``(1-P_e)/2``), ``'h_singlet'`` (``(1+P_h)/2``), or
      ``'eh_singlet'`` (``(1+P_e)(1+P_h)/4``).
  """

  ndim: int = 3
  lattice: Optional[jnp.ndarray] = None
  determinants: int = 16
  states: int = 0
  full_det: bool = True
  rescale_inputs: bool = False
  bias_orbitals: bool = False
  envelope: envelopes.Envelope = attr.ib(
      default=attr.Factory(
          envelopes.make_isotropic_envelope,
          takes_self=False))
  feature_layer: FeatureLayer = attr.ib(
      default=attr.Factory(
          lambda: make_ferminet_features(natoms=0), takes_self=False
      )
  )
  jastrow: jastrows.JastrowType = jastrows.JastrowType.NONE
  jastrow_kwargs: Optional[Mapping[str, Any]] = None
  complex_output: bool = False
  continuous_spin: bool = False
  com_momentum: Optional[jnp.ndarray] = None
  com_shifts: Optional[jnp.ndarray] = None
  spatial_exchange_symmetrize: Optional[str] = None


@attr.s(auto_attribs=True, kw_only=True)
class FermiNetOptions(BaseNetworkOptions):
  """Options controlling the FermiNet architecture.

  Attributes:
    hidden_dims: Tuple of pairs, where each pair contains the number of hidden
      units in the one-electron and two-electron stream in the corresponding
      layer of the FermiNet. The number of layers is given by the length of the
      tuple.
    separate_spin_channels: If True, use separate two-electron streams for
      spin-parallel and spin-antiparallel  pairs of electrons. If False, use the
      same stream for all pairs of electrons.
    schnet_electron_electron_convolutions: Tuple of embedding dimension to use
      for a SchNet-style convolution between the one- and two-electron streams
      at each layer of the network. If empty, the original FermiNet embedding is
      used.
    nuclear_embedding_dim: dimension of nuclear embedding to use for
      SchNet-style embeddings. If falsy, not used.
    electron_nuclear_aux_dims: Dimensions of each layer of the electron-nuclear
      auxiliary stream. If falsy, not used.
    schnet_electron_nuclear_convolutions: Dimension of the SchNet-style
      convolution between the nuclear embedding and the electron-nuclear
      auxiliary stream at each layer. If falsy, not used.
    use_last_layer: If true, the outputs of the one- and two-electron streams
      are combined into permutation-equivariant features and passed into the
      final orbital-shaping layer. Otherwise, just the output of the
      one-electron stream is passed into the orbital-shaping layer.
    agp: If True, use an Antisymmetric Geminal Power (AGP / AGPs) pairing
      determinant head following Lou et al., Phys. Rev. X 14, 021030 (2024)
      and arXiv:2604.24883 (2026) instead of single-particle Slater orbitals.
      Defaults to False for 100% backwards compatibility.
    agp_use_two_electron_stream: If True (and agp=True), include the layer-L
      two-electron stream contribution in the FermiNet geminal.
    agp_pairing: Pairing channel convention when agp=True. One of
      'interlayer' (default; pairs layer 0 with layer 1 for 2- or 4-channel
      bilayers), 'intralayer' (pairs adjacent spin channels (2m, 2m+1)), or
      'eh' (general electron-hole pairing supporting 2, 3, 4, or 6 channels,
      e.g. (n_e, n_h_inter, n_h_intra) or
      (n_e_up, n_e_dn, n_h_inter_up, n_h_inter_dn, n_h_intra_up, n_h_intra_dn)).
    agp_two_electron_symmetric: If True (and agp=True with
      agp_use_two_electron_stream=True), use the symmetrized product
      ``h_two[a, b] * h_two[b, a]^T`` matching Lou et al. (2024) Eq. (19).
      If False, use the directed ``h_two[a, b]`` features directly.
    agp_blocks: Optional explicit AGP pairing block specification
      ``((channels_a, channels_b), ...)`` overriding ``agp_pairing`` when not
      None.
    agp_geminal_residual: Optional configuration mapping for an additive
      Jastrow-stripped Gaussian-mixture ``phi_1s(r^2)`` geminal residual basis
      added directly to each AGP pair geminal after single-particle envelopes.
  """

  hidden_dims: FermiLayers = ((256, 32), (256, 32), (256, 32), (256, 32))
  separate_spin_channels: bool = False
  schnet_electron_electron_convolutions: Tuple[int, ...] = ()
  nuclear_embedding_dim: int = 0
  electron_nuclear_aux_dims: Tuple[int, ...] = ()
  schnet_electron_nuclear_convolutions: Tuple[int, ...] = ()
  use_last_layer: bool = False
  agp: bool = False
  agp_use_two_electron_stream: bool = True
  agp_pairing: str = 'interlayer'
  agp_two_electron_symmetric: bool = True
  agp_blocks: Optional[
      Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]
  ] = None
  agp_geminal_residual: Optional[Mapping[str, Any]] = None


# Network class.


@attr.s(auto_attribs=True)
class Network:
  options: BaseNetworkOptions
  init: InitFermiNet
  apply: FermiNetLike
  orbitals: OrbitalFnLike


# Internal utilities


def _split_spin_pairs(
    arr: jnp.ndarray,
    nspins: Tuple[int, int],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Splits array into parallel and anti-parallel spin channels.

  For an array of dimensions (nelec, nelec, ...), where nelec = sum(nspins),
  and the first nspins[0] elements along the first two axes correspond to the up
  electrons, we have an array like:

    up,up   | up,down
    down,up | down,down

  Split this into the diagonal and off-diagonal blocks. As nspins[0] !=
  nspins[1] in general, flatten the leading two dimensions before combining the
  blocks.

  Args:
    arr: array with leading dimensions (nelec, nelec).
    nspins: number of electrons in each spin channel.

  Returns:
    parallel, antiparallel arrays, where
       - parallel is of shape (nspins[0]**2 + nspins[1]**2, ...) and the first
         nspins[0]**2 elements correspond to the up,up block and the subsequent
         elements to the down,down block.
       - antiparallel is of shape (2 * nspins[0] + nspins[1], ...) and the first
         nspins[0] + nspins[1] elements correspond to the up,down block and the
         subsequent
         elements to the down,up block.
  """
  if len(nspins) != 2:
    raise ValueError(
        'Separate spin channels has not been verified with spin sampling.'
    )
  up_up, up_down, down_up, down_down = network_blocks.split_into_blocks(
      arr, nspins
  )
  trailing_dims = jnp.shape(arr)[2:]
  parallel_spins = [
      up_up.reshape((-1,) + trailing_dims),
      down_down.reshape((-1,) + trailing_dims),
  ]
  antiparallel_spins = [
      up_down.reshape((-1,) + trailing_dims),
      down_up.reshape((-1,) + trailing_dims),
  ]
  return (
      jnp.concatenate(parallel_spins, axis=0),
      jnp.concatenate(antiparallel_spins, axis=0),
  )


def _combine_spin_pairs(
    parallel_spins: jnp.ndarray,
    antiparallel_spins: jnp.ndarray,
    nspins: Tuple[int, int],
) -> jnp.ndarray:
  """Combines arrays of parallel spins and antiparallel spins.

  This is the reverse of _split_spin_pairs.

  Args:
    parallel_spins: array of shape (nspins[0]**2 + nspins[1]**2, ...).
    antiparallel_spins: array of shape (2 * nspins[0] * nspins[1], ...).
    nspins: number of electrons in each spin channel.

  Returns:
    array of shape (nelec, nelec, ...).
  """
  if len(nspins) != 2:
    raise ValueError(
        'Separate spin channels has not been verified with spin sampling.'
    )
  nsame_pairs = [nspin**2 for nspin in nspins]
  same_pair_partitions = network_blocks.array_partitions(nsame_pairs)
  up_up, down_down = jnp.split(parallel_spins, same_pair_partitions, axis=0)
  up_down, down_up = jnp.split(antiparallel_spins, 2, axis=0)
  trailing_dims = jnp.shape(parallel_spins)[1:]
  up = jnp.concatenate(
      (
          up_up.reshape((nspins[0], nspins[0]) + trailing_dims),
          up_down.reshape((nspins[0], nspins[1]) + trailing_dims),
      ),
      axis=1,
  )
  down = jnp.concatenate(
      (
          down_up.reshape((nspins[1], nspins[0]) + trailing_dims),
          down_down.reshape((nspins[1], nspins[1]) + trailing_dims),
      ),
      axis=1,
  )
  return jnp.concatenate((up, down), axis=0)


## Network layers: features ##


def construct_input_features(
    pos: jnp.ndarray,
    atoms: jnp.ndarray,
    ndim: int = 3) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Constructs inputs to Fermi Net from raw electron and atomic positions.

  Args:
    pos: electron positions. Shape (nelectrons*ndim,).
    atoms: atom positions. Shape (natoms, ndim).
    ndim: dimension of system. Change only with caution.

  Returns:
    ae, ee, r_ae, r_ee tuple, where:
      ae: atom-electron vector. Shape (nelectron, natom, ndim).
      ee: atom-electron vector. Shape (nelectron, nelectron, ndim).
      r_ae: atom-electron distance. Shape (nelectron, natom, 1).
      r_ee: electron-electron distance. Shape (nelectron, nelectron, 1).
    The diagonal terms in r_ee are masked out such that the gradients of these
    terms are also zero.
  """
  assert atoms.shape[1] == ndim
  ae = jnp.reshape(pos, [-1, 1, ndim]) - atoms[None, ...]
  ee = jnp.reshape(pos, [1, -1, ndim]) - jnp.reshape(pos, [-1, 1, ndim])

  r_ae = jnp.linalg.norm(ae, axis=2, keepdims=True)
  # Avoid computing the norm of zero, as is has undefined grad
  n = ee.shape[0]
  r_ee = (
      jnp.linalg.norm(ee + jnp.eye(n)[..., None], axis=-1) * (1.0 - jnp.eye(n)))
  return ae, ee, r_ae, r_ee[..., None]


def make_ferminet_features(
    natoms: int,
    nspins: Optional[Sequence[int]] = None,
    ndim: int = 3,
    rescale_inputs: bool = False,
    **kwargs: Any,
) -> FeatureLayer:
  """Returns the init and apply functions for the standard features."""

  del nspins, kwargs

  def init() -> Tuple[Tuple[int, int], Param]:
    return (natoms * (ndim + 1), ndim + 1), {}

  def apply(
      ae, r_ae, ee, r_ee, **params: jnp.ndarray
  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    del params
    if rescale_inputs:
      log_r_ae = jnp.log(1 + r_ae)  # grows as log(r) rather than r
      ae_features = jnp.concatenate((log_r_ae, ae * log_r_ae / r_ae), axis=2)

      log_r_ee = jnp.log(1 + r_ee)
      ee_features = jnp.concatenate((log_r_ee, ee * log_r_ee / r_ee), axis=2)

    else:
      ae_features = jnp.concatenate((r_ae, ae), axis=2)
      ee_features = jnp.concatenate((r_ee, ee), axis=2)
    ae_features = jnp.reshape(ae_features, [jnp.shape(ae_features)[0], -1])
    return ae_features, ee_features

  return FeatureLayer(init=init, apply=apply)


## Network layers: permutation-equivariance ##


def construct_symmetric_features(
    h_one: jnp.ndarray,
    h_two: jnp.ndarray,
    nspins: Tuple[int, int],
    h_aux: Optional[jnp.ndarray],
) -> jnp.ndarray:
  """Combines intermediate features from rank-one and -two streams.

  Args:
    h_one: set of one-electron features. Shape: (nelectrons, n1), where n1 is
      the output size of the previous layer.
    h_two: set of two-electron features. Shape: (nelectrons, nelectrons, n2),
      where n2 is the output size of the previous layer.
    nspins: Number of spin-up and spin-down electrons.
    h_aux: optional auxiliary features to include. Shape (nelectrons, naux).

  Returns:
    array containing the permutation-equivariant features: the input set of
    one-electron features, the mean of the one-electron features over each
    (occupied) spin channel, and the mean of the two-electron features over each
    (occupied) spin channel. Output shape (nelectrons, 3*n1 + 2*n2 + naux) if
    there are both spin-up and spin-down electrons and
    (nelectrons, 2*n1 + n2 + naux) otherwise.
  """
  # Split features into spin up and spin down electrons
  spin_partitions = network_blocks.array_partitions(nspins)
  h_ones = jnp.split(h_one, spin_partitions, axis=0)
  h_twos = jnp.split(h_two, spin_partitions, axis=0)

  # Construct inputs to next layer
  # h.size == 0 corresponds to unoccupied spin channels.
  g_one = [jnp.mean(h, axis=0, keepdims=True) for h in h_ones if h.size > 0]
  g_one = [jnp.tile(g, [h_one.shape[0], 1]) for g in g_one]

  g_two = [jnp.mean(h, axis=0) for h in h_twos if h.size > 0]

  features = [h_one] + g_one + g_two
  if h_aux is not None:
    features.append(h_aux)
  return jnp.concatenate(features, axis=1)


## Network layers: main layers ##


def make_schnet_convolution(
    nspins: Tuple[int, int], separate_spin_channels: bool
):
  """Returns init/apply pair for SchNet-style convolutions.

  See Gerard et al, arXiv:2205.09438.

  Args:
    nspins: number of electrons in each spin channel.
    separate_spin_channels: If True, treat pairs of spin-parallel and
      spin-antiparallel electrons with separate  embeddings. If False, use the
      same embedding for all pairs.
  """

  def init(
      key: chex.PRNGKey, dims_one: int, dims_two: int, embedding_dim: int
  ) -> ParamTree:
    """Returns parameters for learned Schnet convolutions.

    Args:
      key: PRNG state.
      dims_one: number of hidden units of the one-electron layer.
      dims_two: number of hidden units of the two-electron layer.
      embedding_dim: embedding dimension to use for the convolution.
    """
    nchannels = 2 if separate_spin_channels else 1
    key_one, *key_two = jax.random.split(key, num=nchannels + 1)
    h_one_kernel = network_blocks.init_linear_layer(
        key_one, in_dim=dims_one, out_dim=embedding_dim, include_bias=False
    )
    h_two_kernels = []
    for i in range(nchannels):
      h_two_kernels.append(
          network_blocks.init_linear_layer(
              key_two[i],
              in_dim=dims_two,
              out_dim=embedding_dim,
              include_bias=False,
          )
      )
    return {
        'single': h_one_kernel['w'],
        'double': [kernel['w'] for kernel in h_two_kernels],
    }

  def apply(
      params: ParamTree, h_one: jnp.ndarray, h_two: Tuple[jnp.ndarray, ...]
  ) -> jnp.ndarray:
    """Applies the convolution B h_two . C h_one."""
    # Two distinctions from Gerard et al. They give the electron-electron
    # embedding in Eq 6 as
    # \sum_j B_{sigma_{ij}}(h_{ij} * C_{sigma_{ij}}(h_{j}
    # ie the C kernel is also dependent upon the spin pair. This does not match
    # the definition in the PauliNet paper. We keep the C kernel independent of
    # spin pair, and make B dependent upon spin-pair if separate_spin_channels
    # is True.
    # This (and Eq 5) gives that all j electrons are summed over, whereas
    # FermiNet concatenates the sum over spin up and spin-down electrons
    # separately. We follow the latter always.
    # These changes are in keeping with the spirit of FermiNet and SchNet
    # convolutions, if not the detail provided by Gerard et al.
    h_one_embedding = network_blocks.linear_layer(h_one, params['single'])  # pyrefly: ignore[bad-argument-type, bad-index]
    h_two_embeddings = [
        network_blocks.linear_layer(h_two_channel, layer_param)  # pyrefly: ignore[bad-argument-type]
        for h_two_channel, layer_param in zip(h_two, params['double'])  # pyrefly: ignore[bad-index]
    ]
    if separate_spin_channels:
      # h_two is a tuple of parallel spin pairs and anti-parallel spin pairs.
      h_two_embedding = _combine_spin_pairs(
          h_two_embeddings[0], h_two_embeddings[1], nspins
      )
    else:
      h_two_embedding = h_two_embeddings[0]
    return h_one_embedding * h_two_embedding

  return init, apply


def make_schnet_electron_nuclear_convolution():
  """Returns init/apply pair for SchNet-style convolutions for electrons-ions.

  See Gerard et al, arXiv:2205.09438.
  """

  def init(
      key: chex.PRNGKey,
      electron_nuclear_dim: int,
      nuclear_dim: int,
      embedding_dim: int,
  ) -> Param:
    key1, key2 = jax.random.split(key)
    return {
        'electron_ion_embedding': network_blocks.init_linear_layer(
            key1,
            in_dim=electron_nuclear_dim,
            out_dim=embedding_dim,
            include_bias=False,
        )['w'],
        'ion_embedding': network_blocks.init_linear_layer(
            key2, in_dim=nuclear_dim, out_dim=embedding_dim, include_bias=False
        )['w'],
    }

  def apply(
      params: Param, h_ion_nuc: jnp.ndarray, nuc_embedding: jnp.ndarray
  ) -> jnp.ndarray:
    # h_ion_nuc is (nelec, natom, electron_nuclear_dim)
    # nuc_embedding is (natom, nuclear_dim)
    ion_nuc_conv = (h_ion_nuc @ params['electron_ion_embedding']) * (
        nuc_embedding[None] @ params['ion_embedding']
    )
    return jnp.sum(ion_nuc_conv, axis=1)

  return init, apply


def make_fermi_net_layers(
    nspins: Tuple[int, int],
    natoms: int,
    options: FermiNetOptions,
    *,
    return_two_electron: bool = False,
) -> Tuple[InitLayersFn, ApplyLayersFn]:
  """Creates the permutation-equivariant and interaction layers for FermiNet.

  Args:
    nspins: Tuple with number of spin up and spin down electrons.
    natoms: number of atoms.
    options: network options.
    return_two_electron: If True, also update the two-electron stream in the
      final layer and return ``((output_dim_one, output_dim_two), params)``
      from ``init`` and ``(h_to_orbitals, h_two_full)`` from ``apply`` (used
      by AGP geminals). Defaults to False for exact backwards compatibility.

  Returns:
    Tuple of init, apply functions.
  """

  schnet_electron_init, schnet_electron_apply = make_schnet_convolution(
      nspins=nspins, separate_spin_channels=options.separate_spin_channels
  )
  schnet_electron_nuclear_init, schnet_electron_nuclear_apply = (
      make_schnet_electron_nuclear_convolution()
  )

  if all(
      len(hidden_dims) != len(options.hidden_dims[0])
      for hidden_dims in options.hidden_dims
  ):
    raise ValueError(
        'Each layer does not have the same number of streams: '
        f'{options.hidden_dims}'
    )

  if options.use_last_layer:
    num_convolutions = len(options.hidden_dims) + 1
  else:
    num_convolutions = len(options.hidden_dims)
  if (
      options.schnet_electron_electron_convolutions
      and len(options.schnet_electron_electron_convolutions) != num_convolutions
  ):
    raise ValueError(
        'Inconsistent number of layers for convolution and '
        'one- and two-electron streams. '
        f'{len(options.schnet_electron_electron_convolutions)=}, '
        f'expected {num_convolutions} layers.'
    )
  e_ion_options = (
      options.nuclear_embedding_dim,
      options.electron_nuclear_aux_dims,
      options.schnet_electron_nuclear_convolutions,
  )
  if any(e_ion_options) != all(e_ion_options):
    raise ValueError(
        'A subset of options set for electron-ion '
        'auxiliary stream: '
        f'{options.nuclear_embedding_dim=} '
        f'{options.electron_nuclear_aux_dims=} '
        f'{options.schnet_electron_nuclear_convolutions=}'
    )
  if (
      options.electron_nuclear_aux_dims
      and len(options.electron_nuclear_aux_dims) < num_convolutions - 1
  ):
    raise ValueError(
        'Too few layers in electron-nuclear auxiliary stream. '
        f'{options.electron_nuclear_aux_dims=}, '
        f'expected {num_convolutions-1} layers.'
    )
  if (
      options.schnet_electron_nuclear_convolutions
      and len(options.schnet_electron_nuclear_convolutions) != num_convolutions
  ):
    raise ValueError(
        'Inconsistent number of layers for convolution and '
        'one- and two-electron streams. '
        f'{len(options.schnet_electron_nuclear_convolutions)=}, '
        f'expected {num_convolutions} layers.'
    )

  def init(key: chex.PRNGKey) -> Tuple[int, ParamTree]:
    """Returns tuple of output dimension from the final layer and parameters."""

    params = {}
    key, nuclear_key = jax.random.split(key, num=2)
    (num_one_features, num_two_features), params['input'] = (
        options.feature_layer.init()
    )
    if options.nuclear_embedding_dim:
      # Gerard et al project each nuclear charge to a separate vector.
      params['nuclear'] = network_blocks.init_linear_layer(
          nuclear_key,
          in_dim=1,
          out_dim=options.nuclear_embedding_dim,
          include_bias=True,
      )

    # The input to layer L of the one-electron stream is from
    # construct_symmetric_features and shape (nelectrons, nfeatures), where
    # nfeatures is
    # i) output from the previous one-electron layer (out1);
    # ii) the mean for each spin channel from each layer (out1 * # channels);
    # iii) the mean for each spin channel from each two-electron layer (out2 * #
    # channels)
    # iv) any additional features from auxiliary streams.
    # We don't create features for spin channels
    # which contain no electrons (i.e. spin-polarised systems).
    nchannels = len([nspin for nspin in nspins if nspin > 0])

    def nfeatures(out1, out2, aux):
      return (nchannels + 1) * out1 + nchannels * out2 + aux

    # one-electron stream, per electron:
    #  - one-electron features per atom (default: electron-atom vectors
    #    (ndim/atom) and distances (1/atom)),
    # two-electron stream, per pair of electrons:
    #  - two-electron features per electron pair (default: electron-electron
    #    vector (dim) and distance (1))
    dims_one_in = num_one_features
    dims_two_in = num_two_features
    # Note SchNet-style convolution with a electron-nuclear stream assumes
    # FermiNet features currently.
    dims_e_aux_in = num_one_features // natoms

    key, subkey = jax.random.split(key)
    layers = []
    for i in range(len(options.hidden_dims)):
      layer_params = {}
      key, single_key, *double_keys, aux_key = jax.random.split(key, num=5)

      # Learned convolution on each layer.
      if options.schnet_electron_electron_convolutions:
        key, subkey = jax.random.split(key)
        layer_params['schnet'] = schnet_electron_init(
            subkey,
            dims_one=dims_one_in,
            dims_two=dims_two_in,
            embedding_dim=options.schnet_electron_electron_convolutions[i],
        )
        dims_two_embedding = options.schnet_electron_electron_convolutions[i]
      else:
        dims_two_embedding = dims_two_in
      if options.schnet_electron_nuclear_convolutions:
        key, subkey = jax.random.split(key)
        layer_params['schnet_nuclear'] = schnet_electron_nuclear_init(
            subkey,
            electron_nuclear_dim=dims_e_aux_in,
            nuclear_dim=options.nuclear_embedding_dim,
            embedding_dim=options.schnet_electron_nuclear_convolutions[i],
        )
        dims_aux = options.schnet_electron_nuclear_convolutions[i]
      else:
        dims_aux = 0

      dims_one_in = nfeatures(dims_one_in, dims_two_embedding, dims_aux)

      # Layer initialisation
      dims_one_out, dims_two_out = options.hidden_dims[i]
      layer_params['single'] = network_blocks.init_linear_layer(
          single_key,
          in_dim=dims_one_in,
          out_dim=dims_one_out,
          include_bias=True,
      )

      is_last_hidden = i == len(options.hidden_dims) - 1
      if not is_last_hidden or options.use_last_layer:
        ndouble_channels = 2 if options.separate_spin_channels else 1
        layer_params['double'] = []
        for ichannel in range(ndouble_channels):
          layer_params['double'].append(
              network_blocks.init_linear_layer(
                  double_keys[ichannel],
                  in_dim=dims_two_in,
                  out_dim=dims_two_out,
                  include_bias=True,
              )
          )
        if not options.separate_spin_channels:
          # Just have a single dict rather than a list of length 1 to match
          # older behaviour (when one stream was used for all electron pairs).
          layer_params['double'] = layer_params['double'][0]
        if options.electron_nuclear_aux_dims:
          layer_params['electron_ion'] = network_blocks.init_linear_layer(
              aux_key,
              in_dim=dims_e_aux_in,
              out_dim=options.electron_nuclear_aux_dims[i],
              include_bias=True,
          )
          dims_e_aux_in = options.electron_nuclear_aux_dims[i]
      elif return_two_electron:
        # Final layer two-electron update solely for AGP geminals (when
        # use_last_layer=False). If separate_spin_channels=True (2-channel),
        # AGP only consumes antiparallel pairs (0,1) and (1,0), so avoid
        # creating an unused parallel-spin parameter block that would have
        # zero gradient under KFAC.
        if options.separate_spin_channels:
          layer_params['double_antiparallel'] = (
              network_blocks.init_linear_layer(
                  double_keys[1],
                  in_dim=dims_two_in,
                  out_dim=dims_two_out,
                  include_bias=True,
              )
          )
        else:
          layer_params['double'] = network_blocks.init_linear_layer(
              double_keys[0],
              in_dim=dims_two_in,
              out_dim=dims_two_out,
              include_bias=True,
          )

      layers.append(layer_params)
      dims_one_in = dims_one_out
      dims_two_in = dims_two_out

    dims_two_out_final = dims_two_in

    if options.use_last_layer:
      layers.append({})
      # Pass symmetric features to the orbital shaping layer.
      if options.schnet_electron_electron_convolutions:
        key, subkey = jax.random.split(key)
        layers[-1]['schnet'] = schnet_electron_init(
            subkey,
            dims_one=dims_one_in,
            dims_two=dims_two_in,
            embedding_dim=options.schnet_electron_electron_convolutions[-1],
        )
        dims_two_in = options.schnet_electron_electron_convolutions[-1]
      if options.schnet_electron_nuclear_convolutions:
        key, subkey = jax.random.split(key)
        layers[-1]['schnet_nuclear'] = schnet_electron_nuclear_init(
            subkey,
            electron_nuclear_dim=dims_e_aux_in,
            nuclear_dim=options.nuclear_embedding_dim,
            embedding_dim=options.schnet_electron_nuclear_convolutions[-1],
        )
        dims_aux = options.schnet_electron_nuclear_convolutions[-1]
      else:
        dims_aux = 0
      output_dims = nfeatures(dims_one_in, dims_two_in, dims_aux)
    else:
      # Pass output of the one-electron stream straight to orbital shaping.
      output_dims = dims_one_in

    params['streams'] = layers

    if return_two_electron:
      return (output_dims, dims_two_out_final), params
    return output_dims, params

  def electron_electron_convolution(
      params: ParamTree,
      h_one: jnp.ndarray,
      h_two: Tuple[jnp.ndarray, ...],
  ) -> jnp.ndarray:
    if options.schnet_electron_electron_convolutions:
      # SchNet-style embedding: convolve embeddings of one- and two-electron
      # streams.
      h_two_embedding = schnet_electron_apply(params['schnet'], h_one, h_two)  # pyrefly: ignore[bad-index]
    elif options.separate_spin_channels:
      # FermiNet embedding from separate spin channels for parallel and
      # anti-parallel pairs of spins. Need to reshape and combine spin channels.
      h_two_embedding = _combine_spin_pairs(h_two[0], h_two[1], nspins)
    else:
      # Original FermiNet embedding.
      h_two_embedding = h_two[0]
    return h_two_embedding

  def apply_layer(
      params: Mapping[str, ParamTree],
      h_one: jnp.ndarray,
      h_two: Tuple[jnp.ndarray, ...],
      h_elec_ion: Optional[jnp.ndarray],
      nuclear_embedding: Optional[jnp.ndarray],
  ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, ...], Optional[jnp.ndarray]]:
    if options.separate_spin_channels:
      assert len(h_two) == 2
    else:
      assert len(h_two) == 1

    residual = lambda x, y: (x + y) / jnp.sqrt(2.0) if x.shape == y.shape else y

    # Permutation-equivariant block.
    h_two_embedding = electron_electron_convolution(params, h_one, h_two)
    if options.schnet_electron_nuclear_convolutions:
      h_aux = schnet_electron_nuclear_apply(
          params['schnet_nuclear'], h_elec_ion, nuclear_embedding
      )
    else:
      h_aux = None
    h_one_in = construct_symmetric_features(
        h_one, h_two_embedding, nspins, h_aux=h_aux
    )

    # Execute next layer.
    h_one_next = jnp.tanh(
        network_blocks.linear_layer(h_one_in, **params['single'])  # pyrefly: ignore[bad-unpacking, missing-argument]
    )
    h_one = residual(h_one, h_one_next)
    # Only perform the auxiliary streams if parameters are present (ie not the
    # final layer of the network if use_last_layer is False).
    if 'double' in params:
      if options.separate_spin_channels:
        params_double = params['double']
      else:
        # Using one stream for pairs of electrons. Make a sequence of params of
        # same length as h_two.
        params_double = [params['double']]
      h_two_next = [
          jnp.tanh(network_blocks.linear_layer(prev, **param))  # pyrefly: ignore[bad-unpacking, missing-argument]
          for prev, param in zip(h_two, params_double)
      ]
      h_two = tuple(residual(prev, new) for prev, new in zip(h_two, h_two_next))
    elif 'double_antiparallel' in params:
      h_two_anti_next = jnp.tanh(
          network_blocks.linear_layer(h_two[1], **params['double_antiparallel'])  # pyrefly: ignore[bad-unpacking, missing-argument]
      )
      h_two = (h_two[0], residual(h_two[1], h_two_anti_next))
    if h_elec_ion is not None and 'electron_ion' in params:
      h_elec_ion = network_blocks.linear_layer(  # pyrefly: ignore[missing-argument]
          h_elec_ion, **params['electron_ion']  # pyrefly: ignore[bad-unpacking]
      )

    return h_one, h_two, h_elec_ion

  def apply(
      params,
      *,
      ae: jnp.ndarray,
      r_ae: jnp.ndarray,
      ee: jnp.ndarray,
      r_ee: jnp.ndarray,
      spins: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> jnp.ndarray:
    """Applies the FermiNet interaction layers to a walker configuration.

    Args:
      params: parameters for the interaction and permutation-equivariant layers.
      ae: electron-nuclear vectors.
      r_ae: electron-nuclear distances.
      ee: electron-electron vectors.
      r_ee: electron-electron distances.
      spins: spin of each electron.
      charges: nuclear charges.

    Returns:
      Array of shape (nelectron, output_dim), where the output dimension,
      output_dim, is given by init, and is suitable for projection into orbital
      space.
    """
    del spins  # Unused.

    ae_features, ee_features = options.feature_layer.apply(
        ae=ae, r_ae=r_ae, ee=ee, r_ee=r_ee, **params['input']
    )

    if options.electron_nuclear_aux_dims:
      # Electron-ion auxiliary stream just takes electron-ion vectors and
      # distances.
      h_elec_ion = jnp.reshape(ae_features, (ae_features.shape[0], natoms, -1))
    else:
      h_elec_ion = None

    h_one = ae_features  # single-electron features

    if options.separate_spin_channels:
      # Use the same stream for spin-parallel and spin-antiparallel electrons.
      # In order to handle different numbers of spin-up and spin-down electrons,
      # flatten the i,j indices.
      # Shapes: (nup*nup + ndown*ndown, nfeatures), (nup*down*2, nfeatures).
      h_two = _split_spin_pairs(ee_features, nspins)
    else:
      # Use the same stream for spin-parallel and spin-antiparallel electrons.
      # Keep as 3D array to make splitting over spin channels in
      # construct_symmetric_features simple.
      # Shape: (nelectron, nelectron, nfeatures)
      h_two = [ee_features]

    if options.nuclear_embedding_dim:
      nuclear_embedding = network_blocks.linear_layer(
          charges[:, None], **params['nuclear']
      )
    else:
      nuclear_embedding = None

    for i in range(len(options.hidden_dims)):
      h_one, h_two, h_elec_ion = apply_layer(
          params['streams'][i],
          h_one,
          h_two,  # pyrefly: ignore[bad-argument-type]
          h_elec_ion,
          nuclear_embedding,
      )

    if options.use_last_layer:
      last_layer = params['streams'][-1]
      h_two_embedding = electron_electron_convolution(last_layer, h_one, h_two)  # pyrefly: ignore[bad-argument-type]
      if options.schnet_electron_nuclear_convolutions:
        h_aux = schnet_electron_nuclear_apply(
            last_layer['schnet_nuclear'], h_elec_ion, nuclear_embedding
        )
      else:
        h_aux = None
      h_to_orbitals = construct_symmetric_features(
          h_one, h_two_embedding, nspins, h_aux=h_aux
      )
    else:
      # Didn't apply the final two-electron and auxiliary layers. Just forward
      # the output of the one-electron stream to the orbital projection layer.
      h_to_orbitals = h_one

    if return_two_electron:
      if options.separate_spin_channels:
        if 'double_antiparallel' in params['streams'][-1]:
          # Parallel-spin entries are unused by 2-channel AGP geminals; pad
          # with zeros matching h_two[1]'s trailing dim so _combine_spin_pairs
          # works even when hidden_dims[-2][1] != hidden_dims[-1][1].
          parallel_pad = jnp.zeros(
              (h_two[0].shape[0], h_two[1].shape[-1]), dtype=h_two[1].dtype
          )
          h_two_full = _combine_spin_pairs(parallel_pad, h_two[1], nspins)
        else:
          h_two_full = _combine_spin_pairs(h_two[0], h_two[1], nspins)
      else:
        h_two_full = h_two[0]
      return h_to_orbitals, h_two_full

    return h_to_orbitals

  return init, apply  # pyrefly: ignore[bad-return]


## Network layers: orbitals ##


def _resolve_jastrow_kwargs_for_options(
    options: BaseNetworkOptions,
) -> Optional[Mapping[str, Any]]:
  """Returns effective ``jastrow_kwargs`` consistent with exchange projection.

  When ``options.jastrow`` is ``RYTOVA_KELDYSH`` and
  ``options.spatial_exchange_symmetrize == 'e_triplet'``, opposite-spin
  electrons in channels ``(0, 1)`` are projected onto a spatially antisymmetric
  (``|m| = 1``) state, which requires the ``|m| = 1`` logarithmic coalescence
  coefficient ``c_1 = -mu / (4 * kappa * r_0)`` instead of ``c_0 = 2 * c_1``.
  """
  if options.jastrow != jastrows.JastrowType.RYTOVA_KELDYSH:
    return options.jastrow_kwargs
  mode = _normalize_spatial_exchange_mode(options.spatial_exchange_symmetrize)
  if mode != 'e_triplet':
    return options.jastrow_kwargs
  merged = dict(options.jastrow_kwargs) if options.jastrow_kwargs is not None else {}
  existing = merged.get('antisymmetric_channel_pairs')
  pairs: list[Tuple[int, int]] = []
  seen: set[Tuple[int, int]] = set()
  if existing is not None:
    for pair in existing:
      ca, cb = int(pair[0]), int(pair[1])
      canon = (min(ca, cb), max(ca, cb))
      if canon not in seen:
        seen.add(canon)
        pairs.append((ca, cb))
  if (0, 1) not in seen:
    pairs.append((0, 1))
  merged['antisymmetric_channel_pairs'] = tuple(pairs)
  return merged


def make_orbitals(
    nspins: Tuple[int, int],
    charges: jnp.ndarray,
    options: BaseNetworkOptions,
    equivariant_layers: Tuple[InitLayersFn, ApplyLayersFn],
):
  """Returns init, apply pair for orbitals.

  Args:
    nspins: Tuple with number of spin up and spin down electrons.
    charges: (atom) array of atomic nuclear charges.
    options: Network configuration.
    equivariant_layers: Tuple of init, apply functions for the equivariant
      interaction part of the network.
  """

  if options.continuous_spin and not options.complex_output:
    raise ValueError(
        'continuous_spin=True requires complex_output=True.'
    )

  equivariant_layers_init, equivariant_layers_apply = equivariant_layers

  # Optional Jastrow factor.
  jastrow_init, jastrow_apply = jastrows.get_jastrow(
      options.jastrow,
      options.lattice,
      options.ndim,
      _resolve_jastrow_kwargs_for_options(options),
  )

  def init(key: chex.PRNGKey) -> ParamTree:
    """Returns initial random parameters for creating orbitals.

    Args:
      key: RNG state.
    """
    key, subkey = jax.random.split(key)
    params = {}
    dims_orbital_in, params['layers'] = equivariant_layers_init(subkey)

    active_spin_channels = [spin for spin in nspins if spin > 0]
    nchannels = len(active_spin_channels)
    if nchannels == 0:
      raise ValueError('No electrons present!')

    # How many spin-orbitals do we need to create per spin channel?
    nspin_orbitals = []
    nspin_envelope_dims = []
    num_states = max(options.states, 1)
    for nspin in active_spin_channels:
      if options.full_det:
        # Dense determinant. Need N orbitals per electron per determinant.
        norbitals = sum(nspins) * options.determinants * num_states
      else:
        # Spin-factored block-diagonal determinant. Need nspin orbitals per
        # electron per determinant.
        norbitals = nspin * options.determinants * num_states
      nspin_envelope_dims.append(norbitals)
      if options.complex_output:
        norbitals *= 2  # one output is real, one is imaginary
      if options.continuous_spin:
        norbitals *= 2  # bottom-layer and top-layer spinor components
      nspin_orbitals.append(norbitals)

    # create envelope params
    natom = charges.shape[0]
    if options.envelope.apply_type == envelopes.EnvelopeType.PRE_ORBITAL:
      # Applied to output from final layer of 1e stream.
      output_dims = dims_orbital_in
    elif options.envelope.apply_type == envelopes.EnvelopeType.PRE_DETERMINANT:
      # Applied to orbitals (shared across bottom/top spinor components,
      # matching Li et al. arXiv:2503.11756 SI Eq. (7)).
      output_dims = nspin_envelope_dims
    else:
      raise ValueError('Unknown envelope type')
    params['envelope'] = options.envelope.init(
        natom=natom, output_dims=output_dims, ndim=options.ndim
    )

    # Jastrow params.
    if jastrow_init is not None:
      params['jastrow'] = jastrow_init()

    # orbital shaping
    orbitals = []
    for nspin_orbital in nspin_orbitals:
      key, subkey = jax.random.split(key)
      orbitals.append(
          network_blocks.init_linear_layer(
              subkey,
              in_dim=dims_orbital_in,
              out_dim=nspin_orbital,
              include_bias=options.bias_orbitals,
          )
      )
    params['orbital'] = orbitals

    return params

  def apply(
      params,
      pos: jnp.ndarray,
      spins: jnp.ndarray,
      atoms: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> Sequence[jnp.ndarray]:
    """Forward evaluation of the Fermionic Neural Network up to the orbitals.

    Args:
      params: network parameter tree.
      pos: The electron positions, a 3N dimensional vector.
      spins: The electron spins, an N dimensional vector.
      atoms: Array with positions of atoms.
      charges: Array with atomic charges.

    Returns:
      One matrix (two matrices if options.full_det is False) that exchange
      columns under the exchange of inputs of shape (ndet, nalpha+nbeta,
      nalpha+nbeta) (or (ndet, nalpha, nalpha) and (ndet, nbeta, nbeta)).
    """
    ae, ee, r_ae, r_ee = construct_input_features(pos, atoms, ndim=options.ndim)
    h_to_orbitals = equivariant_layers_apply(
        params['layers'],
        ae=ae,
        r_ae=r_ae,
        ee=ee,
        r_ee=r_ee,
        spins=spins,
        charges=charges,
    )

    if options.envelope.apply_type == envelopes.EnvelopeType.PRE_ORBITAL:
      envelope_factor = options.envelope.apply(
          ae=ae, r_ae=r_ae, r_ee=r_ee, **params['envelope']
      )
      h_to_orbitals = envelope_factor * h_to_orbitals
    # Note split creates arrays of size 0 for spin channels without electrons.
    h_to_orbitals = jnp.split(
        h_to_orbitals, network_blocks.array_partitions(nspins), axis=0
    )
    # Drop unoccupied spin channels
    h_to_orbitals = [h for h, spin in zip(h_to_orbitals, nspins) if spin > 0]
    active_spin_channels = [spin for spin in nspins if spin > 0]
    active_spin_partitions = network_blocks.array_partitions(
        active_spin_channels
    )
    # Create orbitals.
    orbitals = [
        network_blocks.linear_layer(h, **p)
        for h, p in zip(h_to_orbitals, params['orbital'])
    ]
    if options.complex_output:
      # create imaginary orbitals
      orbitals = [
          orbital[..., ::2] + 1.0j * orbital[..., 1::2] for orbital in orbitals
      ]

    if options.continuous_spin:
      # Combine bottom- and top-layer spatial orbitals with continuous spin
      # basis functions exp(+i s_i) and exp(-i s_i). Spatial orbitals do not
      # depend on s, keeping Psi strictly in the physical spinor subspace.
      spins_channels = jnp.split(spins, active_spin_partitions, axis=0)
      spinor_orbitals = []
      for orbital, s_ch in zip(orbitals, spins_channels):
        orbital_b, orbital_t = jnp.split(orbital, 2, axis=-1)
        exp_pos = jnp.cos(s_ch) + 1.0j * jnp.sin(s_ch)
        exp_neg = jnp.cos(s_ch) - 1.0j * jnp.sin(s_ch)
        spinor_orbitals.append(
            orbital_b * exp_pos[:, None] + orbital_t * exp_neg[:, None]
        )
      orbitals = spinor_orbitals

    # Apply envelopes if required.
    if options.envelope.apply_type == envelopes.EnvelopeType.PRE_DETERMINANT:
      ae_channels = jnp.split(ae, active_spin_partitions, axis=0)
      r_ae_channels = jnp.split(r_ae, active_spin_partitions, axis=0)
      r_ee_channels = jnp.split(r_ee, active_spin_partitions, axis=0)
      for i in range(len(active_spin_channels)):
        env_factor = options.envelope.apply(
            ae=ae_channels[i],
            r_ae=r_ae_channels[i],
            r_ee=r_ee_channels[i],
            **params['envelope'][i],
        )
        if (
            not params['envelope'][i]
            and env_factor.ndim == 2
            and env_factor.shape[-1] != 1
            and env_factor.shape[-1] != orbitals[i].shape[-1]
        ):
          col_idx = jnp.arange(orbitals[i].shape[-1]) % env_factor.shape[-1]
          env_factor = env_factor[:, col_idx]
        orbitals[i] = orbitals[i] * env_factor

    # Reshape into matrices.
    shapes = [
        (spin, -1, sum(nspins) if options.full_det else spin)
        for spin in active_spin_channels
    ]
    orbitals = [
        jnp.reshape(orbital, shape) for orbital, shape in zip(orbitals, shapes)
    ]
    orbitals = [jnp.transpose(orbital, (1, 0, 2)) for orbital in orbitals]
    if options.full_det:
      orbitals = [jnp.concatenate(orbitals, axis=1)]

    # Optionally apply Jastrow factor for electron cusp conditions.
    # Added pre-determinant for compatibility with pretraining.
    if jastrow_apply is not None:
      jastrow = jnp.exp(
          jastrow_apply(ee, params['jastrow'], nspins) / sum(nspins)
      )
      orbitals = [orbital * jastrow for orbital in orbitals]

    return orbitals

  return init, apply


def _resolve_agp_blocks(
    nspins: Sequence[int],
    full_det: bool,
    agp_pairing: str,
    agp_blocks: Optional[
        Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]
    ] = None,
) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]:
  """Resolves non-empty AGP pairing blocks ``((channels_a, channels_b), ...)``.

  Each returned block pairs the fermion channels in ``channels_a`` (rows of the
  geminal block) with the fermion channels in ``channels_b`` (columns of the
  geminal block), padding with unpaired single-particle orbitals when
  ``sum(nspins[a]) != sum(nspins[b])`` as in Lou et al., Phys. Rev. X 14,
  021030 (2024) Eq. (31) and arXiv:2604.24883 (2026) Eq. (1).

  Args:
    nspins: Particle counts per fermion channel.
    full_det: For 4-channel ``'interlayer'`` / ``'eh'`` or 6-channel ``'eh'``
      pairing, True pairs all electron channels against all hole channels in a
      single dense ``max(N_e, N_h)`` AGP determinant; False separates into
      spin-matched AGP blocks. Has no effect for 2-channel, 3-channel, or
      ``'intralayer'`` pairing, or when ``agp_blocks`` is explicitly given.
    agp_pairing: One of ``'interlayer'``, ``'intralayer'``, or ``'eh'``. For
      2-channel ``(n_0, n_1)`` systems, all modes pair channel 0 with channel 1;
      for 3-channel ``'eh'`` systems ``(n_e, n_h_inter, n_h_intra)``, pairs
      ``((0,), (1, 2))``; for 6-channel ``'eh'`` systems, pairs ``(0, 1)``
      against ``(2, 3, 4, 5)`` (if ``full_det``) or ``((0,), (2, 4))`` and
      ``((1,), (3, 5))`` (if not ``full_det``).
    agp_blocks: Optional explicit pairing block tuple
      ``((group_a, group_b), ...)`` overriding ``agp_pairing`` when provided.

  Returns:
    Tuple of ``(active_a, active_b)`` channel-index tuples with empty channels
    and completely empty blocks pruned.
  """
  if agp_pairing not in ('interlayer', 'intralayer', 'eh'):
    raise ValueError(
        f"Unsupported agp_pairing={agp_pairing!r}; expected 'interlayer', "
        "'intralayer', or 'eh'."
    )
  if any(s < 0 for s in nspins):
    raise ValueError(f'Particle counts in nspins must be non-negative: {nspins}')
  if sum(nspins) == 0:
    raise ValueError('No electrons present!')

  n_ch = len(nspins)
  if agp_blocks is not None:
    if not isinstance(agp_blocks, Sequence) or isinstance(
        agp_blocks, (str, bytes)
    ):
      raise ValueError(
          'agp_blocks must be a sequence of (channels_a, channels_b) pairs, '
          f'got {type(agp_blocks).__name__}.'
      )
    seen_channels: set[int] = set()
    validated_blocks = []
    for block_idx, block in enumerate(agp_blocks):
      if (
          not isinstance(block, Sequence)
          or isinstance(block, (str, bytes))
          or len(block) != 2
      ):
        raise ValueError(
            f'agp_blocks[{block_idx}] must be a 2-tuple '
            f'(channels_a, channels_b), got {block!r}.'
        )
      parsed_sides = []
      for side_idx, group in enumerate(block):
        if not isinstance(group, Sequence) or isinstance(group, (str, bytes)):
          raise ValueError(
              f'agp_blocks[{block_idx}][{side_idx}] must be a sequence of '
              f'channel indices, got {group!r}.'
          )
        parsed_group = []
        for c in group:
          if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
            raise ValueError(
                f'Channel index in agp_blocks[{block_idx}][{side_idx}] must '
                f'be an int, got {c!r}.'
            )
          c_int = int(c)
          if c_int < 0 or c_int >= n_ch:
            raise ValueError(
                f'Channel index {c_int} in agp_blocks is out of range '
                f'[0, {n_ch}) for nspins={nspins}.'
            )
          if c_int in seen_channels:
            raise ValueError(
                f'Channel index {c_int} appears more than once in agp_blocks='
                f'{agp_blocks!r}.'
            )
          seen_channels.add(c_int)
          parsed_group.append(c_int)
        parsed_sides.append(tuple(parsed_group))
      validated_blocks.append((parsed_sides[0], parsed_sides[1]))
    raw_blocks: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]] = tuple(
        validated_blocks
    )
  elif agp_pairing == 'eh':
    if n_ch == 2:
      raw_blocks = (((0,), (1,)),)
    elif n_ch == 3:
      raw_blocks = (((0,), (1, 2)),)
    elif n_ch == 4:
      raw_blocks = (
          (((0, 1), (2, 3)),) if full_det else (((0,), (2,)), ((1,), (3,)))
      )
    elif n_ch == 6:
      raw_blocks = (
          (((0, 1), (2, 3, 4, 5)),)
          if full_det
          else (((0,), (2, 4)), ((1,), (3, 5)))
      )
    else:
      raise ValueError(
          "agp_pairing='eh' requires 2, 3, 4, or 6 fermion channels "
          '(e.g. (N_e, N_h), (N_e, N_h_inter, N_h_intra), '
          '(N_e_up, N_e_dn, N_h_up, N_h_dn), or '
          '(N_e_up, N_e_dn, N_h_inter_up, N_h_inter_dn, '
          'N_h_intra_up, N_h_intra_dn)), '
          f'got {nspins}.'
      )
  elif n_ch == 2:
    raw_blocks = (((0,), (1,)),)
  elif agp_pairing == 'interlayer':
    if n_ch != 4:
      raise ValueError(
          "agp_pairing='interlayer' requires 2 or 4 fermion channels "
          f'(e.g. (N_e, N_h) or (N_e_up, N_e_dn, N_h_up, N_h_dn)), got {nspins}.'
      )
    if full_det:
      raw_blocks = (((0, 1), (2, 3)),)
    else:
      raw_blocks = (((0,), (2,)), ((1,), (3,)))
  else:  # agp_pairing == 'intralayer'
    if n_ch < 2 or n_ch % 2 != 0:
      raise ValueError(
          "agp_pairing='intralayer' requires an even number (>= 2) of fermion "
          f'channels, got {nspins}.'
      )
    raw_blocks = tuple(((2 * m,), (2 * m + 1,)) for m in range(n_ch // 2))

  blocks = []
  for group_a, group_b in raw_blocks:
    active_a = tuple(c for c in group_a if nspins[c] > 0)
    active_b = tuple(c for c in group_b if nspins[c] > 0)
    if active_a or active_b:
      blocks.append((active_a, active_b))

  if agp_blocks is not None:
    covered = {c for a, b in blocks for c in (*a, *b)}
    missing = [c for c, s in enumerate(nspins) if s > 0 and c not in covered]
    if missing:
      raise ValueError(
          f'agp_blocks omits populated fermion channels {missing} '
          f'for nspins={nspins}.'
      )
  return tuple(blocks)


_AGP_RESIDUAL_ALLOWED_KEYS = frozenset({
    'pair_gaussians',
    'init_amp',
    'offdiag_spin_amp',
    'neural_init_scale',
    'trainable_amp',
    'trainable_widths',
    'amp_spread',
})


def _to_plain_mapping(obj: Any, name: str) -> Mapping[Any, Any]:
  """Converts a Mapping or ConfigDict-like object to a plain Mapping."""
  if hasattr(obj, 'to_dict') and callable(obj.to_dict):
    obj = obj.to_dict()
  if not isinstance(obj, Mapping):
    raise ValueError(f'{name} must be a mapping, got {type(obj).__name__}.')
  return obj


def _parse_finite_float(
    val: Any, name: str, *, non_negative: bool = False
) -> float:
  if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
    raise ValueError(f'{name} must be a finite float, got {val!r}.')
  fval = float(val)
  if not np.isfinite(fval):
    raise ValueError(f'{name} must be finite, got {val!r}.')
  if non_negative and fval < 0.0:
    raise ValueError(f'{name} must be non-negative, got {val!r}.')
  return fval


def _parse_bool(val: Any, name: str) -> bool:
  if not isinstance(val, (bool, np.bool_)):
    raise ValueError(f'{name} must be a bool, got {val!r}.')
  return bool(val)


def _parse_gaussian_mixture(
    entry: Any, key_label: Any
) -> dict[str, np.ndarray]:
  """Validates a single Gaussian-mixture spec containing ``weights`` and ``inv_2sigma2``."""
  entry_map = _to_plain_mapping(
      entry, f"agp_geminal_residual['pair_gaussians'][{key_label!r}]"
  )
  if 'weights' not in entry_map or 'inv_2sigma2' not in entry_map:
    raise ValueError(
        f"agp_geminal_residual['pair_gaussians'][{key_label!r}] must contain "
        "keys 'weights' and 'inv_2sigma2', got "
        f'{sorted(entry_map.keys())}.'
    )
  weights = np.asarray(entry_map['weights'], dtype=np.float64)
  inv_2sigma2 = np.asarray(entry_map['inv_2sigma2'], dtype=np.float64)
  if weights.ndim != 1 or weights.size == 0:
    raise ValueError(
        f"Gaussian 'weights' for {key_label!r} must be a non-empty 1D "
        f'sequence, got shape {weights.shape}.'
    )
  if inv_2sigma2.shape != weights.shape:
    raise ValueError(
        f"Gaussian 'inv_2sigma2' shape {inv_2sigma2.shape} must match "
        f"'weights' shape {weights.shape} for {key_label!r}."
    )
  if not np.all(np.isfinite(weights)):
    raise ValueError(f"Gaussian 'weights' for {key_label!r} must be finite.")
  if not np.all(np.isfinite(inv_2sigma2)) or np.any(inv_2sigma2 <= 0.0):
    raise ValueError(
        f"Gaussian 'inv_2sigma2' for {key_label!r} must be finite and "
        'strictly positive (in Bohr^-2).'
    )
  return {'weights': weights, 'inv_2sigma2': inv_2sigma2}


def _compute_residual_init_amp(
    c_a: int,
    c_b: int,
    *,
    nspins: Sequence[int],
    agp_pairing: str,
    num_dets_total: int,
    init_amp: float,
    offdiag_spin_amp: float,
    amp_spread: float,
) -> np.ndarray:
  """Computes deterministic per-determinant initial residual amplitudes."""
  if num_dets_total == 1:
    offsets = np.zeros((1,), dtype=np.float64)
  else:
    offsets = np.linspace(-1.0, 1.0, num_dets_total, dtype=np.float64)

  is_cross_spin = (
      agp_pairing != 'intralayer'
      and len(nspins) in (4, 6)
      and (c_a % 2 != c_b % 2)
  )
  if not is_cross_spin:
    return init_amp * (1.0 + amp_spread * offsets)

  # Cross-spin pairs in 4-ch/6-ch dense AGP:
  # Use the exact same per-determinant magnitude envelope as spin-matched
  # sub-blocks, with opposite signs on (up, dn) [e.g. (0, 3), (0, 5)] vs
  # (dn, up) [e.g. (1, 2), (1, 4)]. At offdiag_spin_amp == init_amp (default
  # 1.0), the 2x2 biexciton determinant equals
  #   A_k^2 (phi_11 phi_22 + phi_12 phi_21),
  # which is an exact spatial singlet (zero electron/hole exchange-odd weight
  # when neural_init_scale == 0) and strictly nodeless at opposite-spin
  # coincidence, while the (1, 1, 1, 0) trion determinant has balanced
  # +A_k phi(r_{e,up}-r_h) u_dn + A_k phi(r_{e,dn}-r_h) u_up structure.
  pair_sign = 1.0 if (c_a % 2 == 0) else -1.0
  return pair_sign * offdiag_spin_amp * (1.0 + amp_spread * offsets)


def _parse_agp_geminal_residual(
    agp_geminal_residual: Mapping[str, Any],
    *,
    nspins: Sequence[int],
    blocks: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...],
    agp_pairing: str,
    num_dets_total: int,
) -> dict[str, Any]:
  """Validates and resolves ``agp_geminal_residual`` for active geminal pairs."""
  cfg = _to_plain_mapping(agp_geminal_residual, 'agp_geminal_residual')
  unknown_keys = set(cfg.keys()) - _AGP_RESIDUAL_ALLOWED_KEYS
  if unknown_keys:
    raise ValueError(
        f'Unknown keys in agp_geminal_residual: {sorted(unknown_keys)}; '
        f'expected subset of {sorted(_AGP_RESIDUAL_ALLOWED_KEYS)}.'
    )
  if 'pair_gaussians' not in cfg:
    raise ValueError("agp_geminal_residual must include 'pair_gaussians'.")

  pair_gaussians_raw = _to_plain_mapping(
      cfg['pair_gaussians'], "agp_geminal_residual['pair_gaussians']"
  )
  parsed_gaussians = {
      k: _parse_gaussian_mixture(v, k) for k, v in pair_gaussians_raw.items()
  }

  init_amp = _parse_finite_float(
      cfg.get('init_amp', 1.0), "agp_geminal_residual['init_amp']"
  )
  offdiag_spin_amp = _parse_finite_float(
      cfg.get('offdiag_spin_amp', 1.0),
      "agp_geminal_residual['offdiag_spin_amp']",
  )
  neural_init_scale = _parse_finite_float(
      cfg.get('neural_init_scale', 0.05),
      "agp_geminal_residual['neural_init_scale']",
      non_negative=True,
  )
  trainable_amp = _parse_bool(
      cfg.get('trainable_amp', True), "agp_geminal_residual['trainable_amp']"
  )
  trainable_widths = _parse_bool(
      cfg.get('trainable_widths', False),
      "agp_geminal_residual['trainable_widths']",
  )
  amp_spread = _parse_finite_float(
      cfg.get('amp_spread', 0.05),
      "agp_geminal_residual['amp_spread']",
      non_negative=True,
  )

  pairs: dict[Tuple[int, int], dict[str, np.ndarray]] = {}
  for active_a, active_b in blocks:
    if not active_a or not active_b:
      continue
    for c_a in active_a:
      for c_b in active_b:
        tuple_key = (c_a, c_b)
        str_key = f'{c_a}_{c_b}'
        has_tuple = tuple_key in parsed_gaussians
        has_str = str_key in parsed_gaussians
        if has_tuple and has_str:
          raise ValueError(
              "agp_geminal_residual['pair_gaussians'] contains duplicate keys "
              f'{tuple_key!r} and {str_key!r}.'
          )
        if has_tuple:
          g_spec = parsed_gaussians[tuple_key]
        elif has_str:
          g_spec = parsed_gaussians[str_key]
        elif 'default' in parsed_gaussians:
          g_spec = parsed_gaussians['default']
        else:
          raise ValueError(
              "agp_geminal_residual['pair_gaussians'] has no entry for active "
              f'geminal pair {tuple_key!r} (tried {tuple_key!r}, {str_key!r}, '
              "and 'default')."
          )
        pairs[tuple_key] = {
            'weights': g_spec['weights'],
            'inv_2sigma2': g_spec['inv_2sigma2'],
            'init_amp': _compute_residual_init_amp(
                c_a,
                c_b,
                nspins=nspins,
                agp_pairing=agp_pairing,
                num_dets_total=num_dets_total,
                init_amp=init_amp,
                offdiag_spin_amp=offdiag_spin_amp,
                amp_spread=amp_spread,
            ),
        }

  return {
      'pairs': pairs,
      'init_amp': init_amp,
      'offdiag_spin_amp': offdiag_spin_amp,
      'neural_init_scale': neural_init_scale,
      'trainable_amp': trainable_amp,
      'trainable_widths': trainable_widths,
      'amp_spread': amp_spread,
  }


def agp_checkpoint_layout(
    nspins: Sequence[int],
    options: BaseNetworkOptions,
) -> Optional[dict[str, Any]]:
  """Returns canonical JSON-serializable AGP layout metadata for checkpoints.

  Returns ``None`` when ``options`` is not an AGP ``FermiNetOptions`` instance
  (or ``options.agp`` is False), so Slater checkpoints remain unchanged.
  Both ``train.py`` and standalone evaluation scripts can pass the returned
  dict as ``expected_agp_layout`` to ``checkpoint.restore()`` to verify that a
  checkpoint matches ``hidden_dims``, pairing mode, 2e symmetry, Jastrow, etc.
  """
  if not isinstance(options, FermiNetOptions) or not options.agp:
    return None
  layout: dict[str, Any] = {
      'nspins': [int(n) for n in nspins],
      'hidden_dims': [[int(d1), int(d2)] for d1, d2 in options.hidden_dims],
      'agp_pairing': str(options.agp_pairing),
      'full_det': bool(options.full_det),
      'agp_use_two_electron_stream': bool(options.agp_use_two_electron_stream),
      'agp_two_electron_symmetric': bool(options.agp_two_electron_symmetric),
      'complex_output': bool(options.complex_output),
      'bias_orbitals': bool(options.bias_orbitals),
      'determinants': int(options.determinants),
      'states': int(options.states),
      'separate_spin_channels': bool(options.separate_spin_channels),
      'use_last_layer': bool(options.use_last_layer),
      'jastrow': options.jastrow.name,
  }
  if options.agp_blocks is not None or options.agp_geminal_residual is not None:
    resolved = _resolve_agp_blocks(
        nspins, options.full_det, options.agp_pairing, options.agp_blocks
    )
    if options.agp_blocks is not None:
      layout['agp_blocks'] = [
          [[int(c) for c in a], [int(c) for c in b]] for a, b in resolved
      ]
    if options.agp_geminal_residual is not None:
      res_spec = _parse_agp_geminal_residual(
          options.agp_geminal_residual,
          nspins=nspins,
          blocks=resolved,
          agp_pairing=options.agp_pairing,
          num_dets_total=options.determinants * max(options.states, 1),
      )
      layout['agp_geminal_residual'] = {
          'pair_gaussians': {
              f'{c_a}_{c_b}': {
                  'weights': [float(w) for w in entry['weights']],
                  'inv_2sigma2': [float(g) for g in entry['inv_2sigma2']],
              }
              for (c_a, c_b), entry in sorted(res_spec['pairs'].items())
          },
          'init_amp': float(res_spec['init_amp']),
          'offdiag_spin_amp': float(res_spec['offdiag_spin_amp']),
          'neural_init_scale': float(res_spec['neural_init_scale']),
          'trainable_amp': bool(res_spec['trainable_amp']),
          'trainable_widths': bool(res_spec['trainable_widths']),
          'amp_spread': float(res_spec['amp_spread']),
      }
  spatial_exch = _normalize_spatial_exchange_mode(
      options.spatial_exchange_symmetrize
  )
  if spatial_exch is not None:
    layout['spatial_exchange_symmetrize'] = spatial_exch
  return layout


def make_agp_orbitals(
    nspins: Sequence[int],
    charges: jnp.ndarray,
    options: FermiNetOptions,
    equivariant_layers: Tuple[Any, Any],
):
  """Returns init, apply pair for AGP / AGPs FermiNet geminal determinants.

  Implements the Antisymmetric Geminal Power singlet (AGPs) FermiNet ansatz of
  Wan Tong Lou et al., Phys. Rev. X 14, 021030 (2024) [arXiv:2305.06989] and
  its imbalanced generalization [arXiv:2604.24883], extended to 2-channel
  ``(N_e, N_h)`` and 4-channel ``(N_e_up, N_e_dn, N_h_up, N_h_dn)`` moire
  bilayers (as well as intra-layer spin-singlet pairing):

    phi^k_{ab}(r^a_i, r^b_j) = [
        w^k_{1,ab} . (h^{L,a}_i * h^{L,b}_j)
        + w^k_{2,ab} . (h^{L,ab}_{ij} * h^{L,ba}_{ji})   # optional 2e stream
        + g^k_{ab}                                        # optional bias
    ] * chi^{k,a}(r^a_i) * chi^{k,b}(r^b_j)

  When a pairing block has unequal populations ``N_A != N_B``, the
  ``|N_A - N_B|`` excess particles are placed into standard FermiNet
  single-particle orbitals padding the ``max(N_A, N_B) x max(N_A, N_B)``
  determinant matrix, preserving exact intra-channel fermionic antisymmetry
  and composite-pair bosonic exchange symmetry. When using PBC multiwave
  envelopes, keep ``distinct_kpoints_init=False`` (default) so determinants
  ``k >= 1`` are not exponentially suppressed at initialization.

  Args:
    nspins: Particle counts per fermion channel.
    charges: (natom,) array of atomic nuclear charges.
    options: FermiNetOptions with ``agp=True``.
    equivariant_layers: Tuple of ``(init, apply)`` functions from
      ``make_fermi_net_layers(..., return_two_electron=...)``.

  Returns:
    ``(init, apply)`` pair compatible with ``network_blocks.logdet_matmul``.
  """
  equivariant_layers_init, equivariant_layers_apply = equivariant_layers
  blocks = _resolve_agp_blocks(
      nspins, options.full_det, options.agp_pairing, options.agp_blocks
  )
  has_any_geminal = any(bool(a) and bool(b) for a, b in blocks)
  use_two_electron_stream = (
      options.agp_use_two_electron_stream and has_any_geminal
  )

  active_channel_indices = [c for c, spin in enumerate(nspins) if spin > 0]
  active_spin_channels = [nspins[c] for c in active_channel_indices]
  active_spin_partitions = network_blocks.array_partitions(active_spin_channels)

  # Slice boundaries into the full N-particle axis for extracting h_two blocks.
  channel_starts = [0] + list(network_blocks.array_partitions(nspins))
  channel_slices = [
      slice(channel_starts[c], channel_starts[c] + nspins[c])
      for c in range(len(nspins))
  ]

  num_states = max(options.states, 1)
  num_dets_total = options.determinants * num_states
  complex_mult = 2 if options.complex_output else 1

  residual_spec: Optional[dict[str, Any]] = None
  inv_lattice_t_np: Optional[np.ndarray] = None
  lattice_metric_np: Optional[np.ndarray] = None
  if options.agp_geminal_residual is not None:
    residual_spec = _parse_agp_geminal_residual(
        options.agp_geminal_residual,
        nspins=nspins,
        blocks=blocks,
        agp_pairing=options.agp_pairing,
        num_dets_total=num_dets_total,
    )
    if options.lattice is not None:
      lattice_np = np.asarray(options.lattice, dtype=np.float64)
      if lattice_np.shape != (options.ndim, options.ndim):
        raise ValueError(
            f'Expected lattice of shape ({options.ndim}, {options.ndim}), '
            f'got {lattice_np.shape}.'
        )
      inv_lattice_t_np = np.linalg.inv(lattice_np).T
      lattice_metric_np = lattice_np.T @ lattice_np

  # Precompute per-block dimensions and per-active-channel envelope sizes.
  block_specs = []
  env_dims_by_channel = {}
  total_det_dim = 0
  for active_a, active_b in blocks:
    n_a = sum(nspins[c] for c in active_a)
    n_b = sum(nspins[c] for c in active_b)
    has_geminal = n_a > 0 and n_b > 0
    u_a = max(n_a - n_b, 0)
    u_b = max(n_b - n_a, 0)
    total_det_dim += max(n_a, n_b)
    gem_env_count = num_dets_total if has_geminal else 0
    for c in active_a:
      assert c not in env_dims_by_channel
      env_dims_by_channel[c] = gem_env_count + u_a * num_dets_total
    for c in active_b:
      assert c not in env_dims_by_channel
      env_dims_by_channel[c] = gem_env_count + u_b * num_dets_total
    block_specs.append({
        'active_a': active_a,
        'active_b': active_b,
        'has_geminal': has_geminal,
        'u_a': u_a,
        'u_b': u_b,
    })

  env_output_dims = [env_dims_by_channel[c] for c in active_channel_indices]

  # Optional Jastrow factor.
  jastrow_init, jastrow_apply = jastrows.get_jastrow(
      options.jastrow,
      options.lattice,
      options.ndim,
      _resolve_jastrow_kwargs_for_options(options),
  )

  def _validate_agp_params(params: Any) -> None:
    """Validates static AGP parameter structure at JAX trace time.

    Prevents silent truncation by ``zip`` or loop bounds (e.g., hidden-layer
    count mismatch, dense vs block-diagonal AGP, 1e vs 1e+2e, Jastrow
    presence, Slater vs AGP, or changed determinants/imbalance/bias),
    including in standalone evaluation scripts calling ``network.apply``.
    """
    if not isinstance(params, Mapping) or 'agp' not in params:
      raise ValueError(
          'Missing AGP parameters in params tree; expected an AGP checkpoint '
          '(cfg.network.ferminet.agp=True).'
      )
    if ('jastrow' in params) != (jastrow_init is not None):
      raise ValueError(
          'AGP Jastrow parameter mismatch: '
          f"checkpoint has 'jastrow'={('jastrow' in params)}, "
          f'network expects {jastrow_init is not None} ({options.jastrow.name}).'
      )

    # Validate backbone layer count, widths, and two-electron stream keys so
    # restoring a 4-layer checkpoint into a 3-layer network cannot silently
    # drop the final hidden layer.
    layers_params = params.get('layers')
    streams = (
        layers_params.get('streams')
        if isinstance(layers_params, Mapping)
        else None
    )
    expected_streams = len(options.hidden_dims) + (
        1 if options.use_last_layer else 0
    )
    if (
        not isinstance(streams, Sequence)
        or isinstance(streams, (str, bytes))
        or len(streams) != expected_streams
    ):
      got_streams = (
          len(streams)
          if isinstance(streams, Sequence)
          and not isinstance(streams, (str, bytes))
          else type(streams).__name__
      )
      raise ValueError(
          f'AGP layer stream count mismatch: expected {expected_streams} '
          f'(hidden_dims={options.hidden_dims}, '
          f'use_last_layer={options.use_last_layer}), got {got_streams}.'
      )
    for i, (dims_one_out, dims_two_out) in enumerate(options.hidden_dims):
      stream_i = streams[i]
      if (
          not isinstance(stream_i, Mapping)
          or 'single' not in stream_i
          or stream_i['single']['w'].shape[-1] != dims_one_out
      ):
        raise ValueError(
            f'AGP hidden layer {i} one-electron stream layout mismatch '
            f'(expected width {dims_one_out}).'
        )
      is_last_hidden = i == len(options.hidden_dims) - 1
      if not is_last_hidden or options.use_last_layer:
        if 'double_antiparallel' in stream_i or 'double' not in stream_i:
          raise ValueError(
              f'AGP hidden layer {i} two-electron stream key mismatch.'
          )
        dbl = stream_i['double']
        if options.separate_spin_channels:
          if (
              not isinstance(dbl, Sequence)
              or isinstance(dbl, (str, bytes))
              or len(dbl) != 2
              or any(d['w'].shape[-1] != dims_two_out for d in dbl)
          ):
            raise ValueError(
                f'AGP hidden layer {i} separate-spin two-electron stream '
                f'layout mismatch (expected 2 channels of width {dims_two_out}).'
            )
        elif not isinstance(dbl, Mapping) or dbl['w'].shape[-1] != dims_two_out:
          raise ValueError(
              f'AGP hidden layer {i} two-electron stream layout mismatch '
              f'(expected width {dims_two_out}).'
          )
      elif use_two_electron_stream:
        if options.separate_spin_channels:
          if (
              'double' in stream_i
              or 'double_antiparallel' not in stream_i
              or stream_i['double_antiparallel']['w'].shape[-1] != dims_two_out
          ):
            raise ValueError(
                f'AGP final hidden layer {i} separate-spin two-electron '
                f'stream layout mismatch (expected double_antiparallel width '
                f'{dims_two_out}).'
            )
        else:
          dbl = stream_i.get('double')
          if (
              'double_antiparallel' in stream_i
              or not isinstance(dbl, Mapping)
              or dbl['w'].shape[-1] != dims_two_out
          ):
            raise ValueError(
                f'AGP final hidden layer {i} two-electron stream layout '
                f'mismatch (expected width {dims_two_out}).'
            )
      else:
        if 'double' in stream_i or 'double_antiparallel' in stream_i:
          raise ValueError(
              f'AGP final hidden layer {i} contains unexpected two-electron '
              'stream parameters (check agp_use_two_electron_stream and '
              'use_last_layer).'
          )

    saved_blocks = params['agp']
    if (
        not isinstance(saved_blocks, Sequence)
        or isinstance(saved_blocks, (str, bytes))
        or len(saved_blocks) != len(block_specs)
    ):
      got = (
          len(saved_blocks)
          if isinstance(saved_blocks, Sequence)
          and not isinstance(saved_blocks, (str, bytes))
          else type(saved_blocks).__name__
      )
      raise ValueError(
          f'AGP block count mismatch: expected {len(block_specs)}, got {got}. '
          'Check full_det, agp_pairing, and particle counts.'
      )

    if options.envelope.apply_type == envelopes.EnvelopeType.PRE_DETERMINANT:
      saved_env = params.get('envelope')
      if (
          not isinstance(saved_env, Sequence)
          or isinstance(saved_env, (str, bytes))
          or len(saved_env) != len(active_channel_indices)
      ):
        raise ValueError(
            'AGP envelope layout mismatch: expected '
            f'{len(active_channel_indices)} channel blocks.'
        )

    expected_gem_out = num_dets_total * complex_mult
    expected_pair_keys = {'one'}
    if use_two_electron_stream:
      expected_pair_keys.add('two')
    if residual_spec is not None:
      if residual_spec['trainable_amp']:
        expected_pair_keys.add('res_amp')
      if residual_spec['trainable_widths']:
        expected_pair_keys.add('res_log_scale')

    for spec, block in zip(block_specs, saved_blocks, strict=True):
      if not isinstance(block, Mapping):
        raise ValueError('Each AGP block entry in params["agp"] must be a mapping.')
      na = len(spec['active_a'])
      nb = len(spec['active_b'])
      expected_pairs = na * nb if spec['has_geminal'] else 0
      pairs = block.get('geminal', ())
      if (
          not isinstance(pairs, Sequence)
          or isinstance(pairs, (str, bytes))
          or len(pairs) != expected_pairs
      ):
        raise ValueError(
            f'AGP geminal layout mismatch: expected {expected_pairs} pair '
            f'blocks, got {len(pairs) if isinstance(pairs, Sequence) else pairs}.'
        )
      for pair in pairs:
        if (
            not isinstance(pair, Mapping)
            or 'one' not in pair
            or ('two' in pair) != use_two_electron_stream
            or ('b' in pair['one']) != options.bias_orbitals
            or pair['one']['w'].shape[-1] != expected_gem_out
        ):
          raise ValueError(
              'AGP geminal parameter layout does not match the network '
              '(check agp_use_two_electron_stream, determinants, '
              'complex_output, and bias_orbitals).'
          )
        if use_two_electron_stream and (
            'b' in pair['two']
            or pair['two']['w'].shape[-1] != expected_gem_out
        ):
          raise ValueError(
              'AGP two-electron geminal parameter layout does not match the '
              'network.'
          )
        if set(pair.keys()) != expected_pair_keys:
          raise ValueError(
              'AGP geminal parameter layout mismatch: expected keys '
              f'{sorted(expected_pair_keys)}, got {sorted(pair.keys())} '
              '(check agp_geminal_residual settings).'
          )
        if residual_spec is not None:
          if (
              residual_spec['trainable_amp']
              and jnp.shape(pair['res_amp']) != (expected_gem_out,)
          ):
            raise ValueError(
                'AGP geminal parameter layout mismatch: expected res_amp '
                f'shape {(expected_gem_out,)}, got '
                f"{jnp.shape(pair['res_amp'])}."
            )
          if (
              residual_spec['trainable_widths']
              and jnp.shape(pair['res_log_scale']) != (1,)
          ):
            raise ValueError(
                'AGP geminal parameter layout mismatch: expected res_log_scale '
                f"shape (1,), got {jnp.shape(pair['res_log_scale'])}."
            )
      for name, count, excess in (
          ('unpaired_a', na, spec['u_a']),
          ('unpaired_b', nb, spec['u_b']),
      ):
        expected_unp = count if excess > 0 else 0
        orbitals = block.get(name, ())
        if (
            not isinstance(orbitals, Sequence)
            or isinstance(orbitals, (str, bytes))
            or len(orbitals) != expected_unp
        ):
          raise ValueError(
              f'AGP {name} layout mismatch: expected {expected_unp} channel '
              f'blocks, got '
              f'{len(orbitals) if isinstance(orbitals, Sequence) else orbitals}.'
          )
        expected_unp_out = excess * num_dets_total * complex_mult
        for orb in orbitals:
          if (
              not isinstance(orb, Mapping)
              or 'w' not in orb
              or ('b' in orb) != options.bias_orbitals
              or orb['w'].shape[-1] != expected_unp_out
          ):
            raise ValueError(
                f'AGP {name} parameter layout does not match the network.'
            )

  def init(key: chex.PRNGKey) -> ParamTree:
    """Initializes parameters for the AGP FermiNet ansatz."""
    key, subkey = jax.random.split(key)
    params = {}
    layer_dims, params['layers'] = equivariant_layers_init(subkey)
    if use_two_electron_stream:
      dims_one_in, dims_two_in = layer_dims
    else:
      dims_one_in = layer_dims
      dims_two_in = 0

    natom = charges.shape[0]
    if options.envelope.apply_type == envelopes.EnvelopeType.PRE_ORBITAL:
      output_dims = dims_one_in
    elif options.envelope.apply_type == envelopes.EnvelopeType.PRE_DETERMINANT:
      output_dims = env_output_dims
    else:
      raise ValueError('Unknown envelope type')
    params['envelope'] = options.envelope.init(
        natom=natom, output_dims=output_dims, ndim=options.ndim
    )

    if jastrow_init is not None:
      params['jastrow'] = jastrow_init()

    agp_blocks_params = []
    for spec in block_specs:
      b_params: dict[str, Any] = {}
      if spec['has_geminal']:
        geminal_params = []
        for c_a in spec['active_a']:
          for c_b in spec['active_b']:
            pair_params = {}
            key, subkey = jax.random.split(key)
            pair_params['one'] = network_blocks.init_linear_layer(
                subkey,
                in_dim=dims_one_in,
                out_dim=num_dets_total * complex_mult,
                include_bias=options.bias_orbitals,
            )
            if use_two_electron_stream:
              key, subkey = jax.random.split(key)
              pair_params['two'] = network_blocks.init_linear_layer(
                  subkey,
                  in_dim=dims_two_in,
                  out_dim=num_dets_total * complex_mult,
                  include_bias=False,
              )
            if residual_spec is not None:
              scale = residual_spec['neural_init_scale']
              w_dtype = pair_params['one']['w'].dtype
              scale_arr = jnp.asarray(scale, dtype=w_dtype)
              pair_params['one']['w'] = pair_params['one']['w'] * scale_arr
              if 'b' in pair_params['one']:
                pair_params['one']['b'] = pair_params['one']['b'] * scale_arr
              if use_two_electron_stream:
                pair_params['two']['w'] = pair_params['two']['w'] * scale_arr
              if residual_spec['trainable_amp']:
                amp_re = jnp.asarray(
                    residual_spec['pairs'][(c_a, c_b)]['init_amp'],
                    dtype=w_dtype,
                )
                if options.complex_output:
                  res_amp_init = jnp.zeros(
                      (num_dets_total * 2,), dtype=w_dtype
                  ).at[::2].set(amp_re)
                else:
                  res_amp_init = amp_re
                pair_params['res_amp'] = res_amp_init
              if residual_spec['trainable_widths']:
                pair_params['res_log_scale'] = jnp.zeros((1,), dtype=w_dtype)
            geminal_params.append(pair_params)
        b_params['geminal'] = geminal_params

      if spec['u_a'] > 0:
        unpaired_a = []
        for _ in spec['active_a']:
          key, subkey = jax.random.split(key)
          unpaired_a.append(
              network_blocks.init_linear_layer(
                  subkey,
                  in_dim=dims_one_in,
                  out_dim=spec['u_a'] * num_dets_total * complex_mult,
                  include_bias=options.bias_orbitals,
              )
          )
        b_params['unpaired_a'] = unpaired_a

      if spec['u_b'] > 0:
        unpaired_b = []
        for _ in spec['active_b']:
          key, subkey = jax.random.split(key)
          unpaired_b.append(
              network_blocks.init_linear_layer(
                  subkey,
                  in_dim=dims_one_in,
                  out_dim=spec['u_b'] * num_dets_total * complex_mult,
                  include_bias=options.bias_orbitals,
              )
          )
        b_params['unpaired_b'] = unpaired_b

      agp_blocks_params.append(b_params)

    params['agp'] = agp_blocks_params
    return params

  def apply(
      params,
      pos: jnp.ndarray,
      spins: jnp.ndarray,
      atoms: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> Sequence[jnp.ndarray]:
    """Evaluates AGP determinant matrices of shape (K, M_block, M_block)."""
    _validate_agp_params(params)
    ae, ee, r_ae, r_ee = construct_input_features(pos, atoms, ndim=options.ndim)
    layer_out = equivariant_layers_apply(
        params['layers'],
        ae=ae,
        r_ae=r_ae,
        ee=ee,
        r_ee=r_ee,
        spins=spins,
        charges=charges,
    )
    if use_two_electron_stream:
      h_to_orbitals, h_two_full = layer_out
    else:
      h_to_orbitals = layer_out
      h_two_full = None

    if options.envelope.apply_type == envelopes.EnvelopeType.PRE_ORBITAL:
      envelope_factor = options.envelope.apply(
          ae=ae, r_ae=r_ae, r_ee=r_ee, **params['envelope']
      )
      h_to_orbitals = envelope_factor * h_to_orbitals

    h_one_all = jnp.split(
        h_to_orbitals, network_blocks.array_partitions(nspins), axis=0
    )

    # Evaluate PRE_DETERMINANT envelopes once per active fermion channel.
    env_by_channel: dict[int, Optional[jnp.ndarray]] = {}
    if options.envelope.apply_type == envelopes.EnvelopeType.PRE_DETERMINANT:
      ae_channels = jnp.split(ae, active_spin_partitions, axis=0)
      r_ae_channels = jnp.split(r_ae, active_spin_partitions, axis=0)
      r_ee_channels = jnp.split(r_ee, active_spin_partitions, axis=0)
      for idx, c in enumerate(active_channel_indices):
        env_c = options.envelope.apply(
            ae=ae_channels[idx],
            r_ae=r_ae_channels[idx],
            r_ee=r_ee_channels[idx],
            **params['envelope'][idx],
        )
        # make_null_envelope returns shape (1,); treat as identity without slicing.
        if env_c.ndim == 1 and env_c.shape[0] == 1:
          env_by_channel[c] = None
        else:
          env_by_channel[c] = env_c

    def _slice_env(
        c: int, start: int, end: int
    ) -> Optional[jnp.ndarray]:
      env_c = env_by_channel.get(c, None)
      if env_c is None:
        return None
      return env_c[:, start:end]

    def _pair_r_sq(ee_ab: jnp.ndarray) -> jnp.ndarray:
      if inv_lattice_t_np is not None:
        assert lattice_metric_np is not None
        inv_lt = jnp.asarray(inv_lattice_t_np, dtype=ee_ab.dtype)
        metric = jnp.asarray(lattice_metric_np, dtype=ee_ab.dtype)
        two_pi = jnp.asarray(2.0 * np.pi, dtype=ee_ab.dtype)
        inv_4pi2 = jnp.asarray(1.0 / (4.0 * np.pi**2), dtype=ee_ab.dtype)
        s = ee_ab @ inv_lt
        phase = two_pi * s
        a = 1.0 - jnp.cos(phase)
        b = jnp.sin(phase)
        cos_term = jnp.einsum('...m,mn,...n->...', a, metric, a)
        sin_term = jnp.einsum('...m,mn,...n->...', b, metric, b)
        return inv_4pi2 * (cos_term + sin_term)
      return jnp.sum(ee_ab * ee_ab, axis=-1)

    agp_matrices = []
    for spec, b_params in zip(block_specs, params['agp'], strict=True):
      active_a = spec['active_a']
      active_b = spec['active_b']
      has_geminal = spec['has_geminal']
      u_a = spec['u_a']
      u_b = spec['u_b']
      unp_env_start = num_dets_total if has_geminal else 0

      geminal_block = None
      if has_geminal:
        pair_iter = iter(b_params['geminal'])
        row_blocks = []
        for c_a in active_a:
          h1_a = h_one_all[c_a]  # (n_a, d1)
          env_a_gem = _slice_env(c_a, 0, num_dets_total)
          col_blocks = []
          for c_b in active_b:
            pair_p = next(pair_iter)
            h1_b = h_one_all[c_b]  # (n_b, d1)
            env_b_gem = _slice_env(c_b, 0, num_dets_total)

            # One-electron stream geminal term: w_1 . (h^{L,a}_i * h^{L,b}_j) + g
            h1_prod = h1_a[:, None, :] * h1_b[None, :, :]
            core = network_blocks.linear_layer(h1_prod, **pair_p['one'])

            # Optional two-electron stream geminal term (Lou et al. 2024
            # Eq. (19)): w_2 . (h^{L,ab}_{ij} * h^{L,ba}_{ji}) [or raw h^{L,ab}].
            if use_two_electron_stream:
              assert h_two_full is not None
              h2_ab = h_two_full[channel_slices[c_a], channel_slices[c_b], :]
              if options.agp_two_electron_symmetric:
                h2_ba = jnp.swapaxes(
                    h_two_full[channel_slices[c_b], channel_slices[c_a], :],
                    0,
                    1,
                )
                h2_in = h2_ab * h2_ba
              else:
                h2_in = h2_ab
              core = core + network_blocks.linear_layer(h2_in, **pair_p['two'])

            if options.complex_output:
              core = core[..., ::2] + 1.0j * core[..., 1::2]

            if env_a_gem is not None:
              core = core * env_a_gem[:, None, :]
            if env_b_gem is not None:
              core = core * env_b_gem[None, :, :]

            if residual_spec is not None:
              pair_res = residual_spec['pairs'][(c_a, c_b)]
              r_sq_ab = _pair_r_sq(
                  ee[channel_slices[c_a], channel_slices[c_b], :]
              )
              r_dtype = r_sq_ab.dtype
              weights = jnp.asarray(pair_res['weights'], dtype=r_dtype)
              inv_2sigma2 = jnp.asarray(pair_res['inv_2sigma2'], dtype=r_dtype)
              if residual_spec['trainable_widths']:
                width_scale = jnp.exp(pair_p['res_log_scale'].astype(r_dtype))
              else:
                width_scale = jnp.asarray(1.0, dtype=r_dtype)
              phi_1s_ab = jnp.sum(
                  weights
                  * jnp.exp(
                      -r_sq_ab[..., None] * (inv_2sigma2 * width_scale)
                  ),
                  axis=-1,
              )
              if residual_spec['trainable_amp']:
                res_amp_raw = pair_p['res_amp']
                if options.complex_output:
                  res_amp = res_amp_raw[::2] + 1.0j * res_amp_raw[1::2]
                else:
                  res_amp = res_amp_raw
              else:
                res_amp = jnp.asarray(pair_res['init_amp'], dtype=core.dtype)
              core = core + res_amp[None, None, :] * phi_1s_ab[..., None]

            # (n_a, n_b, K) -> (K, n_a, n_b)
            col_blocks.append(jnp.transpose(core, (2, 0, 1)))
          row_blocks.append(
              col_blocks[0]
              if len(col_blocks) == 1
              else jnp.concatenate(col_blocks, axis=2)
          )
        geminal_block = (
            row_blocks[0]
            if len(row_blocks) == 1
            else jnp.concatenate(row_blocks, axis=1)
        )

      if u_a > 0:
        unp_a_blocks = []
        for c_a, p_unp in zip(active_a, b_params['unpaired_a'], strict=True):
          orb = network_blocks.linear_layer(h_one_all[c_a], **p_unp)
          if options.complex_output:
            orb = orb[..., ::2] + 1.0j * orb[..., 1::2]
          env_a_unp = _slice_env(
              c_a, unp_env_start, unp_env_start + u_a * num_dets_total
          )
          if env_a_unp is not None:
            orb = orb * env_a_unp
          # (n_a, K * u_a) -> (n_a, K, u_a) -> (K, n_a, u_a)
          orb = jnp.reshape(orb, (nspins[c_a], num_dets_total, u_a))
          unp_a_blocks.append(jnp.transpose(orb, (1, 0, 2)))
        unp_a_mat = (
            unp_a_blocks[0]
            if len(unp_a_blocks) == 1
            else jnp.concatenate(unp_a_blocks, axis=1)
        )
        block_mat = (
            unp_a_mat
            if geminal_block is None
            else jnp.concatenate([geminal_block, unp_a_mat], axis=2)
        )
      elif u_b > 0:
        unp_b_blocks = []
        for c_b, p_unp in zip(active_b, b_params['unpaired_b'], strict=True):
          orb = network_blocks.linear_layer(h_one_all[c_b], **p_unp)
          if options.complex_output:
            orb = orb[..., ::2] + 1.0j * orb[..., 1::2]
          env_b_unp = _slice_env(
              c_b, unp_env_start, unp_env_start + u_b * num_dets_total
          )
          if env_b_unp is not None:
            orb = orb * env_b_unp
          # (n_b, K * u_b) -> (n_b, K, u_b) -> (K, u_b, n_b)
          orb = jnp.reshape(orb, (nspins[c_b], num_dets_total, u_b))
          unp_b_blocks.append(jnp.transpose(orb, (1, 2, 0)))
        unp_b_mat = (
            unp_b_blocks[0]
            if len(unp_b_blocks) == 1
            else jnp.concatenate(unp_b_blocks, axis=2)
        )
        block_mat = (
            unp_b_mat
            if geminal_block is None
            else jnp.concatenate([geminal_block, unp_b_mat], axis=1)
        )
      else:
        assert geminal_block is not None
        block_mat = geminal_block

      agp_matrices.append(block_mat)

    # Apply Jastrow factor scaled by total determinant dimension so that
    # prod_b det(c * M_b) = c^{sum_b M_b} prod_b det(M_b) = exp(J) * Psi_AGP.
    if jastrow_apply is not None:
      jastrow = jnp.exp(
          jastrow_apply(ee, params['jastrow'], nspins) / total_det_dim
      )
      agp_matrices = [mat * jastrow for mat in agp_matrices]

    return agp_matrices

  return init, apply


## Excited States  ##


def make_state_matrix(signed_network: FermiNetLike, n: int) -> FermiNetLike:
  """Construct a matrix-output ansatz which gives the Slater matrix of states.

  Let signed_network(params, pos, spins, options) be a function which returns
  psi_1(pos), psi_2(pos), ... psi_n(pos) as a pair of arrays of length n, one
  with values of sign(psi_k), one with values of log(psi_k). Then this function
  returns a new function which computes the matrix psi_i(pos_j), given an array
  of positions (and possibly spins) which has n times as many dimensions as
  expected by signed_network. The output of this new meta-matrix is also given
  as a sign, log pair.

  Args:
    signed_network: A function with the same calling convention as the FermiNet.
    n: the number of excited states, needed to know how to shape the determinant

  Returns:
    A function with two outputs which combines the individual excited states
    into a matrix of wavefunctions, one with the sign and one with the log.
  """

  def state_matrix(params, pos, spins, atoms, charges):
    """Evaluate state_matrix for a given ansatz."""
    # `pos` has shape (n*nelectron*ndim), but can be reshaped as
    # (n, nelectron, ndim), that is, the first dimension indexes which excited
    # state we are considering, the second indexes electrons, and the third
    # indexes spatial dimensions. `spins` has the same ordering of indices,
    # but does not have the spatial dimensions. `atoms` does not have the
    # leading index of number of excited states, as the different states are
    # always evaluated at the same atomic geometry.
    pos_ = jnp.reshape(pos, [n, -1])
    spins_ = jnp.reshape(spins, [n, -1])
    vmap_network = jax.vmap(signed_network, (None, 0, 0, None, None))
    sign_mat, log_mat = vmap_network(params, pos_, spins_, atoms, charges)
    return sign_mat, log_mat

  return state_matrix  # pyrefly: ignore[bad-return]


def make_state_trace(signed_network: FermiNetLike, n: int) -> FermiNetLike:
  """Construct a single-output f'n which gives the trace over the state matrix.

  Returns the sum of the diagonal of the matrix of log|psi| values created by
  make_state_matrix. That means for a set of inputs x_1, ..., x_n, instead of
  returning the full matrix of psi_i(x_j), only return the sum of the diagonal
  sum_i log(psi_i(x_i)), so one state per input. Used for MCMC sampling.

  Args:
    signed_network: A function with the same calling convention as the FermiNet.
    n: the number of excited states, needed to know how to shape the determinant

  Returns:
    A function with a multiple outputs which takes a set of inputs and returns
    one output per input.
  """
  state_matrix = make_state_matrix(signed_network, n)

  def state_trace(params, pos, spins, atoms, charges, **kwargs):
    """Evaluate trace of the state matrix for a given ansatz."""
    _, log_in = state_matrix(
        params, pos, spins, atoms=atoms, charges=charges, **kwargs)

    return jnp.trace(log_in)

  return state_trace  # pyrefly: ignore[bad-return]


def make_total_ansatz(signed_network: FermiNetLike,
                      n: int,
                      complex_output: bool = False) -> FermiNetLike:
  """Construct a single-output ansatz which gives the meta-Slater determinant.

  Let signed_network(params, pos, spins, options) be a function which returns
  psi_1(pos), psi_2(pos), ... psi_n(pos) as a pair of arrays, one with values
  of sign(psi_k), one with values of log(psi_k). Then this function returns a
  new function which computes det[psi_i(pos_j)], given an array of positions
  (and possibly spins) which has n times as many dimensions as expected by
  signed_network. The output of this new meta-determinant is also given as a
  sign, log pair.

  Args:
    signed_network: A function with the same calling convention as the FermiNet.
    n: the number of excited states, needed to know how to shape the determinant
    complex_output: If true, the output of the network is complex, and the
      individual states return phase angles rather than signs.

  Returns:
    A function with a single output which combines the individual excited states
    into a greater wavefunction given by the meta-Slater determinant.
  """
  state_matrix = make_state_matrix(signed_network, n)

  def total_ansatz(params, pos, spins, atoms, charges, **kwargs):
    """Evaluate meta_determinant for a given ansatz."""
    sign_in, log_in = state_matrix(
        params, pos, spins, atoms=atoms, charges=charges, **kwargs)

    logmax = jnp.max(log_in)  # logsumexp trick
    if complex_output:
      # sign_in is a phase angle rather than a sign for complex networks
      mat_in = jnp.exp(log_in + 1.j * sign_in - logmax)
      sign_out, log_out = jnp.linalg.slogdet(mat_in)
      sign_out = jnp.angle(sign_out)
    else:
      sign_out, log_out = jnp.linalg.slogdet(sign_in * jnp.exp(log_in - logmax))
    log_out += n * logmax
    return sign_out, log_out

  return total_ansatz  # pyrefly: ignore[bad-return]


## FermiNet ##


def _validate_com_symmetrization_options(
    options: BaseNetworkOptions,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
  """Validates optional center-of-mass momentum symmetrization settings."""
  has_mom = options.com_momentum is not None
  has_shifts = options.com_shifts is not None
  if not has_mom and not has_shifts:
    return None
  if has_mom != has_shifts:
    raise ValueError(
        'com_momentum and com_shifts must either both be set or both be None.'
    )
  if not options.complex_output:
    raise ValueError(
        'Center-of-mass momentum symmetrization (com_momentum/com_shifts) '
        'requires complex_output=True.'
    )
  if options.states:
    raise ValueError(
        'Center-of-mass momentum symmetrization is not supported with '
        'excited states (states > 0).'
    )
  kp = np.asarray(options.com_momentum, dtype=np.float64)
  shifts = np.asarray(options.com_shifts, dtype=np.float64)
  if kp.shape != (options.ndim,) or not np.all(np.isfinite(kp)):
    raise ValueError(
        f'com_momentum must have finite shape ({options.ndim},), got {kp.shape}.'
    )
  if (
      shifts.ndim != 2
      or shifts.shape[0] == 0
      or shifts.shape[1] != options.ndim
      or not np.all(np.isfinite(shifts))
  ):
    raise ValueError(
        f'com_shifts must have finite shape (n_shifts, {options.ndim}) with '
        f'n_shifts >= 1, got {shifts.shape}.'
    )
  return kp, shifts


def apply_com_symmetrization(
    base_apply: Callable[
        [jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]
    ],
    pos: jnp.ndarray,
    com_momentum: np.ndarray,
    com_shifts: np.ndarray,
    ndim: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Projects ``Psi_Net`` onto center-of-mass momentum ``k_p`` (Li et al. Eq. (9)).

  Evaluates:
    ``Psi_{k_p}(r_1, ..., r_N, S) = sum_{l in com_shifts} exp(i k_p . l)
                                    * Psi_Net(r_1 - l, ..., r_N - l, S)``
  in stabilized real/imaginary log-sum-exp form compatible with ``folx`` and
  reverse-mode AD.
  """
  r_dtype = pos.dtype
  n_elec = pos.shape[0] // ndim
  shifts_arr = jnp.asarray(com_shifts, dtype=r_dtype)
  kp_arr = jnp.asarray(com_momentum, dtype=r_dtype)
  pos_2d = jnp.reshape(pos, (1, n_elec, ndim))
  pos_shifted = jnp.reshape(
      pos_2d - shifts_arr[:, None, :], (shifts_arr.shape[0], -1)
  )
  phases, logabses = jax.vmap(base_apply, in_axes=0)(pos_shifted)
  max_log = jax.lax.stop_gradient(jnp.max(logabses))
  total_phase = phases + shifts_arr @ kp_arr
  scaled = jnp.exp(logabses - max_log)
  re_sum = jnp.sum(scaled * jnp.cos(total_phase))
  im_sum = jnp.sum(scaled * jnp.sin(total_phase))
  out_phase = jnp.arctan2(im_sum, re_sum)
  out_logabs = 0.5 * jnp.log(re_sum ** 2 + im_sum ** 2) + max_log
  return out_phase, out_logabs


_SPATIAL_EXCHANGE_MODES = frozenset({
    'e_singlet',
    'e_triplet',
    'h_singlet',
    'eh_singlet',
})


def _normalize_spatial_exchange_mode(mode: Optional[str]) -> Optional[str]:
  """Normalizes an optional ``spatial_exchange_symmetrize`` mode string."""
  if mode is None:
    return None
  if not isinstance(mode, str):
    raise ValueError(
        'spatial_exchange_symmetrize must be None or a string, '
        f'got {mode!r}.'
    )
  norm = mode.strip().lower()
  if norm == 'none':
    return None
  if norm not in _SPATIAL_EXCHANGE_MODES:
    raise ValueError(
        f'Unknown spatial_exchange_symmetrize={mode!r}; expected None, '
        f"'none', or one of {sorted(_SPATIAL_EXCHANGE_MODES)}."
    )
  return norm


def _resolve_spatial_exchange_permutations(
    nspins: Sequence[int],
    mode: str,
) -> Tuple[Tuple[Tuple[int, ...], float], ...]:
  """Validates ``nspins`` for ``mode`` and returns ``((perm, parity), ...)``."""
  norm = _normalize_spatial_exchange_mode(mode)
  if norm is None:
    raise ValueError(
        'apply_spatial_exchange_symmetrization requires an active mode in '
        f'{sorted(_SPATIAL_EXCHANGE_MODES)}, got {mode!r}.'
    )
  counts = tuple(int(n) for n in nspins)
  n_ch = len(counts)
  n_total = sum(counts)
  starts = [0] + list(network_blocks.array_partitions(counts))
  ident = list(range(n_total))

  need_e = norm in ('e_singlet', 'e_triplet', 'eh_singlet')
  need_h = norm in ('h_singlet', 'eh_singlet')

  if need_e and not (n_ch in (2, 4, 6) and counts[0] == 1 and counts[1] == 1):
    raise ValueError(
        f"spatial_exchange_symmetrize='{norm}' requires len(nspins) in "
        f'(2, 4, 6) with nspins[0] == nspins[1] == 1, got nspins={counts}.'
    )
  if need_h and not (n_ch in (4, 6) and counts[2] == 1 and counts[3] == 1):
    raise ValueError(
        f"spatial_exchange_symmetrize='{norm}' requires len(nspins) in "
        f'(4, 6) with nspins[2] == nspins[3] == 1, got nspins={counts}.'
    )

  def _swap(seq: Sequence[int], i: int, j: int) -> Tuple[int, ...]:
    out = list(seq)
    out[i], out[j] = out[j], out[i]
    return tuple(out)

  if norm == 'e_singlet':
    e0, e1 = starts[0], starts[1]
    return ((tuple(ident), 1.0), (_swap(ident, e0, e1), 1.0))
  if norm == 'e_triplet':
    e0, e1 = starts[0], starts[1]
    return ((tuple(ident), 1.0), (_swap(ident, e0, e1), -1.0))
  if norm == 'h_singlet':
    h0, h1 = starts[2], starts[3]
    return ((tuple(ident), 1.0), (_swap(ident, h0, h1), 1.0))
  # eh_singlet: {I, P_e, P_h, P_e P_h}
  e0, e1, h0, h1 = starts[0], starts[1], starts[2], starts[3]
  p_e = _swap(ident, e0, e1)
  p_h = _swap(ident, h0, h1)
  p_eh = _swap(p_e, h0, h1)
  return (
      (tuple(ident), 1.0),
      (p_e, 1.0),
      (p_h, 1.0),
      (p_eh, 1.0),
  )


def _validate_spatial_exchange_symmetrization_options(
    nspins: Sequence[int],
    options: BaseNetworkOptions,
) -> Optional[str]:
  """Validates optional spatial exchange projection settings."""
  norm = _normalize_spatial_exchange_mode(options.spatial_exchange_symmetrize)
  if norm is None:
    return None
  if options.continuous_spin:
    raise ValueError(
        'spatial_exchange_symmetrize is not supported with '
        'continuous_spin=True.'
    )
  if options.states:
    raise ValueError(
        'spatial_exchange_symmetrize is not supported with '
        'excited states (states > 0).'
    )
  _resolve_spatial_exchange_permutations(nspins, norm)
  return norm


def apply_spatial_exchange_symmetrization(
    single_apply: FermiNetLike,
    nspins: Sequence[int],
    ndim: int,
    mode: str,
    complex_output: bool = False,
) -> FermiNetLike:
  """Wraps ``single_apply`` with exact spatial exchange projection.

  Projects ``Psi_theta`` onto the requested opposite-spin spatial exchange
  symmetry sector by permuting ONLY particle spatial coordinates while holding
  ``spins`` fixed:
    - ``'e_singlet'``: ``(1 + P_e) / 2``
    - ``'e_triplet'``: ``(1 - P_e) / 2``
    - ``'h_singlet'``: ``(1 + P_h) / 2``
    - ``'eh_singlet'``: ``(1 + P_e)(1 + P_h) / 4``

  Combines ``(sign_m, logabs_m)`` in stabilized log-sign space compatible with
  ``folx`` forward Laplacians, default Laplacians, reverse-mode AD, and KFAC.
  """
  perms = _resolve_spatial_exchange_permutations(nspins, mode)
  n_total = sum(int(n) for n in nspins)
  n_perms = len(perms)
  perm_arr_np = np.asarray([p for p, _ in perms], dtype=np.int32)
  parities_np = np.asarray([eta for _, eta in perms], dtype=np.float64)

  def _sym_apply(
      params,
      pos: jnp.ndarray,
      spins: jnp.ndarray,
      atoms: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    pos_2d = jnp.reshape(pos, (n_total, ndim))
    perm_arr = jnp.asarray(perm_arr_np, dtype=jnp.int32)
    pos_perms = jnp.reshape(pos_2d[perm_arr], (n_perms,) + pos.shape)
    signs, logabses = jax.vmap(
        lambda p: single_apply(params, p, spins, atoms, charges), in_axes=0
    )(pos_perms)
    parities = jnp.asarray(parities_np, dtype=logabses.dtype)
    max_log = jax.lax.stop_gradient(jnp.max(logabses))
    safe_max_log = jnp.where(
        jnp.isfinite(max_log), max_log, jnp.zeros_like(max_log)
    )
    scaled = jnp.exp(logabses - safe_max_log)
    if complex_output:
      re_sum = jnp.sum(parities * scaled * jnp.cos(signs)) / n_perms
      im_sum = jnp.sum(parities * scaled * jnp.sin(signs)) / n_perms
      mag_sq = re_sum * re_sum + im_sum * im_sum
      is_zero = mag_sq == 0
      safe_mag_sq = jnp.where(is_zero, jnp.ones_like(mag_sq), mag_sq)
      safe_re = jnp.where(is_zero, jnp.ones_like(re_sum), re_sum)
      safe_im = jnp.where(is_zero, jnp.zeros_like(im_sum), im_sum)
      out_phase = jnp.where(
          is_zero, jnp.zeros_like(re_sum), jnp.arctan2(safe_im, safe_re)
      )
      out_logabs = jnp.where(
          is_zero,
          jnp.full_like(safe_max_log, -jnp.inf),
          0.5 * jnp.log(safe_mag_sq) + safe_max_log,
      )
      return out_phase, out_logabs

    signs_sg = jax.lax.stop_gradient(signs)
    val_sum = jnp.sum(parities * signs_sg * scaled) / n_perms
    abs_sum = jnp.abs(val_sum)
    is_zero = abs_sum == 0
    safe_abs = jnp.where(is_zero, jnp.ones_like(abs_sum), abs_sum)
    out_sign = jnp.where(is_zero, jnp.zeros_like(val_sum), jnp.sign(val_sum))
    out_logabs = jnp.where(
        is_zero,
        jnp.full_like(safe_max_log, -jnp.inf),
        jnp.log(safe_abs) + safe_max_log,
    )
    return out_sign, out_logabs

  return _sym_apply  # pyrefly: ignore[bad-return]


def make_fermi_net(
    nspins: Tuple[int, int],
    charges: jnp.ndarray,
    *,
    ndim: int = 3,
    lattice: Optional[jnp.ndarray] = None,
    determinants: int = 16,
    states: int = 0,
    envelope: Optional[envelopes.Envelope] = None,
    feature_layer: Optional[FeatureLayer] = None,
    jastrow: Union[str, jastrows.JastrowType] = jastrows.JastrowType.NONE,
    jastrow_kwargs: Optional[Mapping[str, Any]] = None,
    complex_output: bool = False,
    continuous_spin: bool = False,
    com_momentum: Optional[jnp.ndarray] = None,
    com_shifts: Optional[jnp.ndarray] = None,
    bias_orbitals: bool = False,
    full_det: bool = True,
    rescale_inputs: bool = False,
    # FermiNet-specific kwargs below.
    hidden_dims: FermiLayers = ((256, 32), (256, 32), (256, 32)),
    use_last_layer: bool = False,
    separate_spin_channels: bool = False,
    schnet_electron_electron_convolutions: Tuple[int, ...] = tuple(),
    electron_nuclear_aux_dims: Tuple[int, ...] = tuple(),
    nuclear_embedding_dim: int = 0,
    schnet_electron_nuclear_convolutions: Tuple[int, ...] = tuple(),
    agp: bool = False,
    agp_use_two_electron_stream: bool = True,
    agp_pairing: str = 'interlayer',
    agp_two_electron_symmetric: bool = True,
    agp_blocks: Optional[
        Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]
    ] = None,
    agp_geminal_residual: Optional[Mapping[str, Any]] = None,
    spatial_exchange_symmetrize: Optional[str] = None,
) -> Network:
  """Creates functions for initializing parameters and evaluating ferminet.

  Args:
    nspins: Tuple of the number of spin-up and spin-down electrons.
    charges: (natom) array of atom nuclear charges.
    ndim: dimension of system. Change only with caution.
    lattice: If None, assume OBC. Otherwise matrix with supercell lattice
      vectors.
    determinants: Number of determinants to use.
    states: Number of outputs, one per excited (or ground) state. Ignored if 0.
    envelope: Envelope to use to impose orbitals go to zero at infinity.
    feature_layer: Input feature construction.
    jastrow: Type of Jastrow factor if used, or no jastrow if 'default'.
    complex_output: If true, the network outputs complex numbers.
    bias_orbitals: If true, include a bias in the final linear layer to shape
      the outputs into orbitals.
    full_det: If true, evaluate determinants over all electrons. Otherwise,
      block-diagonalise determinants into spin channels.
    rescale_inputs: If true, rescale the inputs so they grow as log(|r|).
    hidden_dims: Tuple of pairs, where each pair contains the number of hidden
      units in the one-electron and two-electron stream in the corresponding
      layer of the FermiNet. The number of layers is given by the length of the
      tuple.
    use_last_layer: If true, the outputs of the one- and two-electron streams
      are combined into permutation-equivariant features and passed into the
      final orbital-shaping layer. Otherwise, just the output of the
      one-electron stream is passed into the orbital-shaping layer.
    separate_spin_channels: Use separate learnable parameters for pairs of
      spin-parallel and spin-antiparallel electrons.
    schnet_electron_electron_convolutions: Dimension of embeddings used for
      electron-electron SchNet-style convolutions.
    electron_nuclear_aux_dims: hidden units in each layer of the
      electron-nuclear auxiliary stream. Used in electron-nuclear SchNet-style
      convolutions.
    nuclear_embedding_dim: Dimension of embedding used in for the nuclear
      features. Used in electron-nuclear SchNet-style convolutions.
    schnet_electron_nuclear_convolutions: Dimension of embeddings used for
      electron-nuclear SchNet-style convolutions.
    agp: If True, use the Antisymmetric Geminal Power (AGP / AGPs) FermiNet
      determinant head (Lou et al., Phys. Rev. X 14, 021030, 2024;
      arXiv:2604.24883, 2026) instead of Slater orbitals. Defaults to False.
    agp_use_two_electron_stream: If True (and agp=True), include the layer-L
      two-electron stream in the FermiNet geminal (Eq. (19) of Lou et al.,
      2024).
    agp_pairing: Channel pairing mode when agp=True ('interlayer',
      'intralayer', or 'eh').
    agp_two_electron_symmetric: If True (and agp=True with two-electron stream),
      symmetrize pair features as ``h_two[a, b] * h_two[b, a]^T``.
    agp_blocks: Optional explicit AGP pairing block specification
      ``((channels_a, channels_b), ...)`` overriding ``agp_pairing`` when not
      None.
    agp_geminal_residual: Optional configuration mapping for an additive
      Jastrow-stripped Gaussian-mixture ``phi_1s(r^2)`` geminal residual basis.
    spatial_exchange_symmetrize: Optional explicit spatial exchange projection
      mode: ``None``/``'none'`` (disabled), ``'e_singlet'``, ``'e_triplet'``,
      ``'h_singlet'``, or ``'eh_singlet'``.

  Returns:
    Network object containing init, apply, orbitals, options, where init and
    apply are callables which initialise the network parameters and apply the
    network respectively, orbitals is a callable which applies the network up to
    the orbitals, and options specifies the settings used in the network. If
    options.states > 1, the length of the vectors returned by apply are equal
    to the number of states.
  """
  if sum([nspin for nspin in nspins if nspin > 0]) == 0:
    raise ValueError('No electrons present!')

  if not envelope:
    envelope = envelopes.make_isotropic_envelope()

  if not feature_layer:
    natoms = charges.shape[0]
    feature_layer = make_ferminet_features(
        natoms, nspins, ndim=ndim, rescale_inputs=rescale_inputs
    )

  if isinstance(jastrow, str):
    if jastrow.upper() == 'DEFAULT':
      jastrow = jastrows.JastrowType.NONE
    else:
      jastrow = jastrows.JastrowType[jastrow.upper()]

  norm_spatial_exchange = _normalize_spatial_exchange_mode(
      spatial_exchange_symmetrize
  )

  options = FermiNetOptions(
      ndim=ndim,
      lattice=lattice,
      determinants=determinants,
      states=states,
      rescale_inputs=rescale_inputs,
      envelope=envelope,
      feature_layer=feature_layer,
      jastrow=jastrow,
      jastrow_kwargs=jastrow_kwargs,
      complex_output=complex_output,
      continuous_spin=continuous_spin,
      com_momentum=com_momentum,
      com_shifts=com_shifts,
      spatial_exchange_symmetrize=norm_spatial_exchange,
      bias_orbitals=bias_orbitals,
      full_det=full_det,
      hidden_dims=hidden_dims,
      separate_spin_channels=separate_spin_channels,
      schnet_electron_electron_convolutions=schnet_electron_electron_convolutions,
      electron_nuclear_aux_dims=electron_nuclear_aux_dims,
      nuclear_embedding_dim=nuclear_embedding_dim,
      schnet_electron_nuclear_convolutions=schnet_electron_nuclear_convolutions,
      use_last_layer=use_last_layer,
      agp=agp,
      agp_use_two_electron_stream=agp_use_two_electron_stream,
      agp_pairing=agp_pairing,
      agp_two_electron_symmetric=agp_two_electron_symmetric,
      agp_blocks=agp_blocks,
      agp_geminal_residual=agp_geminal_residual,
  )

  if options.continuous_spin and not options.complex_output:
    raise ValueError(
        'continuous_spin=True requires complex_output=True.'
    )
  if options.continuous_spin and options.agp:
    raise ValueError(
        'continuous_spin=True is not supported together with agp=True.'
    )
  com_sym = _validate_com_symmetrization_options(options)
  spatial_exchange_mode = _validate_spatial_exchange_symmetrization_options(
      nspins, options
  )

  if options.envelope.apply_type == envelopes.EnvelopeType.PRE_ORBITAL:
    if options.bias_orbitals:
      raise ValueError('Cannot bias orbitals w/STO envelope.')

  if options.agp:
    resolved_agp_blocks = _resolve_agp_blocks(
        nspins, options.full_det, options.agp_pairing, options.agp_blocks
    )
    use_two_electron_stream = options.agp_use_two_electron_stream and any(
        bool(a) and bool(b) for a, b in resolved_agp_blocks
    )
    if (
        options.envelope.apply_type == envelopes.EnvelopeType.PRE_ORBITAL
        and use_two_electron_stream
    ):
      raise ValueError(
          'PRE_ORBITAL envelopes are not supported with '
          'agp_use_two_electron_stream=True; use a PRE_DETERMINANT envelope '
          '(e.g. multiwave or isotropic) or set '
          'agp_use_two_electron_stream=False.'
      )
    if use_two_electron_stream and (
        not options.hidden_dims or options.hidden_dims[-1][1] <= 0
    ):
      raise ValueError(
          'agp_use_two_electron_stream=True requires a positive two-electron '
          f'hidden dimension in hidden_dims[-1], got {options.hidden_dims}.'
      )
    equivariant_layers = make_fermi_net_layers(
        nspins,
        charges.shape[0],
        options,
        return_two_electron=use_two_electron_stream,
    )
    orbitals_init, orbitals_apply = make_agp_orbitals(
        nspins=nspins,
        charges=charges,
        options=options,
        equivariant_layers=equivariant_layers,
    )
  else:
    equivariant_layers = make_fermi_net_layers(
        nspins, charges.shape[0], options
    )
    orbitals_init, orbitals_apply = make_orbitals(
        nspins=nspins,
        charges=charges,
        options=options,
        equivariant_layers=equivariant_layers,
    )

  def init(key: chex.PRNGKey) -> ParamTree:
    key, subkey = jax.random.split(key, num=2)
    return orbitals_init(subkey)

  def _single_apply(
      params,
      pos: jnp.ndarray,
      spins: jnp.ndarray,
      atoms: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    orbitals = orbitals_apply(params, pos, spins, atoms, charges)
    if options.states:
      batch_logdet_matmul = jax.vmap(network_blocks.logdet_matmul, in_axes=0)
      orbitals = [
          jnp.reshape(orbital, (options.states, -1) + orbital.shape[1:])
          for orbital in orbitals
      ]
      result = batch_logdet_matmul(orbitals)
    else:
      result = network_blocks.logdet_matmul(orbitals)
    if 'state_scale' in params:
      # only used at inference time for excited states
      result = result[0], result[1] + params['state_scale']
    return result

  base_apply: FermiNetLike = _single_apply  # pyrefly: ignore[bad-assignment]
  if spatial_exchange_mode is not None:
    base_apply = apply_spatial_exchange_symmetrization(
        base_apply,
        nspins=nspins,
        ndim=options.ndim,
        mode=spatial_exchange_mode,
        complex_output=options.complex_output,
    )

  def apply(
      params,
      pos: jnp.ndarray,
      spins: jnp.ndarray,
      atoms: jnp.ndarray,
      charges: jnp.ndarray,
  ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Forward evaluation of the Fermionic Neural Network for a single datum.

    Args:
      params: network parameter tree.
      pos: The electron positions, a 3N dimensional vector.
      spins: The electron spins, an N dimensional vector.
      atoms: Array with positions of atoms.
      charges: Array with nuclear charges.

    Returns:
      Output of antisymmetric neural network in log space, i.e. a tuple of sign
      of and log absolute of the network evaluated at x.
    """
    if com_sym is None:
      return base_apply(params, pos, spins, atoms, charges)
    kp_np, shifts_np = com_sym
    return apply_com_symmetrization(
        lambda shifted_pos: base_apply(
            params, shifted_pos, spins, atoms, charges
        ),
        pos,
        com_momentum=kp_np,
        com_shifts=shifts_np,
        ndim=options.ndim,
    )

  return Network(
      options=options, init=init, apply=apply, orbitals=orbitals_apply  # pyrefly: ignore[bad-argument-type]
  )
