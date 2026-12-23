"""Hamiltonian for 2D electron-hole moire bilayer systems."""

from typing import Callable, Optional, Sequence, Tuple, Union

import chex
from ferminet import hamiltonian
from ferminet import networks
from ferminet.moire import ewald as moire_ewald
from ferminet.moire import geometry
from ferminet.utils import utils
import folx
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

ScalarOrSequence = Union[float, Sequence[float], geometry.Array]

def resolve_moire_potential_params(
    amplitude: ScalarOrSequence = 0.0,
    phase: ScalarOrSequence = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
  """Normalizes scalar or multi-shell sequence moire potential parameters.

  Args:
    amplitude: Scalar float or 1D sequence of shell amplitudes ``V_{alpha,s}``
      in Hartree.
    phase: Scalar float or 1D sequence of shell phases ``phi_{alpha,s}`` in
      radians.

  Returns:
    Tuple ``(v_shells, phi_shells)`` of 1D ``np.float64`` arrays of matching
    length ``num_shells >= 1``.
  """
  v_arr = np.atleast_1d(np.asarray(amplitude, dtype=np.float64))
  phi_arr = np.atleast_1d(np.asarray(phase, dtype=np.float64))
  if v_arr.ndim != 1 or v_arr.size < 1:
    raise ValueError(
        f'Moire amplitude must be a scalar or non-empty 1D sequence, got shape '
        f'{v_arr.shape}.'
    )
  if phi_arr.ndim != 1 or phi_arr.size < 1:
    raise ValueError(
        f'Moire phase must be a scalar or non-empty 1D sequence, got shape '
        f'{phi_arr.shape}.'
    )
  if not (np.all(np.isfinite(v_arr)) and np.all(np.isfinite(phi_arr))):
    raise ValueError('Moire amplitude and phase entries must be finite.')

  if phi_arr.size == 1 and v_arr.size > 1:
    phi_arr = np.broadcast_to(phi_arr, v_arr.shape).copy()
  elif v_arr.size != phi_arr.size:
    raise ValueError(
        f'Moire amplitude and phase must have the same number of shells, got '
        f'len(amplitude)={v_arr.size} and len(phase)={phi_arr.size}.'
    )
  return v_arr, phi_arr


def resolve_anisotropic_moire_potential_params(
    amplitude: ScalarOrSequence = 0.0,
    phase: ScalarOrSequence = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
  """Normalizes 1st-shell anisotropic moire params to shape ``(3,)``.

  Supports either a common scalar ``v`` / ``phi`` across all three first-shell
  reciprocal vectors ``(G_1, G_2, G_3)`` or per-harmonic 3-tuples
  ``(v_1, v_2, v_3)`` and ``(phi_1, phi_2, phi_3)``.

  Args:
    amplitude: Scalar float or length-3 sequence of harmonic amplitudes in
      Hartree.
    phase: Scalar float or length-3 sequence of harmonic phases in radians.

  Returns:
    Tuple ``(v_harmonics, phi_harmonics)`` of shape ``(3,)`` float64 arrays.
  """
  v_arr = np.atleast_1d(np.asarray(amplitude, dtype=np.float64))
  phi_arr = np.atleast_1d(np.asarray(phase, dtype=np.float64))
  if v_arr.ndim != 1 or v_arr.size not in (1, 3):
    raise ValueError(
        'Anisotropic moire potential currently supports only the first shell: '
        'amplitude must be a scalar or a length-3 sequence (v_1, v_2, v_3) '
        f'for (G_1, G_2, G_3), got shape {np.asarray(amplitude).shape}.'
    )
  if phi_arr.ndim != 1 or phi_arr.size not in (1, 3):
    raise ValueError(
        'Anisotropic moire potential currently supports only the first shell: '
        'phase must be a scalar or a length-3 sequence (phi_1, phi_2, phi_3) '
        f'for (G_1, G_2, G_3), got shape {np.asarray(phase).shape}.'
    )
  if not (np.all(np.isfinite(v_arr)) and np.all(np.isfinite(phi_arr))):
    raise ValueError('Moire amplitude and phase entries must be finite.')
  if v_arr.size == 1:
    v_arr = np.broadcast_to(v_arr, (3,)).copy()
  if phi_arr.size == 1:
    phi_arr = np.broadcast_to(phi_arr, (3,)).copy()
  return v_arr, phi_arr


def _inverse_and_inv_sqrt_mass_2d(
    mass_tensor: Optional[geometry.Array],
    scalar_mass: float,
    name: str,
) -> Tuple[np.ndarray, np.ndarray]:
  """Returns ``(M^{-1}, M^{-1/2})`` as symmetric ``(2, 2)`` float64 matrices."""
  if mass_tensor is not None:
    mat = geometry.validate_mass_tensor_2d(mass_tensor, name=name)
    eigvals, eigvecs = np.linalg.eigh(mat)
    inv_mat = (eigvecs / eigvals) @ eigvecs.T
    inv_sqrt_mat = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T
    inv_mat = 0.5 * (inv_mat + inv_mat.T)
    inv_sqrt_mat = 0.5 * (inv_sqrt_mat + inv_sqrt_mat.T)
    return inv_mat, inv_sqrt_mat

  m_val = float(scalar_mass)
  if not np.isfinite(m_val) or m_val <= 0.0:
    raise ValueError(
        f'{name} must be finite and positive, got {scalar_mass!r}.'
    )
  eye2 = np.eye(2, dtype=np.float64)
  return (1.0 / m_val) * eye2, (1.0 / np.sqrt(m_val)) * eye2


def _particle_inverse_mass_blocks(
    nspins: Sequence[int],
    masses: Sequence[float],
    mass_tensor_e: Optional[geometry.Array],
    mass_tensor_h: Optional[geometry.Array],
    ndim: int = 2,
    mass_tensor_q3: Optional[geometry.Array] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Builds per-particle ``M^{-1}``, ``M^{-1/2}``, and ``(2N, 2N)`` basis."""
  if ndim != 2:
    raise ValueError(
        f'Anisotropic mass tensor requires ndim=2, got ndim={ndim}.'
    )
  block_counts = geometry.carrier_block_counts(nspins)
  masses_seq = list(masses)

  if len(block_counts) == 2:
    if mass_tensor_q3 is not None:
      raise ValueError(
          'mass_tensor_q3 requires a 3-block (3- or 6-channel) nspins tuple, '
          f'got nspins={nspins}.'
      )
    n_e, n_h = block_counts
    if len(nspins) == 4 and len(masses_seq) == 2:
      m_e_scalar, m_h_scalar = float(masses_seq[0]), float(masses_seq[1])
    elif len(nspins) == len(masses_seq) and len(masses_seq) == 2:
      m_e_scalar, m_h_scalar = float(masses_seq[0]), float(masses_seq[1])
    elif len(nspins) == len(masses_seq) and len(masses_seq) == 4:
      if mass_tensor_e is None and not np.isclose(
          masses_seq[0], masses_seq[1], rtol=1e-12, atol=0.0
      ):
        raise ValueError(
            '4-channel masses must have equal electron-layer masses '
            f'masses[0]==masses[1], got {masses_seq}.'
        )
      if mass_tensor_h is None and not np.isclose(
          masses_seq[2], masses_seq[3], rtol=1e-12, atol=0.0
      ):
        raise ValueError(
            '4-channel masses must have equal hole-layer masses '
            f'masses[2]==masses[3], got {masses_seq}.'
        )
      m_e_scalar, m_h_scalar = float(masses_seq[0]), float(masses_seq[2])
    else:
      raise ValueError(
          f'Length of nspins ({nspins}) must match masses ({masses}) or be 4 '
          'channels with 2 layer masses (mass_e, mass_h).'
      )

    w_e, s_e = _inverse_and_inv_sqrt_mass_2d(
        mass_tensor_e, m_e_scalar, 'mass_tensor_e'
    )
    w_h, s_h = _inverse_and_inv_sqrt_mass_2d(
        mass_tensor_h, m_h_scalar, 'mass_tensor_h'
    )
    n_tot = n_e + n_h
    if n_tot == 0:
      return (
          np.zeros((0, 2, 2), dtype=np.float64),
          np.zeros((0, 2, 2), dtype=np.float64),
          np.zeros((0, 0), dtype=np.float64),
      )

    w_blocks = np.empty((n_tot, 2, 2), dtype=np.float64)
    s_blocks = np.empty((n_tot, 2, 2), dtype=np.float64)
    if n_e > 0:
      w_blocks[:n_e] = w_e
      s_blocks[:n_e] = s_e
    if n_h > 0:
      w_blocks[n_e:] = w_h
      s_blocks[n_e:] = s_h
  elif len(block_counts) == 3:
    n0, n1, n2 = block_counts
    if len(masses_seq) == 3:
      m0_scalar = float(masses_seq[0])
      m1_scalar = float(masses_seq[1])
      m2_scalar = float(masses_seq[2])
    elif len(nspins) == 6 and len(masses_seq) == 6:
      if mass_tensor_e is None and not np.isclose(
          masses_seq[0], masses_seq[1], rtol=1e-12, atol=0.0
      ):
        raise ValueError(
            '6-channel masses must have equal intra-valley spin masses '
            f'masses[0]==masses[1], got {masses_seq}.'
        )
      if mass_tensor_h is None and not np.isclose(
          masses_seq[2], masses_seq[3], rtol=1e-12, atol=0.0
      ):
        raise ValueError(
            '6-channel masses must have equal intra-valley spin masses '
            f'masses[2]==masses[3], got {masses_seq}.'
        )
      if mass_tensor_q3 is None and not np.isclose(
          masses_seq[4], masses_seq[5], rtol=1e-12, atol=0.0
      ):
        raise ValueError(
            '6-channel masses must have equal intra-valley spin masses '
            f'masses[4]==masses[5], got {masses_seq}.'
        )
      m0_scalar = float(masses_seq[0])
      m1_scalar = float(masses_seq[2])
      m2_scalar = float(masses_seq[4])
    else:
      allowed = '3 (mass_e, mass_h, mass_q3) or 6' if len(nspins) == 6 else '3 (mass_e, mass_h, mass_q3)'
      raise ValueError(
          f'For {len(nspins)}-channel 3-block nspins ({nspins}), masses must '
          f'have length {allowed}, got {masses}.'
      )

    w_e, s_e = _inverse_and_inv_sqrt_mass_2d(
        mass_tensor_e, m0_scalar, 'mass_tensor_e'
    )
    w_h, s_h = _inverse_and_inv_sqrt_mass_2d(
        mass_tensor_h, m1_scalar, 'mass_tensor_h'
    )
    w_q3, s_q3 = _inverse_and_inv_sqrt_mass_2d(
        mass_tensor_q3, m2_scalar, 'mass_tensor_q3'
    )
    n_tot = n0 + n1 + n2
    if n_tot == 0:
      return (
          np.zeros((0, 2, 2), dtype=np.float64),
          np.zeros((0, 2, 2), dtype=np.float64),
          np.zeros((0, 0), dtype=np.float64),
      )

    w_blocks = np.empty((n_tot, 2, 2), dtype=np.float64)
    s_blocks = np.empty((n_tot, 2, 2), dtype=np.float64)
    if n0 > 0:
      w_blocks[:n0] = w_e
      s_blocks[:n0] = s_e
    if n1 > 0:
      w_blocks[n0 : n0 + n1] = w_h
      s_blocks[n0 : n0 + n1] = s_h
    if n2 > 0:
      w_blocks[n0 + n1 :] = w_q3
      s_blocks[n0 + n1 :] = s_q3
  else:
    raise ValueError(
        'Anisotropic kinetic energy supports at most 3 carrier blocks '
        f'(2, 3, 4, or 6 spin channels), got {len(block_counts)} blocks from '
        f'nspins={nspins}.'
    )

  s_basis = np.zeros((2 * n_tot, 2 * n_tot), dtype=np.float64)
  for p_idx in range(n_tot):
    sl = slice(2 * p_idx, 2 * p_idx + 2)
    s_basis[sl, sl] = s_blocks[p_idx]
  return w_blocks, s_blocks, s_basis


def _make_anisotropic_kinetic_energy(
    f: networks.FermiNetLike,
    nspins: Sequence[int],
    masses: Sequence[float],
    ndim: int,
    use_scan: bool,
    complex_output: bool,
    laplacian_method: str,
    mass_tensor_e: Optional[geometry.Array],
    mass_tensor_h: Optional[geometry.Array],
    mass_tensor_q3: Optional[geometry.Array] = None,
) -> hamiltonian.KineticEnergy:
  """Builds local kinetic energy ``-1/2 sum_p d_i (M_p^{-1})_{ij} d_j psi / psi``."""
  w_blocks_np, s_blocks_np, s_basis_np = _particle_inverse_mass_blocks(
      nspins=nspins,
      masses=masses,
      mass_tensor_e=mass_tensor_e,
      mass_tensor_h=mass_tensor_h,
      ndim=ndim,
      mass_tensor_q3=mass_tensor_q3,
  )
  n_particles = int(w_blocks_np.shape[0])
  phase_f = utils.select_output(f, 0)
  logabs_f = utils.select_output(f, 1)

  if laplacian_method == 'default':

    def _lapl_over_f_aniso_default(params, data):
      pos = data.positions
      if n_particles == 0:
        return jnp.asarray(
            0.0 + 0.0j if complex_output else 0.0,
            dtype=(
                jnp.complex128
                if (complex_output and pos.dtype == jnp.float64)
                else (jnp.complex64 if complex_output else pos.dtype)
            ),
        )
      n = pos.shape[0]
      w_blocks = jnp.asarray(w_blocks_np, dtype=pos.dtype)
      basis = jnp.asarray(s_basis_np, dtype=pos.dtype)
      grad_f = jax.grad(logabs_f, argnums=1)

      def grad_f_closure(x):
        return grad_f(params, x, data.spins, data.atoms, data.charges)

      primal, dgrad_f = jax.linearize(grad_f_closure, pos)
      phase_primal = None
      if complex_output:
        grad_phase = jax.grad(phase_f, argnums=1)

        def grad_phase_closure(x):
          return grad_phase(params, x, data.spins, data.atoms, data.charges)

        phase_primal, dgrad_phase = jax.linearize(grad_phase_closure, pos)

        def hessian_diagonal(i):
          return jnp.dot(basis[i], dgrad_f(basis[i])) + 1.0j * jnp.dot(
              basis[i], dgrad_phase(basis[i])
          )

      else:

        def hessian_diagonal(i):
          return jnp.dot(basis[i], dgrad_f(basis[i]))

      if use_scan:
        _, diagonal = lax.scan(
            lambda i, _: (i + 1, hessian_diagonal(i)), 0, None, length=n
        )
        result = -0.5 * jnp.sum(diagonal)
      else:
        init_val = jnp.asarray(
            0.0 + 0.0j if complex_output else 0.0,
            dtype=(
                jnp.complex128
                if (complex_output and pos.dtype == jnp.float64)
                else (jnp.complex64 if complex_output else pos.dtype)
            ),
        )
        result = -0.5 * lax.fori_loop(
            0, n, lambda i, val: val + hessian_diagonal(i), init_val
        )

      primal_2d = jnp.reshape(primal, (n_particles, 2))
      w_primal_2d = jnp.einsum('pij,pj->pi', w_blocks, primal_2d)
      result -= 0.5 * jnp.sum(primal_2d * w_primal_2d)
      if complex_output:
        assert phase_primal is not None
        phase_2d = jnp.reshape(phase_primal, (n_particles, 2))
        w_phase_2d = jnp.einsum('pij,pj->pi', w_blocks, phase_2d)
        result += 0.5 * jnp.sum(phase_2d * w_phase_2d)
        result -= 1.0j * jnp.sum(primal_2d * w_phase_2d)
      return result

    return _lapl_over_f_aniso_default

  if laplacian_method == 'folx':

    def _lapl_over_f_aniso_folx(params, data):
      pos = data.positions
      if n_particles == 0:
        return jnp.asarray(
            0.0 + 0.0j if complex_output else 0.0,
            dtype=(
                jnp.complex128
                if (complex_output and pos.dtype == jnp.float64)
                else (jnp.complex64 if complex_output else pos.dtype)
            ),
        )
      s_blocks = jnp.asarray(s_blocks_np, dtype=pos.dtype)
      zeros = jnp.zeros_like(pos)

      def f_closure(z):
        z_2d = jnp.reshape(z, (n_particles, 2))
        delta_pos = jnp.einsum('pij,pj->pi', s_blocks, z_2d).reshape(pos.shape)
        return f(
            params, pos + delta_pos, data.spins, data.atoms, data.charges
        )

      sparsity_threshold = 6 if pos.shape[0] > 6 else 0
      f_wrapped = folx.forward_laplacian(
          f_closure, sparsity_threshold=sparsity_threshold
      )
      output = f_wrapped(zeros)
      result = -(
          output[1].laplacian + jnp.sum(output[1].jacobian.dense_array ** 2)
      ) / 2.0
      if complex_output:
        result -= 0.5j * output[0].laplacian
        result += 0.5 * jnp.sum(output[0].jacobian.dense_array ** 2)
        result -= 1.0j * jnp.sum(
            output[0].jacobian.dense_array * output[1].jacobian.dense_array
        )
      return result

    return _lapl_over_f_aniso_folx

  raise NotImplementedError(
      f'Laplacian method {laplacian_method} not implemented.'
  )

def _coordinate_inverse_masses(
    nspins: Sequence[int], #Number of each species, vector of length 2, 3, 4, or 6.
    masses: Sequence[float], #Masses of each species or per carrier block.
    ndim: int = 2,
) -> np.ndarray:
    """Builds per-coordinate inverse-mass weights ``1 / m_alpha^*``.
    Note nspins below is essentially the number of different particle species, with different spins counting as different species.

    Supports 2-channel ``(n_e, n_h)``, 3-channel ``(n_0, n_1, n_2)``,
    4-channel ``(n_e_up, n_e_down, n_h_up, n_h_down)``, and 6-channel
    (3-block) ``nspins``. When ``len(nspins) >= 4`` and
    ``len(nspins) == 2 * len(masses)``, each carrier-block mass is
    automatically expanded across its two spin channels.

    e.g. For four channels, the outputs is shaped 2*(N_e_up + N_e_down + N_h_up + N_h_down) like (1/m_e, 1/m_e ,....., 1/m_h, 1/m_h....) with factor two because it's outputing one for x and y coordinates
    """
    #Just some input type checks
    geometry.carrier_block_counts(nspins)
    ndim_int = geometry.validate_nonnegative_int(ndim, 'ndim')
    if ndim_int <= 0:
      raise ValueError(f'ndim must be positive, got {ndim}.')
      
    
    if len(nspins) >= 4 and len(nspins) == 2 * len(masses):
        masses = tuple(m for m in masses for _ in range(2))
    if len(nspins) != len(masses):
        raise ValueError(
            f'Length of nspins ({nspins}) must match masses ({masses}) or be '
            '2 * len(masses) for spin-paired carrier blocks.'
        )
        
    for m in masses:
        if isinstance(m, (bool, np.bool_)) or not np.isfinite(float(m)) or float(m) <= 0.0:
            raise ValueError(f'Effective masses must be finite and positive, got {masses}.')
    counts = [
        geometry.validate_nonnegative_int(n, 'nspins entry') * ndim_int
        for n in nspins
    ] # Number of each particle species
    inv_m = [1.0 / float(m) for m in masses]
    if sum(counts) == 0:
        return np.zeros((0,), dtype=np.float64)
    return np.repeat(np.asarray(inv_m, dtype=np.float64), counts)

def local_kinetic_energy(
    f: networks.FermiNetLike,
    nspins: Sequence[int],
    masses: Sequence[float] = (1.0, 1.0),
    ndim: int = 2,
    use_scan: bool = False,
    complex_output: bool = False,
    laplacian_method: str = 'folx',
    mass_tensor_e: Optional[geometry.Array] = None,
    mass_tensor_h: Optional[geometry.Array] = None,
    mass_tensor_q3: Optional[geometry.Array] = None,
) -> hamiltonian.KineticEnergy:
  r"""Creates a function for the mass-weighted local kinetic energy.

  Evaluates: T_L(R) = Tphi(R)/phi(R) = -1/2 sum_i (1/m_i)(del^2 phi(R))/phi(R),
  or ``-1/2 sum_p del_i (M_p^{-1})_{ij} del_j phi(R) / phi(R)`` when a 2x2
  symmetric positive-definite effective mass tensor ``M_p`` is provided on one
  or more carrier blocks.

  Args:
    f: Callable evaluating the wavefunction as a ``(phase_or_sign, logabs)``
      tuple.
    nspins: Tuple ``(n_electrons, n_holes)`` (or 4-/6-channel spin/valley
      counts) of particle counts per channel.
    masses: Tuple of effective masses per carrier block (or per channel) in
      units of ``m_0``.
    ndim: Spatial dimensionality of each particle (default 2).
    use_scan: Whether to use ``lax.scan`` for the default Laplacian loop.
    complex_output: Whether ``f`` outputs a complex phase in its first slot.
    laplacian_method: Either ``'default'`` or ``'folx'``. folx for forward laplacian
    mass_tensor_e: Optional ``(2, 2)`` SPD effective mass tensor for the
      first carrier block in units of ``m_0``.
    mass_tensor_h: Optional ``(2, 2)`` SPD effective mass tensor for the
      second carrier block in units of ``m_0``.
    mass_tensor_q3: Optional ``(2, 2)`` SPD effective mass tensor for the
      third valley block (6-channel ``nspins``) in units of ``m_0``.

  Returns:
    Callable ``ke(params, data) -> scalar`` evaluating the local kinetic energy.
  """
  if (
      mass_tensor_e is not None
      or mass_tensor_h is not None
      or mass_tensor_q3 is not None
  ):
    return _make_anisotropic_kinetic_energy(
        f=f,
        nspins=nspins,
        masses=masses,
        ndim=ndim,
        use_scan=use_scan,
        complex_output=complex_output,
        laplacian_method=laplacian_method,
        mass_tensor_e=mass_tensor_e,
        mass_tensor_h=mass_tensor_h,
        mass_tensor_q3=mass_tensor_q3,
    )

  inv_masses_np = _coordinate_inverse_masses(nspins, masses, ndim=ndim)
  phase_f = utils.select_output(f, 0)
  logabs_f = utils.select_output(f, 1)
  
  if laplacian_method == 'default':
      
    def _lapl_over_f_default(params, data): #params stored the NN's trainable parameters, data contains positions, spins, atoms, charges
      pos = data.positions #flattened 1D array of [x1, y1, ...,xN, yN]
      n = pos.shape[0] #Number of coordinate compoments = 2*N_particles
      inv_masses = jnp.asarray(inv_masses_np, dtype=pos.dtype)
      eye = jnp.eye(n, dtype=pos.dtype)
      grad_f = jax.grad(logabs_f, argnums=1) #logabs_f takes 5 inputs: params, positions, spins, atoms, charges. So argnums = 1 differentiates w.r.t electron/hole positions

      def grad_f_closure(x):
        return grad_f(params, x, data.spins, data.atoms, data.charges)

      # jax.linearize takes a function and a position, and outputs the function at that position, and a new function that multiplies the Jacobian (here it's d^2(f)/dx_idx_j) at that position with a vector, useful for linear approximations. 
      primal, dgrad_f = jax.linearize(grad_f_closure, pos)
    
      phase_primal = None
    
      # Here we compute hessian_diagonal which contains 1/m_i * d^2(log(phi))/dR_i^2, for calculation of Laplacian of log(phi) later
      if complex_output:
        grad_phase = jax.grad(phase_f, argnums=1)

        def grad_phase_closure(x):
          return grad_phase(params, x, data.spins, data.atoms, data.charges)

        phase_primal, dgrad_phase = jax.linearize(grad_phase_closure, pos)
        hessian_diagonal = lambda i: inv_masses[i] * (
            dgrad_f(eye[i])[i] + 1.0j * dgrad_phase(eye[i])[i]
        ) #ln(phi) = u + i*theta, so here just sum the hessian of the two components
      else:
        hessian_diagonal = lambda i: inv_masses[i] * dgrad_f(eye[i])[i]
        
      
      # Sum over elements of hessian_diagonal, either using lax.scan or lax.fori_loop
      if use_scan: #Note hessian_diagonal is function of coordinate indices
        _, diagonal = lax.scan(
            lambda i, _: (i + 1, hessian_diagonal(i)), 0, None, length=n
        )
        result = -0.5 * jnp.sum(diagonal)
      else:
        init_val = jnp.asarray(0.0 + 0.0j if complex_output else 0.0, dtype=(
            jnp.complex128
            if (complex_output and pos.dtype == jnp.float64)
            else (jnp.complex64 if complex_output else pos.dtype)
        ))
        result = -0.5 * lax.fori_loop(
            0, n, lambda i, val: val + hessian_diagonal(i), init_val
        )
        
        
      #For real phi, d_i^2(phi)/phi = d_i^2(log(|phi|)) + (d_i(log(|phi|)))^2, below we add the second term
      result -= 0.5 * jnp.sum(inv_masses * (primal**2)) #primal = d_i(log(|phi|))
      
      #Let phi = exp(u+i*theta), u = log(|phi|), primal = d_i(u), phase_primal = d_i(theta)
      # Then d_i^2(phi)/phi includes a few more terms in terms of derivatives of theta or phase_primal
      if complex_output:
        assert phase_primal is not None
        result += 0.5 * jnp.sum(inv_masses * (phase_primal**2))
        result -= 1.0j * jnp.sum(inv_masses * primal * phase_primal)
      return result # -1/2 * sum_i[(1/m_i) * d_i^2(phi)/phi] where i runs over each coordinates of each particle
    
    return _lapl_over_f_default
  

  elif laplacian_method == 'folx':
    sqrt_inv_masses_np = np.sqrt(inv_masses_np) #Using sqrt(mass) is for coordinate scaling, so that later when folx computes the second derivatives the 1/m_i automatically shows up
    
    def _lapl_over_f_folx(params, data):
      pos = data.positions
      scale = jnp.asarray(sqrt_inv_masses_np, dtype=pos.dtype)
      scaled_pos = pos / scale # List of r_i*sqrt(m_i)
      
      
      f_closure = lambda y: f( #Inputs y*scale so that evaluating f_closure at scaled_pos gives the original wavefunction value
          params, y * scale, data.spins, data.atoms, data.charges
      )
      #Note d^2/dy^2 = 1/m d^2/dR^2
      sparsity_threshold = 6 if pos.shape[0] > 6 else 0
      f_wrapped = folx.forward_laplacian(
          f_closure, sparsity_threshold=sparsity_threshold
      ) #sparsity_threshold settings follow ferminet/hamiltonian.py (disabled when 2*N <= 6 to avoid folx traced x0_idx error)
      output = f_wrapped(scaled_pos) 
      # forward_laplacian augments each output of the original function with its derivatives
      # so since f returns (sign_or_phase, logabs), output has output[0] for sign or phase derivatives and output[1] for log|phi| derivatives
      # each output[i] contains x (the actual value), jacobian (the first derivatives) and laplacian 
      
      result = -(
          output[1].laplacian + jnp.sum(output[1].jacobian.dense_array ** 2) #note inverse mass is already included in the jacobian**2 and laplacian
      ) / 2.0
      if complex_output:
        result -= 0.5j * output[0].laplacian
        result += 0.5 * jnp.sum(output[0].jacobian.dense_array ** 2)
        result -= 1.0j * jnp.sum(
            output[0].jacobian.dense_array * output[1].jacobian.dense_array #dense_array in the sense it doesn't throw away 0's, so outputs all du/dr_i
        )
      return result # -1/2 * sum_i[(1/m_i) * d_i^2(phi)/phi]
      
    return _lapl_over_f_folx


  else:
    raise NotImplementedError(
        f'Laplacian method {laplacian_method} not implemented.'
    )

  


def single_species_moire_potential(
    coords: jnp.ndarray,
    harmonic_gvectors: geometry.Array,
    amplitude: ScalarOrSequence,
    phase: ScalarOrSequence = 0.0,
    offset: Sequence[float] | geometry.Array = (0.0, 0.0),
) -> jnp.ndarray:
  r"""Evaluates the single- or multi-shell moire potential for one carrier layer.

  V(r) = 2V_a sum(m from 1 to 3) cos(g_m . (r-r_0_a) + phi_a)

  where ``g_1, g_2, g_3`` are the three C3-related first-shell moire reciprocal
  lattice vectors satisfying ``g_1 + g_2 + g_3 = 0``.
  a = e or h
  r_0_a (offset) shifts the whole potential pattern in real space
  phi_a is a common phase 
  
  Can also be generalized to multi-shell potentials.

  Args:
    coords: Particle coordinates in the layer, shape ``(n_particles, 2)``.
    harmonic_gvectors: Shape ``(3, 2)`` (single shell) or
      ``(num_shells, 3, 2)`` (multi-shell) array of C3 harmonic reciprocal
      vectors. If ``amplitude`` has multiple shells and ``harmonic_gvectors``
      has shape ``(3, 2)``, higher shells are constructed automatically from
      the first-shell triad via ``geometry.moire_harmonic_shells_from_first_shell``.
    amplitude: Scalar float or 1D sequence/array ``(V_{alpha,1}, ..., V_{alpha,S})``
      of shell amplitudes in Hartree (signed).
    phase: Scalar float or 1D sequence/array ``(phi_{alpha,1}, ..., phi_{alpha,S})``
      of shell phases in radians.
    offset: Spatial shift ``r_{0,alpha}`` in Cartesian Bohr coordinates.

  Returns:
    Scalar JAX array (i.e. just a single number) giving ``sum_i V_alpha(r_i)``.
  """
  
  if coords.shape[0] == 0:
    return jnp.asarray(0.0, dtype=coords.dtype)
  dtype = coords.dtype
  v_arr = jnp.atleast_1d(jnp.asarray(amplitude, dtype=dtype))
  phi_arr = jnp.atleast_1d(jnp.asarray(phase, dtype=dtype))
  if v_arr.ndim != 1 or phi_arr.ndim != 1:
    raise ValueError(
        'amplitude and phase in single_species_moire_potential must be '
        f'scalars or 1D sequences, got shapes {v_arr.shape} and {phi_arr.shape}.'
    )
  num_shells = int(v_arr.shape[0])
  if phi_arr.shape[0] == 1 and num_shells > 1:
    phi_arr = jnp.broadcast_to(phi_arr, (num_shells,))
  elif phi_arr.shape[0] != num_shells:
    raise ValueError(
        f'amplitude and phase must have the same number of shells, got '
        f'{num_shells} and {phi_arr.shape[0]}.'
    )

  if not isinstance(amplitude, jax.Array):
    if np.all(np.asarray(amplitude, dtype=np.float64) == 0.0):
      return jnp.asarray(0.0, dtype=dtype)
  
  gvecs = jnp.asarray(harmonic_gvectors, dtype=dtype)
  if gvecs.ndim == 2:
    if gvecs.shape != (3, 2):
      raise ValueError(
          f'2D harmonic_gvectors must have shape (3, 2), got {gvecs.shape}.'
      )
    if num_shells == 1:
      gvecs = gvecs[None, :, :]  # (1, 3, 2)
    else:
      gvecs = jnp.asarray(
          geometry.moire_harmonic_shells_from_first_shell(
              gvecs, num_shells=num_shells
          ),
          dtype=dtype,
      )
  elif gvecs.ndim == 3:
    if gvecs.shape[1:] != (3, 2):
      raise ValueError(
          '3D harmonic_gvectors must have shape (num_shells, 3, 2), got '
          f'{gvecs.shape}.'
      )
    if gvecs.shape[0] < num_shells:
      raise ValueError(
          f'harmonic_gvectors has {gvecs.shape[0]} shells, fewer than '
          f'len(amplitude)={num_shells}.'
      )
    gvecs = gvecs[:num_shells]
  else:
    raise ValueError(
        'harmonic_gvectors must have shape (3, 2) or (num_shells, 3, 2), got '
        f'{gvecs.shape}.'
    )
  r0 = jnp.asarray(offset, dtype=dtype)
  shifted = coords - r0[None, :]  # (n_particles, 2)
  # projections[i, s, m] = (r_i - r_0) . G_m^{(s)}, shape (n_particles, num_shells, 3)
  projections = jnp.einsum('id,smd->ism', shifted, gvecs)
  shell_cos_sum = jnp.sum(
      jnp.cos(projections + phi_arr[None, :, None]), axis=(0, 2)
  )  # (num_shells,)
  return 2.0 * jnp.sum(v_arr * shell_cos_sum)


def anisotropic_single_species_moire_potential(
    coords: jnp.ndarray,
    first_shell_gvectors: geometry.Array,
    amplitude: ScalarOrSequence,
    phase: ScalarOrSequence = 0.0,
    offset: Sequence[float] | geometry.Array = (0.0, 0.0),
) -> jnp.ndarray:
  r"""Evaluates the 1st-shell anisotropic moire potential for one carrier layer.

  Evaluates

  .. math::
      V_\alpha(r) = 2 \sum_{m=1}^3 v_{\alpha,m}
      \cos(G_m \cdot (r - r_{0,\alpha}) + \phi_{\alpha,m}),

  where ``(G_1, G_2, G_3)`` are the three (generally non-equilateral)
  first-shell moire reciprocal lattice vectors satisfying
  ``G_1 + G_2 + G_3 = 0``.

  Args:
    coords: Particle coordinates in the layer, shape ``(n_particles, 2)``.
    first_shell_gvectors: Shape ``(3, 2)`` array containing ``(G_1, G_2, G_3)``
      in ``Bohr^-1``.
    amplitude: Scalar float ``v`` or length-3 sequence ``(v_1, v_2, v_3)`` in
      Hartree.
    phase: Scalar float ``phi`` or length-3 sequence ``(phi_1, phi_2, phi_3)``
      in radians.
    offset: Spatial shift ``r_{0,\alpha}`` in Cartesian Bohr coordinates.

  Returns:
    Scalar JAX array giving ``sum_i V_alpha(r_i)`` in Hartree.
  """
  if coords.shape[0] == 0:
    return jnp.asarray(0.0, dtype=coords.dtype)
  dtype = coords.dtype
  v_raw = jnp.atleast_1d(jnp.asarray(amplitude, dtype=dtype))
  phi_raw = jnp.atleast_1d(jnp.asarray(phase, dtype=dtype))
  if v_raw.ndim != 1 or v_raw.shape[0] not in (1, 3):
    raise ValueError(
        'amplitude in anisotropic_single_species_moire_potential must be a '
        f'scalar or length-3 sequence, got shape {v_raw.shape}.'
    )
  if phi_raw.ndim != 1 or phi_raw.shape[0] not in (1, 3):
    raise ValueError(
        'phase in anisotropic_single_species_moire_potential must be a '
        f'scalar or length-3 sequence, got shape {phi_raw.shape}.'
    )
  v_vec = jnp.broadcast_to(v_raw, (3,))
  phi_vec = jnp.broadcast_to(phi_raw, (3,))
  if not isinstance(amplitude, jax.Array):
    if np.all(np.asarray(amplitude, dtype=np.float64) == 0.0):
      return jnp.asarray(0.0, dtype=dtype)

  gvecs = jnp.asarray(first_shell_gvectors, dtype=dtype)
  if gvecs.shape != (3, 2):
    raise ValueError(
        'first_shell_gvectors must have shape (3, 2), got '
        f'{gvecs.shape}.'
    )
  r0 = jnp.asarray(offset, dtype=dtype)
  shifted = coords - r0[None, :]  # (n_particles, 2)
  projections = jnp.einsum('id,md->im', shifted, gvecs)  # (n_particles, 3)
  harmonic_cos_sum = jnp.sum(
      jnp.cos(projections + phi_vec[None, :]), axis=0
  )  # (3,)
  return 2.0 * jnp.sum(v_vec * harmonic_cos_sum)


def fourier_single_species_moire_potential(
    coords: jnp.ndarray,
    gvectors: geometry.Array,
    amplitudes: Sequence[float] | geometry.Array,
    phases: Optional[Sequence[float] | geometry.Array] = None,
    offset: Sequence[float] | geometry.Array = (0.0, 0.0),
    constant: float = 0.0,
) -> jnp.ndarray:
  r"""Evaluates a general multi-harmonic 2D Fourier cosine moire potential.

  Evaluates

  .. math::
      V_\alpha(r) = V_{\alpha,0} + \sum_{k=1}^M A_{\alpha,k}
      \cos(g_{\alpha,k} \cdot (r - r_{0,\alpha}) + \phi_{\alpha,k}),

  summed over all particles in layer ``\alpha``.

  Args:
    coords: Particle coordinates in the layer, shape ``(n_particles, 2)``.
    gvectors: Shape ``(M, 2)`` array of reciprocal wavevectors in ``Bohr^-1``.
    amplitudes: Length-``M`` sequence/array of cosine amplitudes ``A_k`` in
      Hartree.
    phases: Optional scalar or length-``M`` sequence/array of phases ``\phi_k``
      in radians (defaults to ``0.0``).
    offset: Spatial shift ``r_{0,\alpha}`` in Cartesian Bohr coordinates.
    constant: Optional per-particle constant potential offset ``V_{\alpha,0}``
      in Hartree (e.g. relative valley mean offset ``\bar{V}_a - \bar{V}_0``).

  Returns:
    Scalar JAX array giving ``sum_i V_alpha(r_i)`` in Hartree.
  """
  n_particles = coords.shape[0]
  if n_particles == 0:
    return jnp.asarray(0.0, dtype=coords.dtype)
  dtype = coords.dtype
  const_term = jnp.asarray(float(constant) * float(n_particles), dtype=dtype)
  amps_arr = jnp.atleast_1d(jnp.asarray(amplitudes, dtype=dtype))
  if amps_arr.ndim != 1 or amps_arr.shape[0] < 1:
    raise ValueError(
        'amplitudes in fourier_single_species_moire_potential must be a '
        f'non-empty 1D sequence, got shape {amps_arr.shape}.'
    )
  if not isinstance(amplitudes, jax.Array):
    if np.all(np.asarray(amplitudes, dtype=np.float64) == 0.0):
      return const_term
  m_modes = int(amps_arr.shape[0])
  gvecs = jnp.asarray(gvectors, dtype=dtype)
  if gvecs.shape != (m_modes, 2):
    raise ValueError(
        f'gvectors shape {gvecs.shape} must be ({m_modes}, 2) matching '
        'amplitudes.'
    )
  if phases is None:
    phi_vec = jnp.zeros((m_modes,), dtype=dtype)
  else:
    phi_raw = jnp.atleast_1d(jnp.asarray(phases, dtype=dtype))
    if phi_raw.ndim != 1 or phi_raw.shape[0] not in (1, m_modes):
      raise ValueError(
          f'phases shape {phi_raw.shape} must be (1,) or ({m_modes},).'
      )
    phi_vec = jnp.broadcast_to(phi_raw, (m_modes,))
  r0 = jnp.asarray(offset, dtype=dtype)
  shifted = coords - r0[None, :]  # (n_particles, 2)
  projections = jnp.einsum('id,kd->ik', shifted, gvecs)  # (n_particles, M)
  mode_cos_sum = jnp.sum(
      jnp.cos(projections + phi_vec[None, :]), axis=0
  )  # (M,)
  return const_term + jnp.sum(amps_arr * mode_cos_sum)


def _prepare_fourier_layer_inputs(
    layer: str,
    sim_lat: np.ndarray,
    fourier_gvectors: Optional[geometry.Array],
    fourier_amps: Optional[Sequence[float] | geometry.Array],
    fourier_phases: Optional[ScalarOrSequence],
    gvector_units: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
  """Validates optional ``(M, 2)`` Fourier expansion inputs for one layer."""
  if fourier_gvectors is None and fourier_amps is None:
    return None, None, None
  if fourier_gvectors is None or fourier_amps is None:
    raise ValueError(
        f'Both fourier_gvectors_{layer} and fourier_amps_{layer} must be '
        'provided together.'
    )
  g_bohr = geometry.validate_fourier_gvectors(
      fourier_gvectors,
      gvector_units=gvector_units,
      name=f'fourier_gvectors_{layer}',
  )
  amps = np.atleast_1d(np.asarray(fourier_amps, dtype=np.float64))
  if amps.ndim != 1 or not np.all(np.isfinite(amps)):
    raise ValueError(f'fourier_amps_{layer} must be a finite 1D sequence.')
  if g_bohr.shape[0] != amps.size:
    raise ValueError(
        f'fourier_gvectors_{layer} row count ({g_bohr.shape[0]}) must match '
        f'len(fourier_amps_{layer}) ({amps.size}).'
    )
  if fourier_phases is None:
    phases = np.zeros(amps.size, dtype=np.float64)
  else:
    p_arr = np.atleast_1d(np.asarray(fourier_phases, dtype=np.float64))
    if p_arr.ndim != 1 or not np.all(np.isfinite(p_arr)):
      raise ValueError(f'fourier_phases_{layer} must be finite.')
    if p_arr.size == 1:
      phases = np.broadcast_to(p_arr, (amps.size,)).copy()
    elif p_arr.size == amps.size:
      phases = p_arr.copy()
    else:
      raise ValueError(
          f'len(fourier_phases_{layer}) ({p_arr.size}) must be 1 or match '
          f'len(fourier_amps_{layer}) ({amps.size}).'
      )
  if np.any(amps != 0.0):
    geometry.validate_fourier_gvectors_commensurate(g_bohr, sim_lat)
  return g_bohr, amps, phases


def _make_anisotropic_moire_potential(
    n_e: int,
    n_h: int,
    sim_lat: np.ndarray,
    lat_e: geometry.Array,
    lat_h: geometry.Array,
    v_e: ScalarOrSequence,
    v_h: ScalarOrSequence,
    phi_e: ScalarOrSequence,
    phi_h: ScalarOrSequence,
    offset_e_arr: np.ndarray,
    offset_h_arr: np.ndarray,
    moire_gvectors: Optional[geometry.Array],
    moire_gvectors_e: Optional[geometry.Array],
    moire_gvectors_h: Optional[geometry.Array],
    gvector_units: str,
    fourier_gvectors_e: Optional[geometry.Array] = None,
    fourier_amps_e: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_e: Optional[ScalarOrSequence] = None,
    fourier_const_e: float = 0.0,
    fourier_gvectors_h: Optional[geometry.Array] = None,
    fourier_amps_h: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_h: Optional[ScalarOrSequence] = None,
    fourier_const_h: float = 0.0,
    n_q3: int = 0,
    offset_q3_arr: Optional[np.ndarray] = None,
    fourier_gvectors_q3: Optional[geometry.Array] = None,
    fourier_amps_q3: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_q3: Optional[ScalarOrSequence] = None,
    fourier_const_q3: float = 0.0,
    lat_q3: Optional[geometry.Array] = None,
    v_q3: ScalarOrSequence = 0.0,
    phi_q3: ScalarOrSequence = 0.0,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
  """Builds anisotropic (1st-shell and/or multi-harmonic Fourier) moire potential."""
  fc_e = float(fourier_const_e)
  fc_h = float(fourier_const_h)
  fc_q3 = float(fourier_const_q3)
  if not (np.isfinite(fc_e) and np.isfinite(fc_h) and np.isfinite(fc_q3)):
    raise ValueError(
        'fourier_const_e, fourier_const_h, and fourier_const_q3 must be finite.'
    )
  offset_q3_use = (
      np.zeros((2,), dtype=np.float64)
      if offset_q3_arr is None
      else np.asarray(offset_q3_arr, dtype=np.float64)
  )
  if offset_q3_use.shape != (2,):
    raise ValueError(
        f'offset_q3 must have shape (2,), got {offset_q3_use.shape}.'
    )
  v_e_vec, phi_e_vec = resolve_anisotropic_moire_potential_params(v_e, phi_e)
  v_h_vec, phi_h_vec = resolve_anisotropic_moire_potential_params(v_h, phi_h)
  v_q3_vec, phi_q3_vec = resolve_anisotropic_moire_potential_params(
      v_q3, phi_q3
  )
  fg_e, fa_e, fp_e = _prepare_fourier_layer_inputs(
      'e', sim_lat, fourier_gvectors_e, fourier_amps_e, fourier_phases_e, gvector_units
  )
  fg_h, fa_h, fp_h = _prepare_fourier_layer_inputs(
      'h', sim_lat, fourier_gvectors_h, fourier_amps_h, fourier_phases_h, gvector_units
  )
  fg_q3, fa_q3, fp_q3 = _prepare_fourier_layer_inputs(
      'q3', sim_lat, fourier_gvectors_q3, fourier_amps_q3, fourier_phases_q3, gvector_units
  )
  has_v1_e = bool(np.any(v_e_vec != 0.0))
  has_v1_h = bool(np.any(v_h_vec != 0.0))
  has_v1_q3 = bool(np.any(v_q3_vec != 0.0))
  has_f_e = bool((fa_e is not None and np.any(fa_e != 0.0)) or fc_e != 0.0)
  has_f_h = bool((fa_h is not None and np.any(fa_h != 0.0)) or fc_h != 0.0)
  has_v_e = has_v1_e or has_f_e
  has_v_h = has_v1_h or has_f_h

  g_gen = (
      geometry.validate_anisotropic_gvectors(
          moire_gvectors, gvector_units=gvector_units
      )
      if moire_gvectors is not None
      else None
  )
  g_e = (
      geometry.validate_anisotropic_gvectors(
          moire_gvectors_e, gvector_units=gvector_units
      )
      if moire_gvectors_e is not None
      else None
  )
  g_h = (
      geometry.validate_anisotropic_gvectors(
          moire_gvectors_h, gvector_units=gvector_units
      )
      if moire_gvectors_h is not None
      else None
  )
  if g_gen is not None:
    if has_v_e and has_v_h:
      if g_e is not None and not np.allclose(g_gen, g_e):
        raise ValueError('Conflicting moire_gvectors and moire_gvectors_e.')
      if g_h is not None and not np.allclose(g_gen, g_h):
        raise ValueError('Conflicting moire_gvectors and moire_gvectors_h.')
      if g_e is None:
        g_e = g_gen
      if g_h is None:
        g_h = g_gen
    elif has_v_e or (not has_v_h and g_e is not None):
      if g_e is not None and not np.allclose(g_gen, g_e):
        raise ValueError('Conflicting moire_gvectors and moire_gvectors_e.')
      g_e = g_gen
    else:
      if g_h is not None and not np.allclose(g_gen, g_h):
        raise ValueError('Conflicting moire_gvectors and moire_gvectors_h.')
      g_h = g_gen

  if has_v1_e:
    if g_e is None:
      geometry.validate_commensurate(lat_e, sim_lat)
      g_e = np.asarray(
          geometry.anisotropic_first_shell_gvectors(lat_e), dtype=np.float64
      )
    geometry.validate_gvectors_commensurate(g_e, sim_lat)
  else:
    g_e = np.zeros((3, 2), dtype=np.float64)

  if has_v1_h:
    if g_h is None:
      geometry.validate_commensurate(lat_h, sim_lat)
      g_h = np.asarray(
          geometry.anisotropic_first_shell_gvectors(lat_h), dtype=np.float64
      )
    geometry.validate_gvectors_commensurate(g_h, sim_lat)
  else:
    g_h = np.zeros((3, 2), dtype=np.float64)

  if has_v1_q3:
    lat_q3_use = sim_lat if lat_q3 is None else lat_q3
    geometry.validate_commensurate(lat_q3_use, sim_lat)
    g_q3 = np.asarray(
        geometry.anisotropic_first_shell_gvectors(lat_q3_use), dtype=np.float64
    )
    geometry.validate_gvectors_commensurate(g_q3, sim_lat)
  else:
    g_q3 = np.zeros((3, 2), dtype=np.float64)

  def moire_potential_fn(positions: jnp.ndarray) -> jnp.ndarray:
    coords = jnp.reshape(positions, (n_e + n_h + n_q3, 2))
    pos_e = coords[:n_e]
    pos_h = coords[n_e : n_e + n_h]
    pot_e = anisotropic_single_species_moire_potential(
        pos_e,
        g_e,
        amplitude=v_e_vec,
        phase=phi_e_vec,
        offset=offset_e_arr,
    )
    if fg_e is not None and fa_e is not None:
      pot_e = pot_e + fourier_single_species_moire_potential(
          pos_e,
          fg_e,
          amplitudes=fa_e,
          phases=fp_e,
          offset=offset_e_arr,
          constant=fc_e,
      )
    elif fc_e != 0.0:
      pot_e = pot_e + jnp.asarray(fc_e * float(n_e), dtype=positions.dtype)
    pot_h = anisotropic_single_species_moire_potential(
        pos_h,
        g_h,
        amplitude=v_h_vec,
        phase=phi_h_vec,
        offset=offset_h_arr,
    )
    if fg_h is not None and fa_h is not None:
      pot_h = pot_h + fourier_single_species_moire_potential(
          pos_h,
          fg_h,
          amplitudes=fa_h,
          phases=fp_h,
          offset=offset_h_arr,
          constant=fc_h,
      )
    elif fc_h != 0.0:
      pot_h = pot_h + jnp.asarray(fc_h * float(n_h), dtype=positions.dtype)
    if n_q3 == 0 and not has_v1_q3 and fg_q3 is None and fc_q3 == 0.0:
      return pot_e + pot_h
    pos_q3 = coords[n_e + n_h :]
    pot_q3 = anisotropic_single_species_moire_potential(
        pos_q3,
        g_q3,
        amplitude=v_q3_vec,
        phase=phi_q3_vec,
        offset=offset_q3_use,
    )
    if fg_q3 is not None and fa_q3 is not None:
      pot_q3 = pot_q3 + fourier_single_species_moire_potential(
          pos_q3,
          fg_q3,
          amplitudes=fa_q3,
          phases=fp_q3,
          offset=offset_q3_use,
          constant=fc_q3,
      )
    elif fc_q3 != 0.0:
      pot_q3 = pot_q3 + jnp.asarray(fc_q3 * float(n_q3), dtype=positions.dtype)
    elif not has_v1_q3:
      return pot_e + pot_h
    return pot_e + pot_h + pot_q3

  return moire_potential_fn


def make_moire_potential(
    nspins: Sequence[int],
    simulation_lattice: geometry.Array,
    moire_lattice: Optional[geometry.Array] = None,
    moire_lattice_e: Optional[geometry.Array] = None,
    moire_lattice_h: Optional[geometry.Array] = None,
    v_e: ScalarOrSequence = 0.0,
    v_h: ScalarOrSequence = 0.0,
    phi_e: ScalarOrSequence = 0.0,
    phi_h: ScalarOrSequence = 0.0,
    offset_e: Sequence[float] | geometry.Array = (0.0, 0.0),
    offset_h: Sequence[float] | geometry.Array = (0.0, 0.0),
    anisotropic: bool = False,
    moire_gvectors: Optional[geometry.Array] = None,
    moire_gvectors_e: Optional[geometry.Array] = None,
    moire_gvectors_h: Optional[geometry.Array] = None,
    gvector_units: str = 'bohr^-1',
    fourier_gvectors_e: Optional[geometry.Array] = None,
    fourier_amps_e: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_e: Optional[ScalarOrSequence] = None,
    fourier_const_e: float = 0.0,
    fourier_gvectors_h: Optional[geometry.Array] = None,
    fourier_amps_h: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_h: Optional[ScalarOrSequence] = None,
    fourier_const_h: float = 0.0,
    fourier_gvectors_q2: Optional[geometry.Array] = None,
    fourier_amps_q2: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_q2: Optional[ScalarOrSequence] = None,
    fourier_const_q2: float = 0.0,
    offset_q3: Sequence[float] | geometry.Array = (0.0, 0.0),
    fourier_gvectors_q3: Optional[geometry.Array] = None,
    fourier_amps_q3: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_q3: Optional[ScalarOrSequence] = None,
    fourier_const_q3: float = 0.0,
    v_q3: ScalarOrSequence = 0.0,
    phi_q3: ScalarOrSequence = 0.0,
    moire_lattice_q3: Optional[geometry.Array] = None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
  """Builds a callable evaluating the electron + hole (or multi-block) moire potential energy.

  Validates that all active primitive moire lattices are commensurate with
  ``simulation_lattice``.

  Args:
    nspins: Tuple of particle counts (2, 3, 4, or 6 spin/valley/species
      channels).
    simulation_lattice: Shape ``(2, 2)`` simulation supercell matrix (columns).
    moire_lattice: Default ``(2, 2)`` primitive moire lattice (columns) shared
      by all blocks if per-block lattices are not given.
    moire_lattice_e: Optional ``(2, 2)`` primitive moire lattice for block 0.
    moire_lattice_h: Optional ``(2, 2)`` primitive moire lattice for block 1.
    v_e: Block-0 moire potential amplitude in Hartree.
    v_h: Block-1 moire potential amplitude in Hartree.
    phi_e: Block-0 moire phase in radians.
    phi_h: Block-1 moire phase in radians.
    offset_e: Block-0 moire spatial offset ``(x_0, y_0)`` in Bohr.
    offset_h: Block-1 moire spatial offset ``(x_0, y_0)`` in Bohr.
    anisotropic: If ``True``, enables anisotropic first-shell / multi-harmonic
      Fourier moire potentials (including optional 3-valley Q3 support).
    moire_gvectors: Optional ``(3, 2)`` first-shell reciprocal triad for the
      active moire layer (requires ``anisotropic=True``).
    moire_gvectors_e: Optional ``(3, 2)`` block-0 first-shell reciprocal triad.
    moire_gvectors_h: Optional ``(3, 2)`` block-1 first-shell reciprocal triad.
    gvector_units: Units of ``moire_gvectors*`` (``'bohr^-1'``, ``'nm^-1'``, or
      ``'angstrom^-1'``).
    offset_q3: Block-2 (Q3 / third species) moire spatial offset ``(x_0, y_0)``
      in Bohr.
    fourier_gvectors_q3: Optional ``(M, 2)`` Q3 Fourier reciprocal wavevectors.
    fourier_amps_q3: Optional length-``M`` Q3 Fourier cosine amplitudes (Ha).
    fourier_phases_q3: Optional Q3 Fourier cosine phases (radians).
    fourier_const_q3: Optional per-particle Q3 constant potential offset (Ha).
    v_q3: Block-2 moire potential amplitude in Hartree.
    phi_q3: Block-2 moire phase in radians.
    moire_lattice_q3: Optional ``(2, 2)`` primitive moire lattice for block 2.

  Returns:
    Callable ``moire_fn(positions) -> scalar`` returning total moire potential
    energy in Hartree.
  """
  block_counts = geometry.carrier_block_counts(nspins)
  if len(block_counts) == 2:
    n_e, n_h = block_counts
    n_q3 = 0
  elif len(block_counts) == 3:
    n_e, n_h, n_q3 = block_counts
  else:
    raise ValueError(
        'make_moire_potential supports 2 or 3 carrier blocks '
        f'(2, 3, 4, or 6 spin channels), got {len(block_counts)} blocks from '
        f'nspins={nspins}.'
    )
  sim_lat = geometry.validate_lattice_2d(
      simulation_lattice, name='simulation_lattice'
  )

  # So by default one supercell is just one moire unit cell
  default_moire = sim_lat if moire_lattice is None else moire_lattice
  lat_e = default_moire if moire_lattice_e is None else moire_lattice_e
  lat_h = default_moire if moire_lattice_h is None else moire_lattice_h
  lat_q3 = default_moire if moire_lattice_q3 is None else moire_lattice_q3

  offset_e_arr = np.asarray(offset_e, dtype=np.float64)
  offset_h_arr = np.asarray(offset_h, dtype=np.float64)
  offset_q3_arr = np.asarray(offset_q3, dtype=np.float64)
  if (
      offset_e_arr.shape != (2,)
      or offset_h_arr.shape != (2,)
      or offset_q3_arr.shape != (2,)
  ):
    raise ValueError(
        'offset_e, offset_h, and offset_q3 must have shape (2,), got '
        f'{offset_e_arr.shape}, {offset_h_arr.shape}, and '
        f'{offset_q3_arr.shape}.'
    )

  if (
      fourier_gvectors_q2 is not None
      or fourier_amps_q2 is not None
      or fourier_phases_q2 is not None
      or float(fourier_const_q2) != 0.0
  ):
    if (
        fourier_gvectors_h is not None
        or fourier_amps_h is not None
        or fourier_phases_h is not None
        or float(fourier_const_h) != 0.0
    ):
      raise ValueError(
          'Specify either fourier_*_h or fourier_*_q2 for the second carrier '
          'block, not both.'
      )
    fourier_gvectors_h = fourier_gvectors_q2
    fourier_amps_h = fourier_amps_q2
    fourier_phases_h = fourier_phases_q2
    fourier_const_h = fourier_const_q2

  if not anisotropic:
    if (
        moire_gvectors is not None
        or moire_gvectors_e is not None
        or moire_gvectors_h is not None
        or fourier_gvectors_e is not None
        or fourier_gvectors_h is not None
        or fourier_gvectors_q3 is not None
        or fourier_amps_e is not None
        or fourier_amps_h is not None
        or fourier_amps_q3 is not None
        or fourier_phases_q3 is not None
        or float(fourier_const_e) != 0.0
        or float(fourier_const_h) != 0.0
        or float(fourier_const_q3) != 0.0
        or gvector_units.strip().lower().replace(' ', '')
        not in ('bohr^-1', 'bohr**-1', '1/bohr', 'bohr_inv', 'au', 'a.u.')
    ):
      raise ValueError(
          'moire_gvectors, fourier_*_e/h/q2/q3, and non-default gvector_units '
          'require anisotropic=True.'
      )
    v_e_arr, phi_e_arr = resolve_moire_potential_params(v_e, phi_e)
    v_h_arr, phi_h_arr = resolve_moire_potential_params(v_h, phi_h)
    v_q3_arr, phi_q3_arr = resolve_moire_potential_params(v_q3, phi_q3)

    if np.any(v_e_arr != 0.0):
      geometry.validate_commensurate(lat_e, sim_lat)
      gvecs_e = np.asarray(
          geometry.moire_harmonic_shells(lat_e, num_shells=len(v_e_arr)),
          dtype=np.float64,
      )
    else:
      gvecs_e = np.zeros((len(v_e_arr), 3, 2), dtype=np.float64)

    if np.any(v_h_arr != 0.0):
      geometry.validate_commensurate(lat_h, sim_lat)
      gvecs_h = np.asarray(
          geometry.moire_harmonic_shells(lat_h, num_shells=len(v_h_arr)),
          dtype=np.float64,
      )
    else:
      gvecs_h = np.zeros((len(v_h_arr), 3, 2), dtype=np.float64)

    has_v_q3 = bool(np.any(v_q3_arr != 0.0))
    if has_v_q3:
      geometry.validate_commensurate(lat_q3, sim_lat)
      gvecs_q3 = np.asarray(
          geometry.moire_harmonic_shells(lat_q3, num_shells=len(v_q3_arr)),
          dtype=np.float64,
      )
    else:
      gvecs_q3 = np.zeros((len(v_q3_arr), 3, 2), dtype=np.float64)

    def moire_potential_fn(positions: jnp.ndarray) -> jnp.ndarray:
      coords = jnp.reshape(positions, (n_e + n_h + n_q3, 2))
      pos_e = coords[:n_e]
      pos_h = coords[n_e : n_e + n_h]
      pot_e = single_species_moire_potential(
          pos_e,
          gvecs_e,
          amplitude=v_e_arr,
          phase=phi_e_arr,
          offset=offset_e_arr,
      )
      pot_h = single_species_moire_potential(
          pos_h,
          gvecs_h,
          amplitude=v_h_arr,
          phase=phi_h_arr,
          offset=offset_h_arr,
      )
      if n_q3 == 0 or not has_v_q3:
        return pot_e + pot_h
      pos_q3 = coords[n_e + n_h :]
      pot_q3 = single_species_moire_potential(
          pos_q3,
          gvecs_q3,
          amplitude=v_q3_arr,
          phase=phi_q3_arr,
          offset=offset_q3_arr,
      )
      return pot_e + pot_h + pot_q3

    return moire_potential_fn

  return _make_anisotropic_moire_potential(
      n_e=n_e,
      n_h=n_h,
      sim_lat=sim_lat,
      lat_e=lat_e,
      lat_h=lat_h,
      v_e=v_e,
      v_h=v_h,
      phi_e=phi_e,
      phi_h=phi_h,
      offset_e_arr=offset_e_arr,
      offset_h_arr=offset_h_arr,
      moire_gvectors=moire_gvectors,
      moire_gvectors_e=moire_gvectors_e,
      moire_gvectors_h=moire_gvectors_h,
      gvector_units=gvector_units,
      fourier_gvectors_e=fourier_gvectors_e,
      fourier_amps_e=fourier_amps_e,
      fourier_phases_e=fourier_phases_e,
      fourier_const_e=fourier_const_e,
      fourier_gvectors_h=fourier_gvectors_h,
      fourier_amps_h=fourier_amps_h,
      fourier_phases_h=fourier_phases_h,
      fourier_const_h=fourier_const_h,
      n_q3=n_q3,
      offset_q3_arr=offset_q3_arr,
      fourier_gvectors_q3=fourier_gvectors_q3,
      fourier_amps_q3=fourier_amps_q3,
      fourier_phases_q3=fourier_phases_q3,
      fourier_const_q3=fourier_const_q3,
      lat_q3=lat_q3,
      v_q3=v_q3,
      phi_q3=phi_q3,
  )


def _validate_q3_mass_tensor(
    anisotropic: bool,
    mass_tensor_q3: Optional[geometry.Array],
) -> Optional[np.ndarray]:
  """Validates optional Q3 2x2 SPD mass tensor."""
  if mass_tensor_q3 is None:
    return None
  if not anisotropic:
    raise ValueError('mass_tensor_q3 requires anisotropic=True.')
  return geometry.validate_mass_tensor_2d(
      mass_tensor_q3, name='mass_tensor_q3'
  )


def _resolve_local_energy_mass_tensors(
    anisotropic: bool,
    v_e: ScalarOrSequence,
    v_h: ScalarOrSequence,
    moire_gvectors_e: Optional[geometry.Array],
    moire_gvectors_h: Optional[geometry.Array],
    mass_tensor: Optional[geometry.Array],
    mass_tensor_e: Optional[geometry.Array],
    mass_tensor_h: Optional[geometry.Array],
    fourier_amps_e: Optional[Sequence[float] | geometry.Array] = None,
    fourier_amps_h: Optional[Sequence[float] | geometry.Array] = None,
    mass_tensor_q2: Optional[geometry.Array] = None,
    fourier_amps_q2: Optional[Sequence[float] | geometry.Array] = None,
    mass_tensor_q3: Optional[geometry.Array] = None,
    fourier_amps_q3: Optional[Sequence[float] | geometry.Array] = None,
    fourier_const_q3: float = 0.0,
    v_q3: ScalarOrSequence = 0.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
  """Validates and routes carrier mass tensors for ``local_energy``."""
  if not anisotropic:
    if (
        mass_tensor is not None
        or mass_tensor_e is not None
        or mass_tensor_h is not None
        or mass_tensor_q2 is not None
        or mass_tensor_q3 is not None
    ):
      raise ValueError(
          'mass_tensor, mass_tensor_e, mass_tensor_h, mass_tensor_q2, and '
          'mass_tensor_q3 require anisotropic=True.'
      )
    return None, None

  eff_fa_h = fourier_amps_q2 if fourier_amps_q2 is not None else fourier_amps_h
  has_v_e = bool(np.any(np.asarray(v_e, dtype=np.float64) != 0.0)) or bool(
      fourier_amps_e is not None
      and np.any(np.asarray(fourier_amps_e, dtype=np.float64) != 0.0)
  )
  has_v_h = bool(np.any(np.asarray(v_h, dtype=np.float64) != 0.0)) or bool(
      eff_fa_h is not None
      and np.any(np.asarray(eff_fa_h, dtype=np.float64) != 0.0)
  )
  has_v_q3 = (
      bool(np.any(np.asarray(v_q3, dtype=np.float64) != 0.0))
      or bool(
          fourier_amps_q3 is not None
          and np.any(np.asarray(fourier_amps_q3, dtype=np.float64) != 0.0)
      )
      or (float(fourier_const_q3) != 0.0)
  )

  mt_gen = (
      geometry.validate_mass_tensor_2d(mass_tensor, name='mass_tensor')
      if mass_tensor is not None
      else None
  )
  mt_e = (
      geometry.validate_mass_tensor_2d(mass_tensor_e, name='mass_tensor_e')
      if mass_tensor_e is not None
      else None
  )
  mt_h = (
      geometry.validate_mass_tensor_2d(mass_tensor_h, name='mass_tensor_h')
      if mass_tensor_h is not None
      else None
  )
  if mass_tensor_q2 is not None:
    mt_q2 = geometry.validate_mass_tensor_2d(
        mass_tensor_q2, name='mass_tensor_q2'
    )
    if mt_h is not None and not np.allclose(mt_h, mt_q2):
      raise ValueError('Conflicting mass_tensor_h and mass_tensor_q2.')
    mt_h = mt_q2

  if mt_gen is not None:
    if has_v_q3 or (has_v_e and has_v_h):
      raise ValueError(
          'Ambiguous generic mass_tensor when multiple or Q3 carrier blocks '
          'have active potentials; specify mass_tensor_e, '
          'mass_tensor_h/mass_tensor_q2, and mass_tensor_q3 explicitly.'
      )
    if has_v_e or (not has_v_h and moire_gvectors_e is not None):
      if mt_e is not None and not np.allclose(mt_gen, mt_e):
        raise ValueError('Conflicting mass_tensor and mass_tensor_e.')
      mt_e = mt_gen
    elif has_v_h or moire_gvectors_h is not None:
      if mt_h is not None and not np.allclose(mt_gen, mt_h):
        raise ValueError('Conflicting mass_tensor and mass_tensor_h.')
      mt_h = mt_gen
    elif mt_e is not None and mt_h is None:
      if not np.allclose(mt_gen, mt_e):
        raise ValueError('Conflicting mass_tensor and mass_tensor_e.')
    elif mt_h is not None and mt_e is None:
      if not np.allclose(mt_gen, mt_h):
        raise ValueError('Conflicting mass_tensor and mass_tensor_h.')
    else:
      raise ValueError(
          'Ambiguous generic mass_tensor when both v_e == 0 and v_h == 0; '
          'specify mass_tensor_e or mass_tensor_h (or non-zero v_e / v_h).'
      )
  return mt_e, mt_h


_VALID_INTERACTION_TYPES = ('coulomb', 'rytova_keldysh', 'rk', 'two_sheet_rk')


def _validate_nonneg_float(value: object, name: str) -> float:
  """Validates that ``value`` is a finite non-negative float (not bool)."""
  if isinstance(value, (bool, np.bool_)):
    raise ValueError(f'{name} must be a non-negative float, got {value!r}.')
  try:
    fval = float(value)  # type: ignore[arg-type]
  except (TypeError, ValueError) as exc:
    raise ValueError(
        f'{name} must be a non-negative float, got {value!r}.'
    ) from exc
  if not np.isfinite(fval) or fval < 0.0:
    raise ValueError(f'{name} must be finite and >= 0, got {value!r}.')
  return fval


def _validate_pair_nonneg_floats(
    values: object, name: str
) -> Tuple[float, float]:
  """Validates a length-2 sequence of finite non-negative floats."""
  if isinstance(values, (str, bytes)) or not hasattr(values, '__len__'):
    raise ValueError(f'{name} must be a length-2 sequence, got {values!r}.')
  seq = list(values)  # type: ignore[arg-type]
  if len(seq) != 2:
    raise ValueError(f'{name} must have length 2, got {values!r}.')
  return (
      _validate_nonneg_float(seq[0], f'{name}[0]'),
      _validate_nonneg_float(seq[1], f'{name}[1]'),
  )


def _resolve_interaction_config(
    interaction_type: str,
    intralayer: bool,
    interlayer_distance: float,
    dielectric_constant: float,
    screening_length: float,
    screening_lengths: Optional[Sequence[float]],
    r_star: Optional[float],
    r_stars: Optional[Sequence[float]],
    rk_ewald_gmax: int,
    rk_rc_fraction: float,
    block_layers: Optional[Sequence[int]] = None,
) -> Tuple[str, float, Optional[Tuple[float, float]]]:
  """Validates and resolves interaction kernel type and RK screening lengths."""
  if not isinstance(interaction_type, str):
    raise ValueError(
        f'interaction_type must be a string in {_VALID_INTERACTION_TYPES}, '
        f'got {interaction_type!r}.'
    )
  interaction_key = interaction_type.strip().lower()
  if interaction_key not in _VALID_INTERACTION_TYPES:
    raise ValueError(
        f'Unsupported interaction_type={interaction_type!r}. '
        f'Expected one of {_VALID_INTERACTION_TYPES}.'
    )

  if isinstance(dielectric_constant, (bool, np.bool_)):
    raise ValueError(
        'dielectric_constant must be a positive float, got '
        f'{dielectric_constant!r}.'
    )
  eps_val = float(dielectric_constant)
  if not np.isfinite(eps_val) or eps_val <= 0.0:
    raise ValueError(
        f'dielectric_constant must be finite and > 0, got '
        f'{dielectric_constant!r}.'
    )

  d_val = _validate_nonneg_float(interlayer_distance, 'interlayer_distance')
  is_intralayer = bool(intralayer)
  if is_intralayer and d_val != 0.0 and block_layers is None:
    raise ValueError(
        'intralayer=True requires interlayer_distance == 0.0 unless explicit '
        'all-zero block_layers are provided, '
        f'got interlayer_distance={interlayer_distance!r}.'
    )

  r0_val = _validate_nonneg_float(screening_length, 'screening_length')
  if r_star is not None:
    r_star_val = _validate_nonneg_float(r_star, 'r_star')
    if r0_val > 0.0:
      raise ValueError(
          'Specify at most one of screening_length > 0 or r_star, not both '
          f'(got screening_length={screening_length!r}, r_star={r_star!r}).'
      )
    r0_val = r_star_val / eps_val

  resolved_r0s: Optional[Tuple[float, float]] = None
  if screening_lengths is not None:
    resolved_r0s = _validate_pair_nonneg_floats(
        screening_lengths, 'screening_lengths'
    )
  if r_stars is not None:
    if resolved_r0s is not None:
      raise ValueError(
          'Specify at most one of screening_lengths or r_stars, not both.'
      )
    rs0, rs1 = _validate_pair_nonneg_floats(r_stars, 'r_stars')
    resolved_r0s = (rs0 / eps_val, rs1 / eps_val)

  if resolved_r0s is not None and (r0_val > 0.0 or r_star is not None):
    raise ValueError(
        'Specify either scalar screening_length/r_star or per-sheet '
        'screening_lengths/r_stars, not both.'
    )

  if (
      is_intralayer
      and interaction_key == 'coulomb'
      and (r0_val > 0.0 or resolved_r0s is not None)
  ):
    resolved_interaction = 'rytova_keldysh'
  else:
    resolved_interaction = interaction_key

  if resolved_interaction == 'coulomb' and (
      r0_val > 0.0 or resolved_r0s is not None
  ):
    raise ValueError(
        'Non-zero screening_length/r_star or screening_lengths/r_stars '
        "requires interaction_type in ('rytova_keldysh', 'rk', 'two_sheet_rk') "
        'or intralayer=True.'
    )

  if resolved_interaction != 'coulomb':
    gmax_int = geometry.validate_nonnegative_int(rk_ewald_gmax, 'rk_ewald_gmax')
    if gmax_int < 1:
      raise ValueError(f'rk_ewald_gmax must be >= 1, got {rk_ewald_gmax!r}.')
    rc_val = _validate_nonneg_float(rk_rc_fraction, 'rk_rc_fraction')
    if rc_val <= 0.0:
      raise ValueError(
          f'rk_rc_fraction must be > 0, got {rk_rc_fraction!r}.'
      )

  return resolved_interaction, r0_val, resolved_r0s


def local_energy(
    f: networks.FermiNetLike,
    charges: jnp.ndarray,
    nspins: Sequence[int],
    use_scan: bool = False,
    ndim: int = 2,
    complex_output: bool = False,
    laplacian_method: str = 'folx',
    states: int = 0,
    state_specific: bool = False,
    pp_type: str = 'ccecp',
    pp_symbols: Sequence[str] | None = None,
    lattice: Optional[geometry.Array] = None,
    moire_lattice: Optional[geometry.Array] = None,
    moire_lattice_e: Optional[geometry.Array] = None,
    moire_lattice_h: Optional[geometry.Array] = None,
    masses: Optional[Sequence[float]] = None,
    mass_e: float = 1.0,
    mass_h: float = 1.0,
    interlayer_distance: float = 0.0,
    dielectric_constant: float = 1.0,
    v_e: ScalarOrSequence = 0.0,
    v_h: ScalarOrSequence = 0.0,
    phi_e: ScalarOrSequence = 0.0,
    phi_h: ScalarOrSequence = 0.0,
    offset_e: Sequence[float] | geometry.Array = (0.0, 0.0),
    offset_h: Sequence[float] | geometry.Array = (0.0, 0.0),
    ewald_gmax: int = 100,
    nlatvec: int = 1,
    ewald_alpha: Optional[float] = None,
    include_capacitor: bool = True,
    allow_charged_capacitor: bool = False,
    anisotropic: bool = False,
    moire_gvectors: Optional[geometry.Array] = None,
    moire_gvectors_e: Optional[geometry.Array] = None,
    moire_gvectors_h: Optional[geometry.Array] = None,
    gvector_units: str = 'bohr^-1',
    mass_tensor: Optional[geometry.Array] = None,
    mass_tensor_e: Optional[geometry.Array] = None,
    mass_tensor_h: Optional[geometry.Array] = None,
    fourier_gvectors_e: Optional[geometry.Array] = None,
    fourier_amps_e: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_e: Optional[ScalarOrSequence] = None,
    fourier_const_e: float = 0.0,
    fourier_gvectors_h: Optional[geometry.Array] = None,
    fourier_amps_h: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_h: Optional[ScalarOrSequence] = None,
    fourier_const_h: float = 0.0,
    mass_tensor_q2: Optional[geometry.Array] = None,
    fourier_gvectors_q2: Optional[geometry.Array] = None,
    fourier_amps_q2: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_q2: Optional[ScalarOrSequence] = None,
    fourier_const_q2: float = 0.0,
    same_charge_valleys: bool = False,
    mass_q3: Optional[float] = None,
    offset_q3: Sequence[float] | geometry.Array = (0.0, 0.0),
    mass_tensor_q3: Optional[geometry.Array] = None,
    fourier_gvectors_q3: Optional[geometry.Array] = None,
    fourier_amps_q3: Optional[Sequence[float] | geometry.Array] = None,
    fourier_phases_q3: Optional[ScalarOrSequence] = None,
    fourier_const_q3: float = 0.0,
    intralayer: bool = False,
    interaction_type: str = 'coulomb',
    screening_length: float = 0.0,
    screening_lengths: Optional[Sequence[float]] = None,
    r_star: Optional[float] = None,
    r_stars: Optional[Sequence[float]] = None,
    rk_ewald_gmax: int = 20,
    rk_rc_fraction: float = 0.45,
    block_charges: Optional[Sequence[float]] = None,
    block_layers: Optional[Sequence[int]] = None,
    v_q3: ScalarOrSequence = 0.0,
    phi_q3: ScalarOrSequence = 0.0,
    moire_lattice_q3: Optional[geometry.Array] = None,
) -> hamiltonian.LocalEnergy:
  """Creates the local energy function for a 2D electron-hole moire bilayer.

  Matches the ``MakeLocalEnergy`` calling convention used by ``ferminet.train``.

  Args:
    f: Callable returning ``(sign_or_phase, logabs)`` of the wavefunction.
    charges: Unused nuclear charges array (ghost atom has charge 0).
    nspins: Tuple of particle counts (2, 4, or 6 spin/valley channels).
    use_scan: Whether to use ``lax.scan`` for computing the Laplacian.
    ndim: Spatial dimensionality of the carriers (must be 2).
    complex_output: If True, the output of ``f`` is complex-valued.
    laplacian_method: Laplacian calculation method (``'default'`` or ``'folx'``).
    states: Number of excited states (must be 0; excited states not supported).
    state_specific: Unused excited-state flag (must be False).
    pp_type: Unused pseudopotential type.
    pp_symbols: Unused pseudopotential symbols (must be None/empty).
    lattice: Shape ``(2, 2)`` simulation supercell matrix (columns are vectors).
    moire_lattice: Shape ``(2, 2)`` primitive moire lattice (columns). Defaults
      to ``lattice``.
    moire_lattice_e: Optional ``(2, 2)`` electron primitive moire lattice.
    moire_lattice_h: Optional ``(2, 2)`` hole primitive moire lattice.
    masses: Optional tuple of effective masses overriding ``mass_e, mass_h``
      (and ``mass_q3`` for 3-valley 6-channel runs).
    mass_e: Electron effective mass ``m_e^* / m_0``.
    mass_h: Hole effective mass ``m_h^* / m_0``.
    interlayer_distance: Out-of-plane bilayer separation ``d`` in Bohr.
    dielectric_constant: Relative dielectric permittivity ``epsilon_r``.
    v_e: Electron moire potential amplitude in Hartree.
    v_h: Hole moire potential amplitude in Hartree.
    phi_e: Electron moire phase in radians.
    phi_h: Hole moire phase in radians.
    offset_e: Electron moire spatial offset in Bohr.
    offset_h: Hole moire spatial offset in Bohr.
    ewald_gmax: Reciprocal-space cutoff index for 2D Ewald summation.
    nlatvec: Real-space shell cutoff for 2D Ewald summation.
    ewald_alpha: Optional explicit Ewald splitting parameter.
    include_capacitor: Whether to include the ``G = 0`` capacitor term.
    allow_charged_capacitor: Whether to permit ``include_capacitor=True`` when
      ``n_electrons != n_holes`` and ``interlayer_distance > 0``.
    anisotropic: If ``True``, enables anisotropic moire potentials and 2x2 SPD
      mass tensors (including optional 3-valley Q3 support).
    moire_gvectors: Optional ``(3, 2)`` first-shell reciprocal triad for the
      active moire layer (requires ``anisotropic=True``).
    moire_gvectors_e: Optional ``(3, 2)`` electron first-shell reciprocal triad.
    moire_gvectors_h: Optional ``(3, 2)`` hole first-shell reciprocal triad.
    gvector_units: Units of ``moire_gvectors*`` (``'bohr^-1'``, ``'nm^-1'``, or
      ``'angstrom^-1'``).
    mass_tensor: Optional ``(2, 2)`` SPD effective mass tensor on the active
      moire layer (requires ``anisotropic=True``).
    mass_tensor_e: Optional ``(2, 2)`` SPD electron effective mass tensor.
    mass_tensor_h: Optional ``(2, 2)`` SPD hole effective mass tensor.
    mass_q3: Optional scalar effective mass for the third valley (Q3).
    offset_q3: Third-valley (Q3) moire spatial offset in Bohr.
    mass_tensor_q3: Optional ``(2, 2)`` SPD effective mass tensor for Q3.
    fourier_gvectors_q3: Optional ``(M, 2)`` Q3 Fourier reciprocal wavevectors.
    fourier_amps_q3: Optional length-``M`` Q3 Fourier cosine amplitudes (Ha).
    fourier_phases_q3: Optional Q3 Fourier cosine phases (radians).
    fourier_const_q3: Optional per-particle Q3 constant potential offset (Ha).
    intralayer: If ``True``, configures single-sheet (``d = 0``) intralayer
      electrostatics and auto-promotes ``interaction_type='coulomb'`` to
      ``'rytova_keldysh'`` whenever a screening length is specified.
    interaction_type: Pairwise interaction kernel (``'coulomb'``,
      ``'rytova_keldysh'``, ``'rk'``, or ``'two_sheet_rk'``).
    screening_length: Rytova-Keldysh screening length ``r_0`` in Bohr.
    screening_lengths: Optional per-sheet pair ``(r_{0,0}, r_{0,1})`` in Bohr
      for two-sheet polarizable Rytova-Keldysh electrostatics.
    r_star: Optional bare 2D polarizability length ``r_* = 2*pi*chi_{2D}`` in
      Bohr (converted to ``screening_length = r_star / dielectric_constant``).
    r_stars: Optional per-sheet pair ``(r_{*,0}, r_{*,1})`` in Bohr (converted
      to ``screening_lengths = tuple(rs / dielectric_constant)``).
    rk_ewald_gmax: Reciprocal-space cutoff index for Rytova-Keldysh Ewald sum.
    rk_rc_fraction: Real-space splitting cutoff fraction for Rytova-Keldysh
      Ewald sum.
    block_charges: Optional per-block electric charges (finite non-zero floats).
    block_layers: Optional per-block sheet indices (integers in ``(0, 1)``).
    v_q3: Block-2 moire potential amplitude in Hartree.
    phi_q3: Block-2 moire phase in radians.
    moire_lattice_q3: Optional ``(2, 2)`` primitive moire lattice for block 2.

  Returns:
    Callable ``_e_l(params, key, data) -> (total_energy, None)``.
  """
  if ndim != 2:
    raise ValueError(
        f'Moire bilayer Hamiltonian requires ndim=2, got ndim={ndim}.'
    )
  if states > 0 or state_specific:
    raise NotImplementedError(
        'Excited states are not implemented for moire bilayer Hamiltonian.'
    )
  if pp_symbols:
    raise NotImplementedError(
        'Pseudopotentials are not supported for moire bilayer Hamiltonian.'
    )
  del charges, pp_type

  mt_e, mt_h = _resolve_local_energy_mass_tensors(
      anisotropic=bool(anisotropic),
      v_e=v_e,
      v_h=v_h,
      moire_gvectors_e=moire_gvectors_e,
      moire_gvectors_h=moire_gvectors_h,
      mass_tensor=mass_tensor,
      mass_tensor_e=mass_tensor_e,
      mass_tensor_h=mass_tensor_h,
      fourier_amps_e=fourier_amps_e,
      fourier_amps_h=fourier_amps_h,
      mass_tensor_q2=mass_tensor_q2,
      fourier_amps_q2=fourier_amps_q2,
      mass_tensor_q3=mass_tensor_q3,
      fourier_amps_q3=fourier_amps_q3,
      fourier_const_q3=fourier_const_q3,
      v_q3=v_q3,
  )
  mt_q3 = _validate_q3_mass_tensor(bool(anisotropic), mass_tensor_q3)

  resolved_interaction, resolved_screening_length, resolved_screening_lengths = (
      _resolve_interaction_config(
          interaction_type=interaction_type,
          intralayer=bool(intralayer),
          interlayer_distance=interlayer_distance,
          dielectric_constant=dielectric_constant,
          screening_length=screening_length,
          screening_lengths=screening_lengths,
          r_star=r_star,
          r_stars=r_stars,
          rk_ewald_gmax=rk_ewald_gmax,
          rk_rc_fraction=rk_rc_fraction,
          block_layers=block_layers,
      )
  )
  resolved_charges, resolved_layers = (
      geometry.resolve_carrier_block_electrostatics(
          nspins=nspins,
          block_charges=block_charges,
          block_layers=block_layers,
          same_charge_valleys=same_charge_valleys,
          interlayer_distance=interlayer_distance,
          intralayer=bool(intralayer),
      )
  )

  if lattice is None:
    if (
        anisotropic
        and moire_lattice is None
        and (
            moire_gvectors is not None
            or moire_gvectors_e is not None
            or moire_gvectors_h is not None
        )
    ):
      g_src = (
          moire_gvectors
          if moire_gvectors is not None
          else (
              moire_gvectors_e
              if moire_gvectors_e is not None
              else moire_gvectors_h
          )
      )
      lattice = geometry.primitive_lattice_from_gvectors(
          g_src, gvector_units=gvector_units
      )
    else:
      lattice = np.eye(2)  # supercell lattice

  block_counts = geometry.carrier_block_counts(nspins)
  if masses is not None:
    species_masses = tuple(masses)
  elif len(block_counts) == 3:
    if block_charges is not None and mass_q3 is None and mt_q3 is None:
      raise ValueError(
          'When block_charges is specified for a 3-block system and masses '
          'is None, mass_q3 (or mass_tensor_q3) must be provided explicitly.'
      )
    species_masses = (mass_e, mass_h, mass_e if mass_q3 is None else mass_q3)
  else:
    species_masses = (mass_e, mass_h)

  ke_fn = local_kinetic_energy(
      f=f,
      nspins=nspins,
      masses=species_masses,
      ndim=ndim,
      use_scan=use_scan,
      complex_output=complex_output,
      laplacian_method=laplacian_method,
      mass_tensor_e=mt_e,
      mass_tensor_h=mt_h,
      mass_tensor_q3=mt_q3,
  )

  moire_pot_fn = make_moire_potential(
      nspins=nspins,
      simulation_lattice=lattice,
      moire_lattice=moire_lattice,
      moire_lattice_e=moire_lattice_e,
      moire_lattice_h=moire_lattice_h,
      v_e=v_e,
      v_h=v_h,
      phi_e=phi_e,
      phi_h=phi_h,
      offset_e=offset_e,
      offset_h=offset_h,
      anisotropic=bool(anisotropic),
      moire_gvectors=moire_gvectors,
      moire_gvectors_e=moire_gvectors_e,
      moire_gvectors_h=moire_gvectors_h,
      gvector_units=gvector_units,
      fourier_gvectors_e=fourier_gvectors_e,
      fourier_amps_e=fourier_amps_e,
      fourier_phases_e=fourier_phases_e,
      fourier_const_e=fourier_const_e,
      fourier_gvectors_h=fourier_gvectors_h,
      fourier_amps_h=fourier_amps_h,
      fourier_phases_h=fourier_phases_h,
      fourier_const_h=fourier_const_h,
      fourier_gvectors_q2=fourier_gvectors_q2,
      fourier_amps_q2=fourier_amps_q2,
      fourier_phases_q2=fourier_phases_q2,
      fourier_const_q2=fourier_const_q2,
      offset_q3=offset_q3,
      fourier_gvectors_q3=fourier_gvectors_q3,
      fourier_amps_q3=fourier_amps_q3,
      fourier_phases_q3=fourier_phases_q3,
      fourier_const_q3=fourier_const_q3,
      v_q3=v_q3,
      phi_q3=phi_q3,
      moire_lattice_q3=moire_lattice_q3,
  )

  if resolved_interaction == 'coulomb':
    coulomb_kwargs = dict(
        lattice=lattice,
        nspins=nspins,
        interlayer_distance=interlayer_distance,
        dielectric_constant=dielectric_constant,
        ewald_gmax=ewald_gmax,
        nlatvec=nlatvec,
        alpha=ewald_alpha,
        include_capacitor=include_capacitor,
        allow_charged_capacitor=allow_charged_capacitor,
        same_charge_valleys=same_charge_valleys,
    )
    if (
        block_charges is not None
        or block_layers is not None
        or bool(intralayer)
    ):
      coulomb_kwargs['block_charges'] = resolved_charges
      coulomb_kwargs['block_layers'] = resolved_layers
    coulomb_pot_fn = moire_ewald.make_bilayer_ewald_potential(**coulomb_kwargs)
  else:
    coulomb_pot_fn = moire_ewald.make_rytova_keldysh_ewald_potential(
        lattice=lattice,
        nspins=nspins,
        interlayer_distance=interlayer_distance,
        dielectric_constant=dielectric_constant,
        screening_length=resolved_screening_length,
        screening_lengths=resolved_screening_lengths,
        ewald_gmax=rk_ewald_gmax,
        rc_fraction=rk_rc_fraction,
        include_capacitor=include_capacitor,
        allow_charged_capacitor=allow_charged_capacitor,
        same_charge_valleys=same_charge_valleys,
        block_charges=resolved_charges,
        block_layers=resolved_layers,
    )

  def _e_l(
      params: networks.ParamTree,
      key: chex.PRNGKey,
      data: networks.FermiNetData,
  ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
    del key  # unused
    kinetic = ke_fn(params, data)
    v_moire = moire_pot_fn(data.positions)
    v_coulomb = coulomb_pot_fn(data.positions)
    return kinetic + v_moire + v_coulomb, None

  return _e_l
