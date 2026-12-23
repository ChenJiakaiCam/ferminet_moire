"""Standalone 2D radial exciton reference solver and AGP Gaussian-mixture fitter.

Solves the 2D s-wave radial Schrödinger equation for isolated electron-hole
excitons in atomic/eV-nm units under four interaction kernels:

  - ``'coulomb'``: Screened 2D / offset-bilayer Coulomb potential
    ``V(r) = -C / (kappa * sqrt(r^2 + d^2))``.
  - ``'rk'``: Monolayer Rytova-Keldysh potential with polarizability length
    ``r_star_nm`` (effective screening length ``r_0 = r_star_nm / kappa``):
    ``V(r) = -(pi * C / (2 * kappa * r_0)) * [H_0(r / r_0) - Y_0(r / r_0)]``.
  - ``'two_sheet_intra'``: Intralayer exciton on sheet 0 of a polarizable
    two-sheet heterostructure (sheet screening lengths ``r_{0,0}``, ``r_{0,1}``
    separated by ``d_nm``), obtained via exact analytic monolayer RK subtraction
    plus exponentially decaying Hankel quadrature.
  - ``'two_sheet_inter'``: Interlayer exciton across two polarizable sheets
    separated by ``d_nm``.

Also provides ``fit_stripped_1s_gaussians`` to fit a compact radial Gaussian
mixture to the Jastrow-stripped 1s exciton wavefunction for initializing
anti-symmetrized geminal power (AGP) pairing functions without double-counting
short-range coalescence factors.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import sys
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg as scipy_linalg
from scipy import special as scipy_special

# Exact CODATA atomic unit conversions.
HA_TO_EV = 27.211386245988
HA_TO_MEV = 27211.386245988
BOHR_TO_NM = 0.0529177210903
COULOMB_EV_NM = HA_TO_EV * BOHR_TO_NM
KINETIC_EV_NM2 = 0.5 * HA_TO_EV * BOHR_TO_NM**2

_VALID_KERNELS = ('coulomb', 'rk', 'two_sheet_intra', 'two_sheet_inter')
_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)


@dataclass(frozen=True)
class ExcitonModel:
  """Parameter specification for an isolated 2D exciton benchmark model.

  Attributes:
    name: Human-readable model label.
    kernel: Interaction kernel name in
      ``('coulomb', 'rk', 'two_sheet_intra', 'two_sheet_inter')``.
    d_nm: Out-of-plane sheet separation ``d >= 0`` in nm.
    kappa: Background relative dielectric constant ``kappa > 0``.
    r_star_nm: 2D vacuum polarizability length ``r_* = 2 * pi * chi_2D`` in nm
      for sheet 0 (effective screening length ``r_0 = r_star_nm / kappa``).
    r_star_other_nm: Optional 2D polarizability length in nm for sheet 1 in
      asymmetric two-sheet heterobilayers. Defaults to ``r_star_nm``.
    mu: Exciton reduced mass ``mu = m_e * m_h / (m_e + m_h)`` in units of bare
      electron mass ``m_0``.
  """

  name: str
  kernel: str
  d_nm: float = 0.0
  kappa: float = 4.5
  r_star_nm: float = 4.5
  r_star_other_nm: Optional[float] = None
  mu: float = 0.25

  def __post_init__(self) -> None:
    if self.kernel not in _VALID_KERNELS:
      raise ValueError(
          f'Unknown kernel {self.kernel!r}. Expected one of {_VALID_KERNELS}.'
      )
    if not np.isfinite(self.d_nm) or self.d_nm < 0.0:
      raise ValueError(f'd_nm must be finite and >= 0, got {self.d_nm}.')
    if not np.isfinite(self.kappa) or self.kappa <= 0.0:
      raise ValueError(f'kappa must be finite and > 0, got {self.kappa}.')
    if not np.isfinite(self.r_star_nm) or self.r_star_nm < 0.0:
      raise ValueError(
          f'r_star_nm must be finite and >= 0, got {self.r_star_nm}.'
      )
    if self.r_star_other_nm is not None and (
        not np.isfinite(self.r_star_other_nm) or self.r_star_other_nm < 0.0
    ):
      raise ValueError(
          'r_star_other_nm must be finite and >= 0 when provided, got '
          f'{self.r_star_other_nm}.'
      )
    if not np.isfinite(self.mu) or self.mu <= 0.0:
      raise ValueError(f'mu must be finite and > 0, got {self.mu}.')
    if self.kernel == 'rk' and self.d_nm != 0.0:
      raise ValueError(
          f"kernel='rk' describes a monolayer with d_nm=0, got d_nm={self.d_nm}."
      )

  @property
  def effective_r_star_other_nm(self) -> float:
    return (
        self.r_star_nm
        if self.r_star_other_nm is None
        else float(self.r_star_other_nm)
    )

  @property
  def r0_nm(self) -> float:
    """Effective sheet-0 screening length ``r_0 = r_star / kappa`` in nm."""
    return float(self.r_star_nm) / float(self.kappa)

  @property
  def r0_other_nm(self) -> float:
    """Effective sheet-1 screening length ``r_{0,1} = r_{*,1} / kappa`` in nm."""
    return self.effective_r_star_other_nm / float(self.kappa)


@dataclass(frozen=True)
class RadialExcitonResult:
  """Ground-state 1s solution of the 2D radial exciton Schrödinger equation."""

  binding_energy_mev: float
  binding_energy_ha: float
  r_nm: np.ndarray
  r_bohr: np.ndarray
  phi_nm: np.ndarray
  phi_bohr: np.ndarray
  radial_prob_nm: np.ndarray
  mean_r_nm: float
  rms_r_nm: float
  mode_r_nm: float
  prob_below_0p3nm: float


def _rk_repulsive_ev(r_nm: np.ndarray, kappa: float, r0_nm: float) -> np.ndarray:
  """Evaluates repulsive monolayer RK kernel ``(pi*C/(2*kappa*r0))[H0-Y0]``."""
  if r0_nm == 0.0:
    return COULOMB_EV_NM / (kappa * r_nm)
  x = r_nm / r0_nm
  out = np.empty_like(x, dtype=np.float64)
  large = x > 200.0
  if np.any(~large):
    xs = x[~large]
    out[~large] = (
        0.5
        * np.pi
        * (scipy_special.struve(0, xs) - scipy_special.y0(xs))
    )
  if np.any(large):
    # Asymptotic series: (pi/2)*(H0(x) - Y0(x)) ~ (1/x) * sum (-1)^k ((2k-1)!!)^2 / x^{2k}
    xl = x[large]
    inv_x2 = 1.0 / (xl * xl)
    acc = np.ones_like(xl)
    term = np.ones_like(xl)
    for k in range(1, 14):
      term = term * (-(2 * k - 1) ** 2) * inv_x2
      acc = acc + term
    out[large] = acc / xl
  return (COULOMB_EV_NM / (kappa * r0_nm)) * out


def _two_sheet_hankel_direct_ev(
    r_nm: np.ndarray,
    kappa: float,
    r0_0_nm: float,
    r0_1_nm: float,
    d_nm: float,
    kind: str,
) -> np.ndarray:
  """Evaluates exponentially decaying two-sheet Hankel integral via composite GL."""
  r_arr = np.asarray(r_nm, dtype=np.float64)
  decay = d_nm if kind == 'inter' else 2.0 * d_nm
  q_max = 42.0 / decay
  r_max = float(np.max(r_arr)) if r_arr.size else 0.0
  # Composite 64-point Gauss-Legendre ensures ~16+ nodes per Bessel oscillation.
  n_panels = max(2, int(np.ceil(q_max * max(r_max, decay) / (16.0 * np.pi))) + 1)
  q_edges = np.linspace(0.0, q_max, n_panels + 1)
  qs = np.concatenate([
      0.5 * (qb - qa) * _GL64_X + 0.5 * (qb + qa)
      for qa, qb in zip(q_edges[:-1], q_edges[1:])
  ])
  ws = np.concatenate([
      0.5 * (qb - qa) * _GL64_W
      for qa, qb in zip(q_edges[:-1], q_edges[1:])
  ])
  b0 = r0_0_nm * qs
  b1 = r0_1_nm * qs
  u_exp = np.exp(-qs * d_nm)
  denom = (1.0 + b0) * (1.0 + b1) - b0 * b1 * (u_exp * u_exp)
  if kind == 'inter':
    fq = u_exp / denom
  elif kind == 'intra':
    fq = (b1 * u_exp * u_exp) / ((1.0 + b0) * denom)
  else:
    raise ValueError(f'Unknown two-sheet Hankel kind: {kind!r}.')
  wfq = (COULOMB_EV_NM / kappa) * (ws * fq)
  return scipy_special.j0(np.outer(r_arr, qs)) @ wfq


def _two_sheet_hankel_ev(
    r_nm: np.ndarray,
    kappa: float,
    r0_0_nm: float,
    r0_1_nm: float,
    d_nm: float,
    kind: str,
) -> np.ndarray:
  """Evaluates smooth two-sheet Hankel integral fast & accurately on arbitrary r."""
  r_flat = np.asarray(r_nm, dtype=np.float64).ravel()
  if r_flat.size == 0:
    return np.empty_like(r_nm, dtype=np.float64)
  if r_flat.size <= 64:
    return _two_sheet_hankel_direct_ev(
        r_flat, kappa, r0_0_nm, r0_1_nm, d_nm, kind
    ).reshape(np.shape(r_nm))

  r_max = float(np.max(r_flat))
  edges = [0.0]
  edge = max(d_nm, 1e-6)
  while edge < r_max:
    edges.append(edge)
    edge *= 4.0
  edges.append(max(r_max, edges[-1] + 1e-12))

  deg = 28
  k = np.arange(deg + 1)
  t_nodes = np.cos(np.pi * (2 * k + 1) / (2 * (deg + 1)))
  cheb_mat = np.cos(np.outer(np.arccos(t_nodes), np.arange(deg + 1)))

  out = np.empty_like(r_flat)
  for a, b in zip(edges[:-1], edges[1:]):
    mask = (r_flat >= a) & (r_flat <= b)
    if not np.any(mask):
      continue
    r_nodes = 0.5 * (b - a) * t_nodes + 0.5 * (b + a)
    vals = _two_sheet_hankel_direct_ev(
        r_nodes, kappa, r0_0_nm, r0_1_nm, d_nm, kind
    )
    coeffs = (2.0 / (deg + 1)) * (cheb_mat.T @ vals)
    coeffs[0] *= 0.5
    u = (2.0 * r_flat[mask] - (a + b)) / (b - a)
    out[mask] = np.polynomial.chebyshev.chebval(u, coeffs)
  return out.reshape(np.shape(r_nm))


def potential_ev(
    r_nm: Union[float, np.ndarray],
    model: ExcitonModel,
) -> Union[float, np.ndarray]:
  """Evaluates the attractive electron-hole exciton potential ``V(r)`` in eV.

  Args:
    r_nm: Radial separation(s) in nm (scalar or array-like, ``>= 0``).
    model: ``ExcitonModel`` specification.

  Returns:
    Attractive e-h potential ``V(r) <= 0`` in eV (float for scalar input,
    float64 ``np.ndarray`` for array input).
  """
  is_scalar = np.ndim(r_nm) == 0
  r_arr = np.atleast_1d(np.asarray(r_nm, dtype=np.float64))
  if np.any(r_arr < 0.0):
    raise ValueError('r_nm must be non-negative.')

  r0_0 = model.r0_nm
  r0_1 = model.r0_other_nm

  if model.kernel == 'coulomb':
    pot = -COULOMB_EV_NM / (model.kappa * np.sqrt(r_arr**2 + model.d_nm**2))
  elif model.kernel == 'rk':
    pot = -_rk_repulsive_ev(r_arr, model.kappa, r0_0)
  elif model.kernel == 'two_sheet_intra':
    if model.d_nm == 0.0:
      pot = -_rk_repulsive_ev(r_arr, model.kappa, r0_0 + r0_1)
    elif r0_1 == 0.0:
      pot = -_rk_repulsive_ev(r_arr, model.kappa, r0_0)
    else:
      # Subtract monolayer RK analytically so the remaining Hankel integral
      # decays exponentially as exp(-2 * q * d).
      v_mono_rep = _rk_repulsive_ev(r_arr, model.kappa, r0_0)
      dv_screen_rep = _two_sheet_hankel_ev(
          r_arr, model.kappa, r0_0, r0_1, model.d_nm, kind='intra'
      )
      pot = -(v_mono_rep - dv_screen_rep)
  elif model.kernel == 'two_sheet_inter':
    if model.d_nm == 0.0:
      pot = -_rk_repulsive_ev(r_arr, model.kappa, r0_0 + r0_1)
    elif r0_0 == 0.0 and r0_1 == 0.0:
      pot = -COULOMB_EV_NM / (model.kappa * np.sqrt(r_arr**2 + model.d_nm**2))
    else:
      pot = -_two_sheet_hankel_ev(
          r_arr, model.kappa, r0_0, r0_1, model.d_nm, kind='inter'
      )
  else:
    raise ValueError(f'Unknown kernel {model.kernel!r}.')

  if is_scalar:
    return float(pot[0])
  return pot.reshape(np.shape(r_nm))


def solve_radial_exciton(
    model: ExcitonModel,
    step_nm: float = 0.001,
    radius_nm: float = 25.0,
) -> RadialExcitonResult:
  r"""Solves the 2D s-wave radial exciton ground state via finite volumes.

  Uses the exact cell-centered symmetric tridiagonal finite-volume
  discretization on ``r_i = (i + 0.5) * step_nm`` with ``u_i = sqrt(r_i) phi_i``:

  .. math::
      d_i = 2 t + V(r_i), \qquad
      e_i = -t \frac{r_i + 0.5 h}{\sqrt{r_i r_{i+1}}}, \qquad
      t = \frac{\hbar^2}{2 \mu h^2}.

  Args:
    model: ``ExcitonModel`` to solve.
    step_nm: Radial grid spacing ``h`` in nm.
    radius_nm: Outer radial cutoff ``R`` in nm.

  Returns:
    ``RadialExcitonResult`` containing binding energies, normalized 2D radial
    wavefunctions (in nm and Bohr units), radial probability density, and size
    observables.
  """
  if step_nm <= 0.0 or not np.isfinite(step_nm):
    raise ValueError(f'step_nm must be finite and > 0, got {step_nm}.')
  if radius_nm <= step_nm or not np.isfinite(radius_nm):
    raise ValueError(
        f'radius_nm must be finite and > step_nm ({step_nm}), got {radius_nm}.'
    )

  n_pts = int(round(radius_nm / step_nm))
  if n_pts < 4:
    raise ValueError(f'Radial grid has too few points ({n_pts}).')

  r_nm = (np.arange(n_pts, dtype=np.float64) + 0.5) * float(step_nm)
  v_ev = np.asarray(potential_ev(r_nm, model), dtype=np.float64)

  t_hop = KINETIC_EV_NM2 / (model.mu * (float(step_nm) ** 2))
  diag = 2.0 * t_hop + v_ev
  off = -t_hop * (r_nm[:-1] + 0.5 * float(step_nm)) / np.sqrt(
      r_nm[:-1] * r_nm[1:]
  )

  evals, evecs = scipy_linalg.eigh_tridiagonal(
      diag, off, select='i', select_range=(0, 0)
  )
  e0_ev = float(evals[0])
  vec = np.asarray(evecs[:, 0], dtype=np.float64)
  if vec[0] < 0.0:
    vec = -vec

  prob_weights = vec * vec
  prob_weights = prob_weights / float(np.sum(prob_weights))

  radial_prob_nm = prob_weights / float(step_nm)
  phi_nm = np.sqrt(prob_weights / (2.0 * np.pi * r_nm * float(step_nm)))
  phi_nm = np.where(vec >= 0.0, phi_nm, -phi_nm)

  r_bohr = r_nm / BOHR_TO_NM
  phi_bohr = phi_nm * BOHR_TO_NM

  mean_r_nm = float(np.sum(r_nm * prob_weights))
  rms_r_nm = float(np.sqrt(np.sum((r_nm * r_nm) * prob_weights)))
  mode_r_nm = float(r_nm[int(np.argmax(radial_prob_nm))])
  prob_below_0p3nm = float(np.sum(prob_weights[r_nm < 0.3]))

  binding_energy_mev = -e0_ev * 1000.0
  binding_energy_ha = -e0_ev / HA_TO_EV

  return RadialExcitonResult(
      binding_energy_mev=binding_energy_mev,
      binding_energy_ha=binding_energy_ha,
      r_nm=r_nm,
      r_bohr=r_bohr,
      phi_nm=phi_nm,
      phi_bohr=phi_bohr,
      radial_prob_nm=radial_prob_nm,
      mean_r_nm=mean_r_nm,
      rms_r_nm=rms_r_nm,
      mode_r_nm=mode_r_nm,
      prob_below_0p3nm=prob_below_0p3nm,
  )


def standard_cases() -> Tuple[ExcitonModel, ...]:
  """Returns the 7 standard 2D TMD / bilayer exciton benchmark models."""
  return (
      ExcitonModel(
          name='coulomb_2d',
          kernel='coulomb',
          d_nm=0.0,
          kappa=4.5,
          r_star_nm=0.0,
          mu=0.25,
      ),
      ExcitonModel(
          name='monolayer',
          kernel='rk',
          d_nm=0.0,
          kappa=4.5,
          r_star_nm=4.5,
          mu=0.25,
      ),
      ExcitonModel(
          name='suspended',
          kernel='rk',
          d_nm=0.0,
          kappa=1.0,
          r_star_nm=4.5,
          mu=0.25,
      ),
      ExcitonModel(
          name='offset_065',
          kernel='coulomb',
          d_nm=0.65,
          kappa=4.5,
          r_star_nm=0.0,
          mu=0.25,
      ),
      ExcitonModel(
          name='two_sheet_intra',
          kernel='two_sheet_intra',
          d_nm=0.65,
          kappa=4.5,
          r_star_nm=4.5,
          mu=0.25,
      ),
      ExcitonModel(
          name='two_sheet_inter',
          kernel='two_sheet_inter',
          d_nm=0.65,
          kappa=4.5,
          r_star_nm=4.5,
          mu=0.25,
      ),
      ExcitonModel(
          name='offset_270',
          kernel='coulomb',
          d_nm=2.70,
          kappa=5.1,
          r_star_nm=0.0,
          mu=0.25,
      ),
  )


def fit_stripped_1s_gaussians(
    model: ExcitonModel,
    jastrow_type: str = 'rytova_keldysh',
    jastrow_gamma: Optional[float] = None,
    n_gaussians: int = 8,
    r_max_bohr: Optional[float] = None,
    step_nm: float = 0.002,
    radius_nm: float = 25.0,
) -> Dict[str, Union[Tuple[float, ...], float]]:
  """Fits a smooth radial Gaussian mixture to the Jastrow-stripped 1s state.

  Solves ``solve_radial_exciton(model)``, strips the initial short-range
  electron-hole Jastrow factor so coalescence behavior is not double-counted,
  and fits the smooth residual ``phi_tilde(r)`` on ``[0, r_max_bohr]`` by a
  compact sum of ``n_gaussians`` Gaussians with log-spaced widths in
  ``[0.25 * rms_r_bohr, 4.0 * rms_r_bohr]`` via constrained regularized least
  squares (``sum(weights) == 1.0``).

  Args:
    model: ``ExcitonModel`` specification.
    jastrow_type: Initial Jastrow type to strip: ``'rytova_keldysh'``,
      ``'bilayer'``, or ``'none'``.
    jastrow_gamma: Optional override for the decay parameter ``gamma`` (in
      ``Bohr^-2``) in the initial Rytova-Keldysh Jastrow. Defaults to
      ``1 / r_0_bohr^2``.
    n_gaussians: Number of radial Gaussian basis functions ``>= 1``.
    r_max_bohr: Optional upper fit radius in Bohr. Defaults to
      ``min(radius_nm / BOHR_TO_NM, 8.0 * rms_r_bohr)``.
    step_nm: Radial solver step size in nm.
    radius_nm: Radial solver outer radius in nm.

  Returns:
    Dictionary with keys:
      - ``'weights'``: Tuple of ``n_gaussians`` floats summing to ``1.0``.
      - ``'inv_2sigma2'``: Tuple of ``n_gaussians`` floats ``1 / (2 sigma^2)``
        in ``Bohr^-2``.
      - ``'binding_energy_ha'``: Ground-state binding energy in Hartree.
      - ``'binding_energy_mev'``: Ground-state binding energy in meV.
      - ``'rms_r_bohr'``: Ground-state RMS electron-hole separation in Bohr.
      - ``'fit_max_rel_err'``: Maximum fit error on ``[0, r_max_bohr]``
        relative to ``max(abs(stripped))``.
  """
  if n_gaussians < 1:
    raise ValueError(f'n_gaussians must be >= 1, got {n_gaussians}.')
  jtype = 'none' if jastrow_type is None else str(jastrow_type).strip().lower()
  if jtype not in ('rytova_keldysh', 'bilayer', 'none'):
    raise ValueError(
        f'Unsupported jastrow_type {jastrow_type!r}. '
        "Expected 'rytova_keldysh', 'bilayer', or 'none'."
    )
  if jastrow_gamma is not None and (
      not np.isfinite(jastrow_gamma) or float(jastrow_gamma) < 0.0
  ):
    raise ValueError(
        f'jastrow_gamma must be finite and >= 0, got {jastrow_gamma}.'
    )

  res = solve_radial_exciton(model, step_nm=step_nm, radius_nm=radius_nm)
  r_bohr = res.r_bohr
  rms_r_bohr = res.rms_r_nm / BOHR_TO_NM
  phi_scaled = res.phi_bohr / float(res.phi_bohr[0])

  # Strip initial e-h Jastrow factor without double-counting coalescence.
  if (
      jtype == 'rytova_keldysh'
      and model.kernel in ('rk', 'two_sheet_intra')
      and (
          model.r_star_nm > 0.0
          or (model.kernel == 'two_sheet_intra' and model.d_nm == 0.0 and model.r0_other_nm > 0.0)
      )
  ):
    if model.kernel == 'two_sheet_intra' and model.d_nm == 0.0:
      r0_bohr = (model.r0_nm + model.r0_other_nm) / BOHR_TO_NM
    else:
      r0_bohr = model.r0_nm / BOHR_TO_NM
    c_eh = model.mu / (2.0 * model.kappa * r0_bohr)
    gamma = (
        1.0 / (r0_bohr * r0_bohr)
        if jastrow_gamma is None
        else float(jastrow_gamma)
    )
    eps_sq = (1e-6 * r0_bohr) ** 2
    r2 = r_bohr * r_bohr
    u_j = (
        0.5 * c_eh * r2 * np.log((r2 + eps_sq) / (r0_bohr * r0_bohr))
    ) / ((1.0 + gamma * r2) ** 2)
    stripped = phi_scaled / np.exp(u_j)
  elif jtype == 'bilayer' and model.kernel == 'coulomb' and model.d_nm == 0.0:
    c_eh = -2.0 * model.mu / model.kappa
    alpha = 1.0
    u_j = -(c_eh * alpha * alpha) / (alpha + r_bohr)
    u_j0 = -(c_eh * alpha * alpha) / (alpha + float(r_bohr[0]))
    stripped = phi_scaled / np.exp(u_j - u_j0)
  else:
    stripped = phi_scaled.copy()

  stripped = stripped / float(stripped[0])

  if r_max_bohr is None:
    fit_r_max = min(float(r_bohr[-1]), 8.0 * rms_r_bohr)
  else:
    if not np.isfinite(r_max_bohr) or float(r_max_bohr) <= 0.0:
      raise ValueError(f'r_max_bohr must be finite and > 0, got {r_max_bohr}.')
    fit_r_max = min(float(r_bohr[-1]), float(r_max_bohr))

  mask = r_bohr <= fit_r_max
  rf = r_bohr[mask]
  yf = stripped[mask]

  if n_gaussians == 1:
    sigmas = np.array([rms_r_bohr], dtype=np.float64)
    weights = np.array([1.0], dtype=np.float64)
    inv_2sigma2 = 1.0 / (2.0 * sigmas * sigmas)
    basis = np.exp(-np.outer(rf * rf, inv_2sigma2))
  else:
    sigmas = np.geomspace(0.25 * rms_r_bohr, 4.0 * rms_r_bohr, n_gaussians)
    inv_2sigma2 = 1.0 / (2.0 * sigmas * sigmas)
    basis = np.exp(-np.outer(rf * rf, inv_2sigma2))
    # Constrained ridge least squares: min ||B w - y||^2 / N + reg * ||w||^2
    # subject to sum(w) == 1.0.
    reg = 1e-8
    gram = (basis.T @ basis) / float(rf.size) + reg * np.eye(n_gaussians)
    rhs = (basis.T @ yf) / float(rf.size)
    kkt = np.zeros((n_gaussians + 1, n_gaussians + 1), dtype=np.float64)
    kkt[:n_gaussians, :n_gaussians] = gram
    kkt[:n_gaussians, n_gaussians] = 1.0
    kkt[n_gaussians, :n_gaussians] = 1.0
    sol = np.linalg.solve(kkt, np.append(rhs, 1.0))
    weights = sol[:n_gaussians]
    # Re-normalize tiny floating-point drift from sum == 1.0.
    weights = weights / float(np.sum(weights))

  pred = basis @ weights
  peak = float(np.max(np.abs(yf)))
  fit_max_rel_err = float(np.max(np.abs(pred - yf)) / max(peak, 1e-15))

  return {
      'weights': tuple(float(w) for w in weights),
      'inv_2sigma2': tuple(float(a) for a in inv_2sigma2),
      'binding_energy_ha': float(res.binding_energy_ha),
      'binding_energy_mev': float(res.binding_energy_mev),
      'rms_r_bohr': float(rms_r_bohr),
      'fit_max_rel_err': fit_max_rel_err,
  }


def _run_checks(results: Dict[str, RadialExcitonResult]) -> None:
  """Verifies analytic 2D hydrogenic benchmark and physical ordering."""
  coul = results['coulomb_2d']
  exact_eb_ha = 2.0 * 0.25 / (4.5**2)
  exact_eb_mev = exact_eb_ha * HA_TO_MEV
  rel_err = abs(coul.binding_energy_mev - exact_eb_mev) / exact_eb_mev
  if rel_err > 1e-4:
    raise AssertionError(
        f'coulomb_2d binding energy mismatch: got {coul.binding_energy_mev:.6f} '
        f'meV, exact {exact_eb_mev:.6f} meV (rel_err={rel_err:.3e}).'
    )
  expected_order = [
      ('coulomb_2d', 'suspended'),
      ('suspended', 'monolayer'),
      ('monolayer', 'two_sheet_intra'),
      ('two_sheet_intra', 'two_sheet_inter'),
      ('offset_065', 'two_sheet_inter'),
      ('two_sheet_inter', 'offset_270'),
  ]
  for stronger, weaker in expected_order:
    eb_s = results[stronger].binding_energy_mev
    eb_w = results[weaker].binding_energy_mev
    if not (eb_s > eb_w > 0.0):
      raise AssertionError(
          f'Expected Eb({stronger})={eb_s:.3f} > Eb({weaker})={eb_w:.3f} > 0.'
      )


def main(argv: Optional[Sequence[str]] = None) -> int:
  """CLI entrypoint solving the 7 standard 2D exciton benchmark models."""
  parser = argparse.ArgumentParser(
      description='Solve 2D radial exciton benchmark models.'
  )
  parser.add_argument(
      '--step-nm',
      type=float,
      default=0.001,
      help='Radial finite-volume step size in nm (default: 0.001).',
  )
  parser.add_argument(
      '--radius-nm',
      type=float,
      default=25.0,
      help='Outer radial domain radius in nm (default: 25.0).',
  )
  parser.add_argument(
      '--check',
      action='store_true',
      help='Run analytic and physical ordering checks on the standard cases.',
  )
  parser.add_argument(
      '--csv',
      nargs='?',
      const='-',
      default=None,
      metavar='PATH',
      help='Output results as CSV (to stdout if no PATH is given).',
  )
  args = parser.parse_args(argv)

  models = standard_cases()
  results: Dict[str, RadialExcitonResult] = {}
  rows = []
  for model in models:
    res = solve_radial_exciton(
        model, step_nm=args.step_nm, radius_nm=args.radius_nm
    )
    results[model.name] = res
    rows.append({
        'name': model.name,
        'kernel': model.kernel,
        'd_nm': model.d_nm,
        'kappa': model.kappa,
        'r_star_nm': model.r_star_nm,
        'mu': model.mu,
        'binding_energy_mev': res.binding_energy_mev,
        'binding_energy_ha': res.binding_energy_ha,
        'mean_r_nm': res.mean_r_nm,
        'rms_r_nm': res.rms_r_nm,
        'mode_r_nm': res.mode_r_nm,
        'prob_below_0p3nm': res.prob_below_0p3nm,
    })

  if args.check:
    _run_checks(results)

  if args.csv is not None:
    fieldnames = list(rows[0].keys())
    if args.csv == '-':
      writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
      writer.writeheader()
      writer.writerows(rows)
    else:
      with open(args.csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
  else:
    header = (
        f'{"case":16s} {"Eb(meV)":>10s} {"Eb(Ha)":>11s} '
        f'{"<r>(nm)":>9s} {"rms(nm)":>9s} {"mode(nm)":>9s} {"P(<0.3nm)":>10s}'
    )
    print(header)
    print('-' * len(header))
    for row in rows:
      print(
          f'{row["name"]:16s} {row["binding_energy_mev"]:10.4f} '
          f'{row["binding_energy_ha"]:11.7f} {row["mean_r_nm"]:9.4f} '
          f'{row["rms_r_nm"]:9.4f} {row["mode_r_nm"]:9.4f} '
          f'{row["prob_below_0p3nm"]:10.5f}'
      )
    if args.check:
      print('\nAll checks PASSED.')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
