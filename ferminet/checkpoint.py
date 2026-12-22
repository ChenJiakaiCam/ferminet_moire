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

"""Super simple checkpoints using numpy."""

import dataclasses
import datetime
import json
import os
from typing import Any, Mapping, Optional
import zipfile

from absl import logging
from ferminet import networks
from ferminet import observables
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np
import re

def _broadcast_str(value: Optional[str]) -> Optional[str]:
  """Broadcasts an optional string from host 0 to all hosts."""
  if jax.process_count() == 1:
    return value
  encoded = (value or '').encode('utf-8')
  length = int(
      multihost_utils.broadcast_one_to_all(
          jnp.asarray([len(encoded)], dtype=jnp.int32)
      )[0]
  )
  if length == 0:
    return None
  if jax.process_index() == 0:
    buf = np.frombuffer(encoded, dtype=np.uint8)
  else:
    buf = np.zeros(length, dtype=np.uint8)
  buf = multihost_utils.broadcast_one_to_all(buf)
  return bytes(buf).decode('utf-8')


def find_last_checkpoint(ckpt_path: Optional[str] = None) -> Optional[str]:
  """Finds most recent valid checkpoint in a directory.

  Args:
    ckpt_path: Directory containing checkpoints.

  Returns:
    Last QMC checkpoint (ordered by sorting all checkpoints by name in reverse)
    or None if no valid checkpoint is found or ckpt_path is not given or doesn't
    exist. A checkpoint is regarded as not valid if it cannot be read
    successfully using np.load.
  """
  # Only the first host checks for the last checkpoint, and broadcasts the result to all other hosts.
  chosen = None
  if jax.process_index() == 0:
    if ckpt_path and os.path.exists(ckpt_path):
      files = [
          f
          for f in os.listdir(ckpt_path)
          if re.fullmatch(r'qmcjax_ckpt_\d+\.npz', f)
      ]
      # Sort numerically by iteration number so steps >= 1,000,000 sort after 999,999.
      files.sort(
          key=lambda f: int(f[len('qmcjax_ckpt_') : -len('.npz')]),
          reverse=True,
      )
      # Handle case where last checkpoint is corrupt/empty.
      for file in files:
        fname = os.path.join(ckpt_path, file)
        with open(fname, 'rb') as f:
          try:
            np.load(f, allow_pickle=True)
            chosen = fname
            break
          except (OSError, EOFError, zipfile.BadZipFile):
            logging.info(
                'Error loading checkpoint %s. Trying next checkpoint...', fname
            )
  return _broadcast_str(chosen)


def create_save_path(save_path: Optional[str]) -> str:
  """Creates the directory for saving checkpoints, if it doesn't exist.

  Args:
    save_path: directory to use. If false, create a directory in the working
      directory based upon the current time.

  Returns:
    Path to save checkpoints to.
  """
  timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H:%M:%S')
  default_save_path = os.path.join(os.getcwd(), f'ferminet_{timestamp}')
  ckpt_save_path = _broadcast_str(save_path or default_save_path)
  assert ckpt_save_path is not None
  if jax.process_index() == 0 and not os.path.isdir(ckpt_save_path):
    os.makedirs(ckpt_save_path, exist_ok=True)
  if jax.process_count() > 1:
    multihost_utils.sync_global_devices('checkpoint_save_path_ready')
  return ckpt_save_path


def get_restore_path(restore_path: Optional[str] = None) -> Optional[str]:
  """Gets the path containing checkpoints from a previous calculation.

  Args:
    restore_path: path to checkpoints.

  Returns:
    The path or None if restore_path is falsy.
  """
  if restore_path:
    ckpt_restore_path = restore_path
  else:
    ckpt_restore_path = None
  return ckpt_restore_path


def save(save_path: str,
         t: int,
         data: networks.FermiNetData,
         params,
         opt_state,
         mcmc_width,
         density_state: Optional[observables.DensityState] = None,
         *,
         agp_layout: Optional[Mapping[str, Any]] = None) -> str:
  """Saves checkpoint information to a npz file.

  Args:
    save_path: path to directory to save checkpoint to. The checkpoint file is
      save_path/qmcjax_ckpt_$t.npz, where $t is the number of completed
      iterations.
    t: number of completed iterations.
    data: MCMC walker configurations.
    params: pytree of network parameters.
    opt_state: optimization state.
    mcmc_width: width to use in the MCMC proposal distribution.
    density_state: optional state of the density matrix calculation
    agp_layout: optional JSON-serializable AGP layout metadata saved separately
      from the parameter pytree (omitted when None so Slater checkpoints are
      unchanged).

  Returns:
    path to checkpoint file.
  """
  ckpt_filename = os.path.join(save_path, f'qmcjax_ckpt_{t:06d}.npz')
  tmp_filename = f'{ckpt_filename}.tmp.{os.getpid()}'
  logging.info('Saving checkpoint %s', ckpt_filename)
  extra = {} if agp_layout is None else {'agp_layout': json.dumps(agp_layout)}
  with open(tmp_filename, 'wb') as f:
    np.savez(
        f,
        t=t,
        data=dataclasses.asdict(data),  # pyrefly: ignore[bad-argument-type]
        params=params,
        opt_state=np.asarray(opt_state, dtype=object),
        mcmc_width=mcmc_width,
        density_state=(dataclasses.asdict(density_state)  # pyrefly: ignore[bad-argument-type]
                       if density_state else None),
        **extra)
  os.replace(tmp_filename, ckpt_filename)
  return ckpt_filename


def _agp_layouts_match(
    saved: Any,
    expected: Any,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> bool:
  """Recursively compares AGP layout metadata with float tolerance.

  Enforces exact equality on dictionary keys, sequence lengths, strings,
  booleans, integers, and None, while comparing floating-point scalars with
  ``np.isclose(..., rtol=rtol, atol=atol, equal_nan=False)`` so tiny cross-BLAS
  rounding differences in fitted ``pair_gaussians`` do not falsely reject
  compatible checkpoints.
  """
  if isinstance(saved, Mapping) or isinstance(expected, Mapping):
    if not (isinstance(saved, Mapping) and isinstance(expected, Mapping)):
      return False
    if set(saved.keys()) != set(expected.keys()):
      return False
    return all(
        _agp_layouts_match(saved[k], expected[k], rtol=rtol, atol=atol)
        for k in saved
    )
  if isinstance(saved, (list, tuple)) or isinstance(expected, (list, tuple)):
    if not (
        isinstance(saved, (list, tuple))
        and isinstance(expected, (list, tuple))
    ):
      return False
    if len(saved) != len(expected):
      return False
    return all(
        _agp_layouts_match(a, b, rtol=rtol, atol=atol)
        for a, b in zip(saved, expected)
    )
  if isinstance(saved, (bool, np.bool_)) or isinstance(
      expected, (bool, np.bool_)
  ):
    return (
        isinstance(saved, (bool, np.bool_))
        and isinstance(expected, (bool, np.bool_))
        and bool(saved) == bool(expected)
    )
  if isinstance(saved, (int, np.integer)) or isinstance(
      expected, (int, np.integer)
  ):
    return (
        isinstance(saved, (int, np.integer))
        and isinstance(expected, (int, np.integer))
        and int(saved) == int(expected)
    )
  if isinstance(saved, (float, np.floating)) and isinstance(
      expected, (float, np.floating)
  ):
    return bool(
        np.isclose(
            float(saved), float(expected), rtol=rtol, atol=atol, equal_nan=False
        )
    )
  if saved is None or expected is None:
    return saved is None and expected is None
  if isinstance(saved, str) or isinstance(expected, str):
    return (
        isinstance(saved, str)
        and isinstance(expected, str)
        and saved == expected
    )
  return type(saved) is type(expected) and bool(saved == expected)


def restore(restore_filename: str,
            batch_size: Optional[int] = None,
            *,
            expected_agp_layout: Optional[Mapping[str, Any]] = None):
  """Restores data saved in a checkpoint.

  Args:
    restore_filename: filename containing checkpoint.
    batch_size: total batch size to be used. If present, check the data saved in
      the checkpoint is consistent with the batch size requested for the
      calculation.
    expected_agp_layout: optional AGP layout metadata to validate against the
      checkpoint. When None (default), no AGP layout check is enforced so
      existing standalone evaluation scripts continue to work unchanged.

  Returns:
    (t, data, params, opt_state, mcmc_width) tuple, where
    t: number of completed iterations.
    data: MCMC walker configurations.
    params: pytree of network parameters.
    opt_state: optimization state.
    mcmc_width: width to use in the MCMC proposal distribution.
    density_state: optional state of the density matrix calculation

  Raises:
    ValueError: if the total batch size is not equal to the number of MCMC
    configurations in data, if the total number of MCMC configurations is not
    divisible by the total number of devices, or if ``expected_agp_layout``
    does not match the checkpoint.
  """
  logging.info('Loading checkpoint %s', restore_filename)
  with open(restore_filename, 'rb') as f:
    ckpt_data = np.load(f, allow_pickle=True)
    # Retrieve data from npz file. Non-array variables need to be converted back
    # to natives types using .tolist().
    t = ckpt_data['t'].tolist() + 1  # Return the iterations completed.
    data = networks.FermiNetData(**ckpt_data['data'].item())
    params = ckpt_data['params'].tolist()
    if expected_agp_layout is not None:
      if not isinstance(params, Mapping) or 'agp' not in params:
        raise ValueError(
            'Expected AGP parameters in checkpoint, but none were found '
            '(is this a Slater FermiNet checkpoint?).'
        )
      if 'agp_layout' in ckpt_data:
        saved = json.loads(ckpt_data['agp_layout'].item())
        if not _agp_layouts_match(saved, dict(expected_agp_layout)):
          raise ValueError(
              f'AGP checkpoint layout mismatch: saved {saved}, '
              f'requested {dict(expected_agp_layout)}.'
          )
      else:
        logging.warning(
            'Legacy AGP checkpoint %s has no agp_layout metadata. Verify '
            'nspins, agp_pairing, full_det, and agp_two_electron_symmetric.',
            restore_filename,
        )
    opt_state = ckpt_data['opt_state'].tolist()
    mcmc_width = jnp.array(ckpt_data['mcmc_width'].tolist())
    if ckpt_data['density_state']:
      density_state = observables.DensityState(
          **ckpt_data['density_state'].item())
    else:
      density_state = None
    total_devices = jax.device_count()
    local_devices = jax.local_device_count()
    ckpt_local_devices = int(mcmc_width.shape[0])

    def _re_replicate(x):
      if isinstance(x, (np.ndarray, jax.Array)):
        if x.ndim < 1 or x.shape[0] != ckpt_local_devices:
          raise ValueError(
              f'Expected replicated leaf leading dimension '
              f'{ckpt_local_devices}, got shape {x.shape}.'
          )
        return jnp.repeat(jnp.asarray(x[:1]), local_devices, axis=0)
      return x

    if ckpt_local_devices != local_devices:
      logging.info(
          'Re-replicating checkpoint state from %d to %d local devices.',
          ckpt_local_devices,
          local_devices,
      )
      params = jax.tree_util.tree_map(_re_replicate, params)
      if opt_state is not None:
        opt_state = jax.tree_util.tree_map(_re_replicate, opt_state)
      mcmc_width = _re_replicate(mcmc_width)

    total_walkers = data.positions.shape[0] * data.positions.shape[1]
    target_walkers = batch_size or total_walkers
    if target_walkers > total_walkers:
      raise ValueError(
          f'Wrong batch size in loaded data. Expected {batch_size}, found '
          f'{total_walkers}.')
    if target_walkers < total_walkers:
      logging.info(
          'Subsampling walkers in checkpoint from %d to %d.',
          total_walkers,
          target_walkers,
      )

    if target_walkers % total_devices != 0:
      raise ValueError(
          f'Target walkers {target_walkers} not divisible by '
          f'{total_devices} total devices.'
      )

    # Slice the data and distribute it to the local devices on each host
    host_idx = jax.process_index()
    start = host_idx * local_devices
    end = start + local_devices

    def _slice_host(x):
      x = np.asarray(x)
      x = x.reshape((total_walkers,) + x.shape[2:])[:target_walkers]
      per_device = target_walkers // total_devices
      x = x.reshape((total_devices, per_device) + x.shape[1:])
      return x[start:end]

    data = networks.FermiNetData(
        positions=_slice_host(data.positions),
        spins=_slice_host(data.spins),
        atoms=_slice_host(data.atoms),
        charges=_slice_host(data.charges),
    )
    if density_state is not None:
      density_move_width = (
          _re_replicate(density_state.move_width)
          if ckpt_local_devices != local_devices
          else density_state.move_width
      )
      density_state = observables.DensityState(
          t=density_state.t,
          positions=_slice_host(density_state.positions),
          probabilities=_slice_host(density_state.probabilities),
          move_width=density_move_width,
          pmove=density_state.pmove,
          mo_coeff=density_state.mo_coeff,
      )
  return t, data, params, opt_state, mcmc_width, density_state
