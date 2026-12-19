"""Strained 0-deg P-MoSe2 two-valley +-Q_1/+-Q_2 config (nu=4, unpolarized, 2x2, 3e/cell in +-Q_1 + 1e/cell in +-Q_2, delta_t=+9 meV, simulation-supercell ae features, eta=0.28, no Kaxiras)."""

from ferminet.configs import tmose2_0deg_cb_wigner
import ml_collections


def finalize(cfg: ml_collections.ConfigDict) -> ml_collections.ConfigDict:
  """Finalizes config with simulation-supercell single-particle features."""
  cfg = tmose2_0deg_cb_wigner.finalize(cfg)
  with cfg.ignore_type():
    fl_kwargs = dict(cfg.network.make_feature_layer_kwargs)
    fl_kwargs['primitive_lattice'] = None
    cfg.network.make_feature_layer_kwargs = fl_kwargs
  return cfg


def get_config() -> ml_collections.ConfigDict:
  """Returns ConfigDict for strained two-valley 0-deg tMoSe2 at nu=4 (2x2, primitive_lattice=None sim-cell ae, nspins=(6,6,2,2))."""
  cfg = tmose2_0deg_cb_wigner.build_preset_config(
      nu=4.0,
      supercell_matrix=((2, 0), (0, 2)),
      config_module='.tmose2_0deg_cb_nu4_unpol_2x2_q1q2_dt9_eta0p28_nokax',
      valley_index=2,
      valley_index_q2=1,
      delta_t_mev=9.0,
      delta_t_q2_mev=9.0,
      two_valley=True,
      q1_electrons_per_cell=3,
      eta_pinning=0.28,
      deformation_model='none',
      include_heterostrain_deformation=False,
  )
  cfg.pretrain.method = 'uhf'
  cfg.pretrain.iterations = 1000
  cfg = finalize(cfg)
  with cfg.ignore_type():
    cfg.system.set_molecule = finalize
  return cfg
