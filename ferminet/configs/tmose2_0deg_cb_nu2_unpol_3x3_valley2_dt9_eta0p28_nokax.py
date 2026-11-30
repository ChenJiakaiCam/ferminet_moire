"""Strained 0-deg P-MoSe2 Q-valley config (nu=2, unpolarized, 3x3, valley_index=2, delta_t=+9 meV, simulation-supercell ae features, eta=0.28, no Kaxiras)."""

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
  """Returns ConfigDict for strained 0-deg tMoSe2 at nu=2 (3x3, primitive_lattice=None sim-cell ae, eta=0.28, no Kaxiras)."""
  cfg = tmose2_0deg_cb_wigner.build_preset_config(
      nu=2.0,
      supercell_matrix=((3, 0), (0, 3)),
      config_module='.tmose2_0deg_cb_nu2_unpol_3x3_valley2_dt9_eta0p28_nokax',
      valley_index=2,
      delta_t_mev=9.0,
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
