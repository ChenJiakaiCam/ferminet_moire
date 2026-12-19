"""Strained 0-deg P-MoSe2 Q-valley config (nu=1, unpolarized, 4x4, valley_index=2, delta_t=+9 meV, 1x1 primitive-cell ae features, eta=0.28, no Kaxiras)."""

from ferminet.configs import tmose2_0deg_cb_wigner
import ml_collections

finalize = tmose2_0deg_cb_wigner.finalize


def get_config() -> ml_collections.ConfigDict:
  """Returns ConfigDict for strained 0-deg tMoSe2 at nu=1 (4x4, primitive_lattice ae, eta=0.28, no Kaxiras)."""
  return tmose2_0deg_cb_wigner.build_preset_config(
      nu=1.0,
      supercell_matrix=((4, 0), (0, 4)),
      config_module='.tmose2_0deg_cb_nu1_unpol_4x4_valley2_dt9_primlat_eta0p28_nokax',
      valley_index=2,
      delta_t_mev=9.0,
      eta_pinning=0.28,
      deformation_model='none',
      include_heterostrain_deformation=False,
  )
