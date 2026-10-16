#include <stacking_core/sceneid/profile.hpp>

namespace stacking_core {

sceneid_config_t sceneid_tabletop_config() {
  return sceneid_config_t {};
}

// Hydraulic placement and settling of metre-scale stones leave centimetres
// of position error; orientation error is set by settling, as on tabletop.
// Occluded lower layers settle slowly under the weaker prior, so consensus
// gets a larger round budget.
sceneid_config_t sceneid_excavator_config() {
  sceneid_config_t config;
  config.translation_sigma = 0.05;
  config.consensus_max_iterations = 100;
  return config;
}

} // namespace stacking_core
