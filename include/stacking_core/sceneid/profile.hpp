#pragma once

#include <stacking_core/sceneid/types.hpp>

namespace stacking_core {

// Platform profiles: the configuration defaults with the pose prior scales of
// each platform's placement and settling error, and the consensus round
// budget those scales need.
[[nodiscard]] sceneid_config_t sceneid_tabletop_config();
[[nodiscard]] sceneid_config_t sceneid_excavator_config();

} // namespace stacking_core
