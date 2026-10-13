#pragma once

#include <stacking_core/contact/limit_surface_4d.hpp>

namespace stacking_core {

// Projects (tangent_first, tangent_second, normal, torsion, moment_first,
// moment_second) while holding a positive normal impulse fixed. The first
// four components use the 4D limit surface. The moments about the patch axes
// keep the center of pressure inside the patch:
//   (moment_first / semi_axis_second)^2 +
//   (moment_second / semi_axis_first)^2 <= normal^2.
// A non-positive normal impulse projects to 0.
[[nodiscard]] Vector6 project_limit_surface_6d_impulse(
  Vector6 const& impulse_contact,
  Scalar friction,
  Scalar torsional_friction,
  elliptical_contact_patch_t const& patch,
  limit_surface_projection_config_t const& config = {});

}  // namespace stacking_core
