#include "bindings_common.hpp"

namespace stacking_core::python { void bind_cuda(nanobind::module_&); }
namespace stacking_core::python { void bind_sceneid(nanobind::module_&); }
namespace stacking_core::python { void bind_scoring(nanobind::module_&); }

namespace nb = nanobind;

NB_MODULE(_native, module) {
  module.doc() = "Python bindings for stacking-core";

  stacking_core::python::bind_simulation(module);
  stacking_core::python::bind_scene(module);
  stacking_core::python::bind_cuda(module);
  stacking_core::python::bind_kinematics(module);
  stacking_core::python::bind_planner_types(module);
  stacking_core::python::bind_sceneid(module);
  stacking_core::python::bind_scoring(module);
  stacking_core::python::bind_planner_grasp(module);
  stacking_core::python::bind_planner_motion(module);
  stacking_core::python::bind_planner_pick_place(module);
  stacking_core::python::bind_planner_excavator(module);
}
