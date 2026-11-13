add_subdirectory(core)
add_subdirectory(contact_force)
add_subdirectory(simulation)
add_subdirectory(posegen)
add_subdirectory(sceneid)
add_subdirectory(scoring)
add_subdirectory(planner)
if(STACKING_CORE_ENABLE_CUDA)
  add_subdirectory(cuda)
  add_subdirectory(posegen/cuda)
  add_subdirectory(sceneid/cuda)
  add_subdirectory(simulation/cuda)
  add_subdirectory(planner/cuda)
endif()

# Convenience target for consumers that want every stacking-core module.
add_library(stacking-core INTERFACE)
add_library(stacking-core::stacking-core ALIAS stacking-core)
target_link_libraries(
  stacking-core
  INTERFACE
    stacking-core-simulation
    stacking-core-posegen
    stacking-core-sceneid
    stacking-core-scoring
    stacking-core-planner
)
set_target_properties(stacking-core PROPERTIES EXPORT_NAME stacking-core)

install(TARGETS stacking-core EXPORT stacking-core-targets)
install(
  DIRECTORY "${PROJECT_SOURCE_DIR}/include/"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
