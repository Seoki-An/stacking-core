add_library(stacking-core-sceneid STATIC
  scan.cpp
  chart.cpp
  scene_state.cpp
  evidence.cpp
  physical_force.cpp
  evaluation.cpp
  solver.cpp
  consensus.cpp
  physical.cpp
  profile.cpp)
add_library(stacking-core::sceneid ALIAS stacking-core-sceneid)
target_compile_features(stacking-core-sceneid PUBLIC cxx_std_20)
target_link_libraries(stacking-core-sceneid PUBLIC stacking-core-core
  PRIVATE stacking-core-contact-force)
set_target_properties(stacking-core-sceneid PROPERTIES
  EXPORT_NAME sceneid CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
install(TARGETS stacking-core-sceneid EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
