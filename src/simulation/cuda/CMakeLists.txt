add_library(stacking-core-simulation-cuda STATIC constraint_solver.cpp constraint_solver.cu simulator.cpp simulator.cu)
add_library(stacking-core::simulation-cuda ALIAS stacking-core-simulation-cuda)
target_compile_features(stacking-core-simulation-cuda PUBLIC cxx_std_20)
target_link_libraries(stacking-core-simulation-cuda PUBLIC stacking-core-cuda stacking-core-simulation PRIVATE CUDA::cudart)
set_target_properties(stacking-core-simulation-cuda PROPERTIES
  EXPORT_NAME simulation-cuda CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
install(TARGETS stacking-core-simulation-cuda EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
