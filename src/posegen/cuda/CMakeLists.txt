add_library(stacking-core-posegen-cuda STATIC
  batch.cpp force.cpp force.cu
  pose_generator.cpp pose_graph.cu pose_objective.cu pose_step.cu)
add_library(stacking-core::posegen-cuda ALIAS stacking-core-posegen-cuda)
target_compile_features(stacking-core-posegen-cuda PUBLIC cxx_std_20)
target_link_libraries(stacking-core-posegen-cuda PUBLIC stacking-core-cuda stacking-core-posegen PRIVATE CUDA::cudart)
set_target_properties(stacking-core-posegen-cuda PROPERTIES
  EXPORT_NAME posegen-cuda CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
install(TARGETS stacking-core-posegen-cuda EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
