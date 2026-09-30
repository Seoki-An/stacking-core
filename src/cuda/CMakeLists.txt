add_library(stacking-core-cuda STATIC packing.cpp context.cpp storage.cu queries.cu pairs.cu)
add_library(stacking-core::cuda ALIAS stacking-core-cuda)
target_compile_features(stacking-core-cuda PUBLIC cxx_std_20)
target_link_libraries(stacking-core-cuda PUBLIC stacking-core-core PRIVATE CUDA::cudart)
set_target_properties(stacking-core-cuda PROPERTIES
  EXPORT_NAME cuda CXX_EXTENSIONS OFF CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
install(TARGETS stacking-core-cuda EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
