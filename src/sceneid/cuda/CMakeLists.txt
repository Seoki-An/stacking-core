add_library(stacking-core-sceneid-cuda STATIC
  scan_cuda.cpp
  scan_kernel.cu)
add_library(stacking-core::sceneid-cuda ALIAS stacking-core-sceneid-cuda)
target_compile_features(stacking-core-sceneid-cuda PUBLIC cxx_std_20)
target_link_libraries(stacking-core-sceneid-cuda
  PUBLIC stacking-core-sceneid
  PRIVATE CUDA::cudart)
set_target_properties(stacking-core-sceneid-cuda PROPERTIES
  EXPORT_NAME sceneid-cuda CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
install(TARGETS stacking-core-sceneid-cuda EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
