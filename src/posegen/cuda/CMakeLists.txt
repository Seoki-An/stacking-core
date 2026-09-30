add_library(stacking-core-posegen-cuda STATIC batch.cpp)
add_library(stacking-core::posegen-cuda ALIAS stacking-core-posegen-cuda)
target_compile_features(stacking-core-posegen-cuda PUBLIC cxx_std_20)
target_link_libraries(stacking-core-posegen-cuda PUBLIC stacking-core-cuda stacking-core-posegen)
set_target_properties(stacking-core-posegen-cuda PROPERTIES
  EXPORT_NAME posegen-cuda CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
install(TARGETS stacking-core-posegen-cuda EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
