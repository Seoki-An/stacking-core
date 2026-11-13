add_library(stacking-core-scoring STATIC scoring.cpp)
add_library(stacking-core::scoring ALIAS stacking-core-scoring)
target_compile_features(stacking-core-scoring PUBLIC cxx_std_20)
target_link_libraries(stacking-core-scoring PUBLIC stacking-core-core)
set_target_properties(stacking-core-scoring PROPERTIES
  EXPORT_NAME scoring CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
install(TARGETS stacking-core-scoring EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
