add_library(stacking-core-contact-force STATIC cone_qp.cpp graph_admm.cpp)
add_library(stacking-core::contact-force ALIAS stacking-core-contact-force)
target_compile_features(stacking-core-contact-force PUBLIC cxx_std_20)
target_link_libraries(stacking-core-contact-force PUBLIC stacking-core-core)
set_target_properties(stacking-core-contact-force PROPERTIES
  EXPORT_NAME contact-force CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
install(TARGETS stacking-core-contact-force EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
