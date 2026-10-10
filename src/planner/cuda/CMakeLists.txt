add_library(stacking-core-planner-cuda STATIC assembly.cpp grasp_force.cpp grasp_force.cu hand.cpp joint.cpp joint_lane.cu lane.cpp lane.cu motion_batcher.cpp motion_lane.cpp motion_path.cpp motion_refiner.cpp motion_refiner.cu robot.cpp
  refiner.cpp refiner.cu)
add_library(stacking-core::planner-cuda ALIAS stacking-core-planner-cuda)
target_compile_features(stacking-core-planner-cuda PUBLIC cxx_std_20)
target_link_libraries(stacking-core-planner-cuda PUBLIC stacking-core-cuda stacking-core-planner PRIVATE CUDA::cudart)
set_target_properties(stacking-core-planner-cuda PROPERTIES
  EXPORT_NAME planner-cuda CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
install(TARGETS stacking-core-planner-cuda EXPORT stacking-core-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
