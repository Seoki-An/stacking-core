add_executable(stacking-core-cuda-test cuda_test.cpp append_test.cu)
target_link_libraries(stacking-core-cuda-test PRIVATE stacking-core-posegen-cuda CUDA::cudart)
set_target_properties(stacking-core-cuda-test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
add_test(NAME stacking-core.cuda-packing COMMAND stacking-core-cuda-test --host)
add_test(NAME stacking-core.cuda-workspace COMMAND stacking-core-cuda-test)
set_tests_properties(stacking-core.cuda-workspace PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-geometry-test geometry_test.cpp)
target_link_libraries(stacking-core-cuda-geometry-test PRIVATE stacking-core-posegen-cuda CUDA::cudart)
add_test(NAME stacking-core.cuda-geometry COMMAND stacking-core-cuda-geometry-test)
set_tests_properties(stacking-core.cuda-geometry PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-query-benchmark ../../benchmarks/cuda_queries.cpp)
target_link_libraries(stacking-core-cuda-query-benchmark PRIVATE stacking-core-cuda)

add_executable(stacking-core-cuda-force-test force_test.cpp force_sweep_test.cpp)
target_link_libraries(stacking-core-cuda-force-test PRIVATE stacking-core-posegen-cuda CUDA::cudart)
add_test(NAME stacking-core.cuda-force COMMAND stacking-core-cuda-force-test)
set_tests_properties(stacking-core.cuda-force PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-posegen-test posegen_test.cpp)
target_link_libraries(stacking-core-cuda-posegen-test PRIVATE stacking-core-posegen-cuda)
add_test(NAME stacking-core.cuda-posegen COMMAND stacking-core-cuda-posegen-test)
set_tests_properties(stacking-core.cuda-posegen PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-simulation-test simulation_test.cpp)
target_link_libraries(stacking-core-cuda-simulation-test PRIVATE stacking-core-simulation-cuda)
add_test(NAME stacking-core.cuda-simulation-constraints COMMAND stacking-core-cuda-simulation-test)
set_tests_properties(stacking-core.cuda-simulation-constraints PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-simulation-benchmark EXCLUDE_FROM_ALL ../../benchmarks/cuda_simulation.cpp)
target_link_libraries(stacking-core-cuda-simulation-benchmark PRIVATE stacking-core-simulation-cuda Threads::Threads)

add_executable(stacking-core-cuda-simulator-test simulator_test.cpp simulation_math_test.cu)
target_link_libraries(stacking-core-cuda-simulator-test PRIVATE stacking-core-simulation-cuda CUDA::cudart)
target_compile_definitions(stacking-core-cuda-simulator-test PRIVATE
  SIMULATION_FAILED_PAIR="${PROJECT_SOURCE_DIR}/benchmarks/data/simulation-failed-pair-3d.txt")
set_target_properties(stacking-core-cuda-simulator-test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME stacking-core.cuda-simulator COMMAND stacking-core-cuda-simulator-test)
set_tests_properties(stacking-core.cuda-simulator PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-contact-diagnosis EXCLUDE_FROM_ALL ../../benchmarks/cuda_contact_diagnosis.cpp)
target_link_libraries(stacking-core-cuda-contact-diagnosis PRIVATE stacking-core-cuda CUDA::cudart)

add_executable(stacking-core-cuda-grasp-force-test grasp_force_test.cpp)
target_link_libraries(stacking-core-cuda-grasp-force-test PRIVATE
  stacking-core-planner-cuda CUDA::cudart)
add_test(NAME stacking-core.cuda-grasp-force COMMAND stacking-core-cuda-grasp-force-test)
set_tests_properties(stacking-core.cuda-grasp-force PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-grasp-hand-test grasp_hand_test.cu)
target_link_libraries(stacking-core-cuda-grasp-hand-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
target_compile_definitions(stacking-core-cuda-grasp-hand-test PRIVATE
  GRASP_REFERENCE_URDF="${PROJECT_SOURCE_DIR}/test/planner/assets/grasp_reference.urdf")
set_target_properties(stacking-core-cuda-grasp-hand-test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME stacking-core.cuda-grasp-hand COMMAND stacking-core-cuda-grasp-hand-test)
set_tests_properties(stacking-core.cuda-grasp-hand PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-grasp-assembly-test grasp_assembly_test.cu)
target_link_libraries(stacking-core-cuda-grasp-assembly-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
set_target_properties(stacking-core-cuda-grasp-assembly-test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME stacking-core.cuda-grasp-assembly COMMAND stacking-core-cuda-grasp-assembly-test)
set_tests_properties(stacking-core.cuda-grasp-assembly PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-grasp-lane-test grasp_lane_test.cu)
target_link_libraries(stacking-core-cuda-grasp-lane-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
set_target_properties(stacking-core-cuda-grasp-lane-test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME stacking-core.cuda-grasp-lane COMMAND stacking-core-cuda-grasp-lane-test)
set_tests_properties(stacking-core.cuda-grasp-lane PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-grasp-refiner-test grasp_refiner_test.cpp)
target_link_libraries(stacking-core-cuda-grasp-refiner-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
add_test(NAME stacking-core.cuda-grasp-refiner COMMAND stacking-core-cuda-grasp-refiner-test)
set_tests_properties(stacking-core.cuda-grasp-refiner PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-joint-grasp-test joint_grasp_test.cpp)
target_link_libraries(stacking-core-cuda-joint-grasp-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
add_test(NAME stacking-core.cuda-joint-grasp COMMAND stacking-core-cuda-joint-grasp-test)
set_tests_properties(stacking-core.cuda-joint-grasp PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-grasp-simulation-test grasp_simulation_test.cpp)
target_link_libraries(stacking-core-cuda-grasp-simulation-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
add_test(NAME stacking-core.cuda-grasp-simulation COMMAND stacking-core-cuda-grasp-simulation-test)
set_tests_properties(stacking-core.cuda-grasp-simulation PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-motion-robot-test motion_robot_test.cu)
target_link_libraries(stacking-core-cuda-motion-robot-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
target_compile_definitions(stacking-core-cuda-motion-robot-test PRIVATE
  EXCAVATOR_URDF="${PROJECT_SOURCE_DIR}/test/planner/assets/excavator_kinematics.urdf")
set_target_properties(stacking-core-cuda-motion-robot-test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME stacking-core.cuda-motion-robot COMMAND stacking-core-cuda-motion-robot-test)
set_tests_properties(stacking-core.cuda-motion-robot PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-motion-path-test motion_path_test.cu)
target_link_libraries(stacking-core-cuda-motion-path-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
target_compile_definitions(stacking-core-cuda-motion-path-test PRIVATE
  EXCAVATOR_URDF="${PROJECT_SOURCE_DIR}/test/planner/assets/excavator_kinematics.urdf")
set_target_properties(stacking-core-cuda-motion-path-test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME stacking-core.cuda-motion-path COMMAND stacking-core-cuda-motion-path-test)
set_tests_properties(stacking-core.cuda-motion-path PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-motion-lane-test motion_lane_test.cu)
target_link_libraries(stacking-core-cuda-motion-lane-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
target_compile_definitions(stacking-core-cuda-motion-lane-test PRIVATE
  EXCAVATOR_URDF="${PROJECT_SOURCE_DIR}/test/planner/assets/excavator_kinematics.urdf")
set_target_properties(stacking-core-cuda-motion-lane-test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME stacking-core.cuda-motion-lane COMMAND stacking-core-cuda-motion-lane-test)
set_tests_properties(stacking-core.cuda-motion-lane PROPERTIES SKIP_RETURN_CODE 77)

add_executable(stacking-core-cuda-motion-solver-test motion_solver_test.cpp)
target_link_libraries(stacking-core-cuda-motion-solver-test PRIVATE stacking-core-planner-cuda CUDA::cudart)
target_compile_definitions(stacking-core-cuda-motion-solver-test PRIVATE
  EXCAVATOR_URDF="${PROJECT_SOURCE_DIR}/test/planner/assets/excavator_kinematics.urdf")
add_test(NAME stacking-core.cuda-motion-solver COMMAND stacking-core-cuda-motion-solver-test)
set_tests_properties(stacking-core.cuda-motion-solver PROPERTIES SKIP_RETURN_CODE 77)
