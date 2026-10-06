add_executable(stacking-core-sceneid-test sceneid_test.cpp)
target_link_libraries(stacking-core-sceneid-test PRIVATE stacking-core-sceneid)
add_test(NAME stacking-core.sceneid COMMAND stacking-core-sceneid-test)

if(STACKING_CORE_ENABLE_CUDA)
  add_executable(stacking-core-sceneid-cuda-test sceneid_test.cpp)
  target_link_libraries(stacking-core-sceneid-cuda-test
    PRIVATE stacking-core-sceneid-cuda CUDA::cudart)
  target_compile_definitions(stacking-core-sceneid-cuda-test
    PRIVATE STACKING_CORE_SCENEID_TEST_CUDA=1)
  add_test(NAME stacking-core.sceneid-cuda COMMAND stacking-core-sceneid-cuda-test)
  set_tests_properties(stacking-core.sceneid-cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()
