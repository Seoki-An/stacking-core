add_subdirectory(core)
add_subdirectory(simulation)
add_subdirectory(posegen)
add_subdirectory(sceneid)
add_subdirectory(planner)

if(STACKING_CORE_ENABLE_CUDA)
  add_subdirectory(cuda)
endif()
