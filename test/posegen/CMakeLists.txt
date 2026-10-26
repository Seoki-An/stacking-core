add_executable(stacking-core-posegen-test posegen_test.cpp)
target_link_libraries(
  stacking-core-posegen-test
  PRIVATE stacking-core::posegen
)
add_test(NAME stacking-core.posegen COMMAND stacking-core-posegen-test)

add_executable(stacking-core-hausdorff-test hausdorff_test.cpp)
target_link_libraries(stacking-core-hausdorff-test PRIVATE stacking-core::posegen)
add_test(NAME stacking-core.hausdorff COMMAND stacking-core-hausdorff-test)
