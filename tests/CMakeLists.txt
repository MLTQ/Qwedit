add_executable(qwedit_kernel_tests kernel_tests.cu)
target_link_libraries(qwedit_kernel_tests PRIVATE
  qwedit_core
  qwedit_text
  qwedit_kernels
)
add_test(NAME kernel_oracles COMMAND qwedit_kernel_tests)

add_executable(qwedit_stage_oracle stage_oracle.cu)
target_link_libraries(qwedit_stage_oracle PRIVATE
  qwedit_core
  qwedit_moss
)
