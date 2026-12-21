add_library(qwedit_moss STATIC
  scheduler.cpp
  text_encoder.cu
  dit.cu
  vae.cu
  pipeline.cu
  engine_factory.cpp
)
target_link_libraries(qwedit_moss PUBLIC
  qwedit_core
  qwedit_text
  qwedit_kernels
)
