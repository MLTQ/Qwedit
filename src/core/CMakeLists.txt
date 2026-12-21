add_library(qwedit_core STATIC
  device.cu
  qpack.cpp
  png_io.cpp
)
target_link_libraries(qwedit_core PUBLIC
  qwedit_headers
  qwedit_third_party
  CUDA::cudart
  CUDA::cublas
  PNG::PNG
  JPEG::JPEG
)
