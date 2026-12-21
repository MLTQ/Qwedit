add_library(qwedit_kernels STATIC
  common/gemm.cu
  dit/dit_ops.cu
  attn/flash_attn.cu
  gdn/gdn_ops.cu
  vae/vae_ops.cu
)
target_link_libraries(qwedit_kernels PUBLIC
  qwedit_core
  CUDA::cudart
  CUDA::cublas
)
