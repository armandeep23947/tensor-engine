# add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
add_executable(tcore
    main.cpp
)
target_link_libraries(tcore PRIVATE
    tencore
)

add_executable(sax
    saxpy.cu
)

target_link_libraries(sax PRIVATE
    gemm_utils
)

add_executable(sgemm
    sgemm_shared.cu
)

target_link_libraries(sgemm PRIVATE
    gemm_utils
)

add_executable(sgemm_tiling
    sgemm_1d_tiling.cu
)

target_link_libraries(sgemm_tiling PRIVATE
    gemm_utils
)

add_executable(sgemm_2d_tiling
    sgemm_2d_tiling.cu
)

target_link_libraries(sgemm_2d_tiling PRIVATE
    gemm_utils
)

add_executable(vectorize_smem_gmem
    vec_smem_gmem.cu
)

target_link_libraries(vectorize_smem_gmem PRIVATE
    gemm_utils
)

add_executable(sgemm_transpose
    sgemm_transpose_smem.cu
)

target_link_libraries(sgemm_transpose PRIVATE
    gemm_utils
)

add_executable(sgemm_double_buffer
    double_buffer.cu
)

target_link_libraries(sgemm_double_buffer PRIVATE
    gemm_utils
)

add_executable(sgemm_dbuffer_async
    double_buffer_async.cu
)

target_link_libraries(sgemm_dbuffer_async PRIVATE
    gemm_utils
)

add_executable(async_withoutTranspose
    async_without_tranpose.cu
)

target_link_libraries(async_withoutTranspose PRIVATE
    gemm_utils
)
#target_compile_options(async_withoutTranspose PRIVATE
#   $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
#)

add_executable(l2_swizzle
    l2_swizzling.cu
)

target_link_libraries(l2_swizzle PRIVATE
    gemm_utils cublas
)