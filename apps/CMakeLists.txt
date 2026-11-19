# add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
add_executable(tcore
    main.cpp
)
target_link_libraries(tcore PRIVATE
    tencore
)

find_package(CUDAToolkit REQUIRED)

set(KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/gemm_ladder/kernels")
set(COMMON_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/gemm_ladder/common.cu")
set(launcher "${CMAKE_CURRENT_SOURCE_DIR}/gemm_ladder/launcher.cu")

set(GEMM_SOURCES
   

    ${KERNEL_DIR}/0_sgemm_naive.cu
    ${KERNEL_DIR}/1_sgemm_shared.cu
    ${KERNEL_DIR}/2_sgemm_1d_tiling.cu
    ${KERNEL_DIR}/3_sgemm_2d_tiling.cu
    ${KERNEL_DIR}/4_sgemm_vec_smem.cu
    ${KERNEL_DIR}/5_sgemm_transpose_smem.cu
    ${KERNEL_DIR}/6_sgemm_double_buffer.cu
    ${KERNEL_DIR}/7_sgemm_double_buffer_async.cu
    ${KERNEL_DIR}/8_sgemm_async_without_transpose.cu
    ${KERNEL_DIR}/9_sgemm_l2_swizzling.cu
    ${KERNEL_DIR}/10_hgemm_mma_ptx.cu
    ${KERNEL_DIR}/11_hgemm_xor_double_buffer.cu
    ${KERNEL_DIR}/12_hgemm_multistage.cu
    ${KERNEL_DIR}/13_hgemm_final.cu
)

add_executable(benchmark ${GEMM_SOURCES} ${COMMON_SOURCE})
add_executable(benchmark2 ${GEMM_SOURCES} ${launcher})
foreach(target benchmark benchmark2)
target_include_directories(${target} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/gemm_ladder"
    "${KERNEL_DIR}"
)

target_link_libraries(${target} PRIVATE
    CUDA::cudart
    CUDA::cublas
)
endforeach()