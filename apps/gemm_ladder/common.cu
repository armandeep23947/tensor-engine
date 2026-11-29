
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <bits/stdc++.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iostream>
#include <vector>
#include <random>
#include "hgemm_selector.cuh"

using SgemmLauncher =
    void (*)(int,int,int,float*, float*, float* );

using HgemmLauncher =
    void (*)(int,int,int,__half*, __half*, float*);
struct inner_tile{
    int BM;
    int BN;
    int BK;
};

struct SgemmEntry {
    SgemmLauncher launch;
    inner_tile tile;
};

struct HgemmEntry {
    HgemmLauncher launch;
    inner_tile tile;
};

inline int round_up(int value, int alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

// SGEMM
void launch_sgemm_naive(int, int, int, float*, float*, float*);
void launch_sgemm_shared(int, int, int, float*, float*, float*);
void launch_sgemm_1d_tiling(int, int, int, float*, float*, float*);
void launch_sgemm_2d_tiling(int, int, int, float*, float*, float*);
void launch_sgemm_vec_smem(int, int, int, float*, float*, float*);
void launch_sgemm_transpose_smem(int, int, int, float*, float*, float*);
void launch_sgemm_double_buffer(int, int, int, float*, float*, float*);
void launch_sgemm_double_buffer_async(int, int, int, float*, float*, float*);
void launch_sgemm_async_without_transpose(int, int, int, float*, float*, float*);
void launch_sgemm_l2_swizzling(int, int, int, float*, float*, float*);

void launch_hgemm_mma_ptx(int, int, int, __half*, __half*, float*);
void launch_hgemm_xor_double_buffer(int, int, int, __half*, __half*, float*);
void launch_hgemm_multistage(int, int, int, __half*, __half*, float*);
void launch_hgemm_final(int, int, int, __half*, __half*, float*);
std::unordered_map<std::string, SgemmEntry> sgemm_registry = {

    {"0_sgemm_naive", {launch_sgemm_naive, {16,16,1}}},
    {"1_sgemm_shared", {launch_sgemm_shared, {16,16,16}}},
    {"2_sgemm_1d_tiling", {launch_sgemm_1d_tiling, {64,64,8}}},
    {"3_sgemm_2d_tiling", {launch_sgemm_2d_tiling, {128,128,8}}},
    {"4_sgemm_vec_smem", {launch_sgemm_vec_smem, {128,128,8}}},
    {"5_sgemm_transpose_smem", {launch_sgemm_transpose_smem, {128,128,8}}},
    {"6_sgemm_double_buffer", {launch_sgemm_double_buffer, {128,128,8}}},
    {"7_sgemm_double_buffer_async", {launch_sgemm_double_buffer_async, {128,128,8}}},
    {"8_sgemm_async_without_transpose", {launch_sgemm_async_without_transpose, {128,128,8}}},
    {"9_sgemm_l2_swizzling", {launch_sgemm_l2_swizzling, {128,128,8}}}

};
std::unordered_map<std::string, HgemmEntry> hgemm_registry = {

    {"10_hgemm_mma_ptx", {launch_hgemm_mma_ptx, {128,128,16}}},
    {"11_hgemm_xor_double_buffer", {launch_hgemm_xor_double_buffer, {128,128,16}}},
    {"12_hgemm_multistage", {launch_hgemm_multistage, {128,128,16}}},
    {"13_hgemm_final", {launch_hgemm_final, {128,128,32}}}

};
int run_sgemm(
    int M,
    int N,
    int K,
    const std::string& kernel_name,
    SgemmLauncher launch,
    inner_tile tile
) {

    int PM = round_up(M, tile.BM);
    int PN = round_up(N, tile.BN);
    int PK = round_up(K, tile.BK);

    size_t bytes_A = (size_t)PM * PK * sizeof(float);
    size_t bytes_B = (size_t)PK * PN * sizeof(float);
    size_t bytes_C = (size_t)PM * PN * sizeof(float);

    size_t bytes_A_cublas = (size_t)M * K * sizeof(float);
    size_t bytes_B_cublas = (size_t)K * N * sizeof(float);
    size_t bytes_C_cublas = (size_t)M * N * sizeof(float);

    std::vector<float> x((size_t)PM * PK, 0.0f);
    std::vector<float> y((size_t)PK * PN, 0.0f);

    std::vector<float> x_cublas((size_t)M * K, 0.0f);
    std::vector<float> y_cublas((size_t)K * N, 0.0f);

    std::vector<float> z((size_t)PM * PN, 0.0f);
    std::vector<float> cz((size_t)M * N, 0.0f);

    float *d_x, *d_y, *d_z, *d_cublas;
    float *d_x_cublas, *d_y_cublas;

    cudaMalloc((void**)&d_x, bytes_A);
    cudaMalloc((void**)&d_y, bytes_B);
    cudaMalloc((void**)&d_z, bytes_C);
    cudaMalloc((void**)&d_cublas, bytes_C_cublas);

    cudaMalloc((void**)&d_x_cublas, bytes_A_cublas);
    cudaMalloc((void**)&d_y_cublas, bytes_B_cublas);

    cudaMemset(d_z, 0, bytes_C);
    cudaMemset(d_cublas, 0, bytes_C_cublas);

    srand(42);

    for (size_t i = 0; i < (size_t)M * K; i++) {
        size_t row = i / K;
        size_t col = i % K;

        x[row * PK + col] = ((rand() % 5 - 2) * 0.25f);
    }

    for (size_t i = 0; i < (size_t)K * N; i++) {
        size_t row = i / N;
        size_t col = i % N;

        y[row * PN + col] = ((rand() % 5 - 2) * 0.25f);
    }

    for (int i = 0; i < M; i++) {
        std::copy_n(
            x.data() + (size_t)i * PK,
            K,
            x_cublas.data() + (size_t)i * K
        );
    }

    for (int i = 0; i < K; i++) {
        std::copy_n(
            y.data() + (size_t)i * PN,
            N,
            y_cublas.data() + (size_t)i * N
        );
    }

    cudaMemcpy(d_x, x.data(), bytes_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y.data(), bytes_B, cudaMemcpyHostToDevice);

    cudaMemcpy(
        d_x_cublas,
        x_cublas.data(),
        bytes_A_cublas,
        cudaMemcpyHostToDevice
    );

    cudaMemcpy(
        d_y_cublas,
        y_cublas.data(),
        bytes_B_cublas,
        cudaMemcpyHostToDevice
    );

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f;
    float beta = 0.0f;

    // Warmup
    launch(PN, PM, PK, d_x, d_y, d_z);

    cudaGetLastError();
    cudaDeviceSynchronize();

    // cuBLAS warmup
    cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_y_cublas, N,
        d_x_cublas, K,
        &beta,
        d_cublas, N
    );

    cudaDeviceSynchronize();

    std::vector<float> kernel_times(30);
    std::vector<float> cublas_times(30);

    for (int j = 0; j < 30; j++) {

        cudaEventRecord(start);

        launch(PN, PM, PK, d_x, d_y, d_z);

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        cudaEventElapsedTime(
            &kernel_times[j], start, stop
        );

        cudaEventRecord(start);

        cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N, M, K,
            &alpha,
            d_y_cublas, N,
            d_x_cublas, K,
            &beta,
            d_cublas, N
        );

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        cudaEventElapsedTime(
            &cublas_times[j], start, stop
        );
    }

    cublasDestroy(handle);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::sort(kernel_times.begin(), kernel_times.end());
    std::sort(cublas_times.begin(), cublas_times.end());

    float median_kernel =
        (kernel_times[14] + kernel_times[15]) * 0.5f;

    float median_cublas =
        (cublas_times[14] + cublas_times[15]) * 0.5f;

    double gflops_kernel =
        (2.0 * M * N * K) / (median_kernel * 1e-3) / 1e9;

    double gflops_cublas =
        (2.0 * M * N * K) / (median_cublas * 1e-3) / 1e9;

    cudaMemcpy(z.data(), d_z, bytes_C, cudaMemcpyDeviceToHost);

    cudaMemcpy(
        cz.data(),
        d_cublas,
        bytes_C_cublas,
        cudaMemcpyDeviceToHost
    );

    float max_diff = 0.0f;
    size_t mismatch_count = 0;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {

            size_t idx_kernel = (size_t)i * PN + j;
            size_t idx_cublas = (size_t)i * N + j;

            float diff = std::fabs(
                z[idx_kernel] - cz[idx_cublas]
            );

            if (diff > max_diff)
                max_diff = diff;

            if (diff > 1e-2f)
                mismatch_count++;
        }
    }

    bool passed = (mismatch_count == 0);

    std::cout
        << kernel_name << ","
        << M << "," << N << "," << K << ","
        << PM << "," << PN << "," << PK << ","
        << median_kernel << ","
        << median_cublas << ","
        << gflops_kernel << ","
        << gflops_cublas << ","
        << (median_cublas / median_kernel) << ","
        << max_diff << ","
        << mismatch_count << ","
        << (passed ? "PASS" : "FAIL")
        << "\n";

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_z);
    cudaFree(d_cublas);

    cudaFree(d_x_cublas);
    cudaFree(d_y_cublas);

    return 0;
}

int run_hgemm(
    int M,
    int N,
    int K,
    const std::string& kernel_name,
    HgemmLauncher launch,
    inner_tile tile
) {
   
if (kernel_name == "13_hgemm_final") {
    HgemmFinalConfig cfg = select_hgemm_final_cfg(M, N, K);
    tile = {cfg.BM, cfg.BN, cfg.BK};
    
}

    int PM = round_up(M, tile.BM);
    int PN = round_up(N, tile.BN);
    int PK = round_up(K, tile.BK);

    size_t bytes_A = (size_t)PM * PK * sizeof(__half);
    size_t bytes_B = (size_t)PK * PN * sizeof(__half);
    size_t bytes_C = (size_t)PM * PN * sizeof(float);

    size_t bytes_A_cublas = (size_t)M * K * sizeof(__half);
    size_t bytes_B_cublas = (size_t)K * N * sizeof(__half);
    size_t bytes_C_cublas = (size_t)M * N * sizeof(float);

    std::vector<__half> x((size_t)PM * PK, __float2half(0.0f));
    std::vector<__half> y((size_t)PK * PN, __float2half(0.0f));


    std::vector<__half> x_cublas((size_t)M * K,__float2half(0.0f));
    std::vector<__half> y_cublas((size_t)K * N,__float2half(0.0f));

    std::vector<float> z((size_t)PM * PN, 0.0f);

    std::vector<float> cz((size_t)M * N, 0.0f);

    __half *d_x, *d_y;

    __half *d_x_cublas, *d_y_cublas;

    float *d_z, *d_cublas;

    cudaMalloc((void**)&d_x, bytes_A);
    cudaMalloc((void**)&d_y, bytes_B);
    cudaMalloc((void**)&d_z, bytes_C);

    cudaMalloc((void**)&d_x_cublas, bytes_A_cublas);
    cudaMalloc((void**)&d_y_cublas, bytes_B_cublas);
    cudaMalloc((void**)&d_cublas, bytes_C_cublas);

    cudaMemset(d_z, 0, bytes_C);
    cudaMemset(d_cublas, 0, bytes_C_cublas);

    
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (size_t i = 0; i < (size_t)M * K; i++) {

        size_t row = i / K;
        size_t col = i % K;

        x[row * PK + col] =
            __float2half(dist(rng));
    }


    for (size_t i = 0; i < (size_t)K * N; i++) {

        size_t row = i / N;
        size_t col = i % N;

        y[row * PN + col] =
            __float2half(dist(rng));
    }

    for (int i = 0; i < M; i++) {

        std::copy_n(
            x.data() + (size_t)i * PK,
            K,
            x_cublas.data() + (size_t)i * K
        );
    }


    for (int i = 0; i < K; i++) {

        std::copy_n(
            y.data() + (size_t)i * PN,
            N,
            y_cublas.data() + (size_t)i * N
        );
    }


    cudaMemcpy(d_x, x.data(), bytes_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y.data(), bytes_B, cudaMemcpyHostToDevice);

    cudaMemcpy(
        d_x_cublas,
        x_cublas.data(),
        bytes_A_cublas,
        cudaMemcpyHostToDevice
    );

    cudaMemcpy(
        d_y_cublas,
        y_cublas.data(),
        bytes_B_cublas,
        cudaMemcpyHostToDevice
    );
    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f;
    float beta = 0.0f;


    // Kernel warmup
    launch(PN, PM, PK, d_x, d_y, d_z);

    cudaGetLastError();
    cudaDeviceSynchronize();


    // cuBLAS warmup
   
    cublasGemmEx(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,

        d_y_cublas, CUDA_R_16F, N,
        d_x_cublas, CUDA_R_16F, K,

        &beta,

        d_cublas, CUDA_R_32F, N,

        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );

    cudaDeviceSynchronize();


    std::vector<float> kernel_times(30);
    std::vector<float> cublas_times(30);


    for (int j = 0; j < 30; j++) {

        // Custom kernel
        cudaEventRecord(start);

        launch(PN, PM, PK, d_x, d_y, d_z);

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        cudaEventElapsedTime(
            &kernel_times[j], start, stop
        );


        // cuBLAS
        cudaEventRecord(start);

        cublasGemmEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N, M, K,
            &alpha,

            d_y_cublas, CUDA_R_16F, N,
            d_x_cublas, CUDA_R_16F, K,

            &beta,

            d_cublas, CUDA_R_32F, N,

            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        cudaEventElapsedTime(
            &cublas_times[j], start, stop
        );
    }


    cublasDestroy(handle);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);


    std::sort(kernel_times.begin(), kernel_times.end());
    std::sort(cublas_times.begin(), cublas_times.end());

    float median_kernel = kernel_times[14];
    float median_cublas = cublas_times[14];


    double gflops_kernel =
        (2.0 * M * N * K) / (median_kernel * 1e-3) / 1e9;

    double gflops_cublas =
        (2.0 * M * N * K) / (median_cublas * 1e-3) / 1e9;


    cudaMemcpy(z.data(), d_z, bytes_C, cudaMemcpyDeviceToHost);


    cudaMemcpy(
        cz.data(),
        d_cublas,
        bytes_C_cublas,
        cudaMemcpyDeviceToHost
    );


    float max_diff = 0.0f;
    size_t mismatch_count = 0;


    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {

            // Custom kernel uses padded output stride PN.
            size_t idx_kernel = (size_t)i * PN + j;

            // cuBLAS uses compact output stride N.
            size_t idx_cublas = (size_t)i * N + j;

            float diff = std::fabs(
                z[idx_kernel] - cz[idx_cublas]
            );

            if (diff > max_diff)
                max_diff = diff;

            if (diff > 1e-2f)
                mismatch_count++;
        }
    }


    bool passed = (mismatch_count == 0);


    std::cout
    << kernel_name << ","
    << M << "," << N << "," << K << ","
    << PM << "," << PN << "," << PK << ","
    << median_kernel << ","
    << median_cublas << ","
    << gflops_kernel << ","
    << gflops_cublas << ","
    << (median_cublas / median_kernel) << ","
    << max_diff << ","
    << mismatch_count << ","
    << (passed ? "PASS" : "FAIL")
    << "\n";


    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_z);
    cudaFree(d_cublas);

    cudaFree(d_x_cublas);
    cudaFree(d_y_cublas);

    return 0;
}
int main(int argc,char *argv[]){
    // ./common sgemm/hgemm kernel_name m n k
    if(argc!=5){
        std::cerr<< "Usage: ./benchmark <kernel_name> <M> <N> <K>\n";return 1;
    }
    std:: string kernel_name=argv[1];
    
    int M,N,K;
    try{
    M=atoi(argv[2]);
     N=atoi(argv[3]);
     K=atoi(argv[4]);}
     catch(const std::exception& e){
        std::cerr<<"Invalid dimensions for matrix!!\n";
        return 1;
     }
     if (M <= 0 || N <= 0 || K <= 0) {
        std::cerr << "Dimensions must be positive\n";
        return 1;
    }
    auto it=sgemm_registry.find(kernel_name);
    if(it!=sgemm_registry.end()){

        
return run_sgemm(M,N,K,argv[1],it->second.launch,it->second.tile);
    }
    auto it2=hgemm_registry.find(kernel_name);
    if(it2!=hgemm_registry.end()){
      return 
        run_hgemm(M,N,K,argv[1],it2->second.launch,it2->second.tile);}


    std::cerr<<"No any available kernel with this name!!\n";return 1;
    }
    

    
