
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
#include <nvtx3/nvToolsExt.h>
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

void launch_hgemm_final(int, int, int, __half*, __half*, float*);

std::unordered_map<std::string, HgemmEntry> hgemm_registry = {


    {"13_hgemm_final", {launch_hgemm_final, {64,32,64}}}

};

int run_hgemm(
    int M,
    int N,
    int K,
    const std::string& kernel_name,
    HgemmLauncher launch,
    inner_tile tile
) {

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


    std::vector<__half> x_cublas((size_t)M * K,0.0);
    std::vector<__half> y_cublas((size_t)K * N,0.0);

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
// ============================================================
// BENCHMARK CONFIGURATION
// ============================================================

constexpr int WARMUP = 5;
constexpr int ITERATIONS = 1;


// ============================================================
// CUDA EVENTS
// ============================================================


cudaEventCreate(&start);
cudaEventCreate(&stop);


// ============================================================
// CUBLAS SETUP
// ============================================================

cublasHandle_t handle;

cublasCreate(&handle);

// Both implementations execute on the default stream.
cublasSetStream(handle, 0);

float alpha = 1.0f;
float beta = 0.0f;


// ============================================================
// CUBLAS GEMM FUNCTION
// ============================================================

auto run_cublas = [&]() {

    return cublasGemmEx(
        handle,

        CUBLAS_OP_N,
        CUBLAS_OP_N,

        N, M, K,

        &alpha,

        d_y_cublas,
        CUDA_R_16F,
        N,

        d_x_cublas,
        CUDA_R_16F,
        K,

        &beta,

        d_cublas,
        CUDA_R_32F,
        N,

        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
};


// ============================================================
// CUSTOM KERNEL FUNCTION
// ============================================================

auto run_custom = [&]() {

    launch(PN, PM, PK, d_x, d_y, d_z);

    return cudaGetLastError();
};


// ============================================================
// WARMUP
// ============================================================

for (int i = 0; i < WARMUP; ++i) {

    run_custom();

    run_cublas();
}

cudaDeviceSynchronize();


// ============================================================
// TIMING VECTORS
// ============================================================

std::vector<float> kernel_times(ITERATIONS);

std::vector<float> cublas_times(ITERATIONS);


// ============================================================
// CUSTOM KERNEL TIMING
// ============================================================

auto measure_custom = [&]() {

    cudaEventRecord(start, 0);

    run_custom();

    cudaEventRecord(stop, 0);

    cudaEventSynchronize(stop);

    float ms;

    cudaEventElapsedTime(&ms, start, stop);

    return ms;
};


// ============================================================
// CUBLAS TIMING
// ============================================================

auto measure_cublas = [&]() {

    cudaEventRecord(start, 0);

    run_cublas();

    cudaEventRecord(stop, 0);

    cudaEventSynchronize(stop);

    float ms;

    cudaEventElapsedTime(&ms, start, stop);

    return ms;
};


// ============================================================
// 30 MEASURED ITERATIONS
// ============================================================

for (int i = 0; i < ITERATIONS; ++i) {

    // Alternate execution order to reduce systematic
    // measurement bias caused by always running one first.

    if (i % 2 == 0) {

        kernel_times[i] = measure_custom();

        cublas_times[i] = measure_cublas();

    }
    else {

        cublas_times[i] = measure_cublas();

        kernel_times[i] = measure_custom();

    }
}


// ============================================================
// SORT TIMINGS
// ============================================================

std::sort(
    kernel_times.begin(),
    kernel_times.end()
);

std::sort(
    cublas_times.begin(),
    cublas_times.end()
);


// ============================================================
// MEDIAN LATENCY
// ============================================================

// 30 samples: average of the two middle elements.

float median_kernel =
    (kernel_times[0] + kernel_times[0]) / 2.0f;

float median_cublas =
    (cublas_times[0] + cublas_times[0]) / 2.0f;


// ============================================================
// CLEANUP
// ============================================================

cublasDestroy(handle);

cudaEventDestroy(start);
cudaEventDestroy(stop);


    double gflops_kernel =
        (2.0 * M * N * K) / (median_kernel * 1e-3) / 1e9;

    double gflops_cublas =
        (2.0 * M * N * K) / (median_cublas * 1e-3) / 1e9;


    cudaMemcpy(z.data(), d_z, bytes_C, cudaMemcpyDeviceToHost);

    //  Copy  M x N cuBLAS output.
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
    << "13_hgemm_final" << ","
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
    auto it2=hgemm_registry.find(kernel_name);
    if(it2!=hgemm_registry.end()){
      return 
        run_hgemm(M,N,K,argv[1],it2->second.launch,it2->second.tile);}


    std::cerr<<"No any available kernel with this name!!\n";return 1;
    }
    

    
