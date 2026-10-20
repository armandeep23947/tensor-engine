#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__     \
                      << ": " << cudaGetErrorString(err__) << '\n';            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t status__ = (call);                                      \
        if (status__ != CUBLAS_STATUS_SUCCESS) {                               \
            std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__   \
                      << ": status " << static_cast<int>(status__) << '\n';   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace {
constexpr int N = 4096;
constexpr int WARMUP_RUNS = 20;
constexpr int REPEATS_PER_SAMPLE = 20;
constexpr int NUM_SAMPLES = 7;
constexpr double TARGET_SM_CLOCK_MHZ = 1245.0;  // Update if your test uses another clock.
constexpr double REFERENCE_PEAK_FP32_GFLOPS = 5099.52;  // 2048 * 2 * 1.245 GHz.
constexpr double SAMPLE_ABS_TOLERANCE = 5.0e-2;

struct Result {
    std::string mode_name;
    double median_ms{};
    double min_ms{};
    double max_ms{};
    double gflops{};
    double percent_peak{};
    double max_sample_abs_error{};
    bool sample_check_passed{};
};

// This program accepts row-major A and B arrays. cuBLAS uses column-major
// storage, so C^T = B^T * A^T is computed by reversing the operands.
void run_sgemm(cublasHandle_t handle,
               const float* dA,
               const float* dB,
               float* dC) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N,
                             &alpha,
                             dB, N,
                             dA, N,
                             &beta,
                             dC, N));
}

// Check a grid of output elements against a CPU FP32 dot product. This is a
// layout/sanity check, not a full elementwise validation of the output matrix.
double sampled_cpu_check(const std::vector<float>& hA,
                         const std::vector<float>& hB,
                         const std::vector<float>& hC,
                         bool& passed) {
    const int points[] = {0, 1, 127, 1024, N - 1};
    double max_abs_error = 0.0;

    for (int i : points) {
        for (int j : points) {
            float reference = 0.0f;
            for (int k = 0; k < N; ++k) {
                reference += hA[static_cast<size_t>(i) * N + k] *
                             hB[static_cast<size_t>(k) * N + j];
            }
            const float actual = hC[static_cast<size_t>(i) * N + j];
            max_abs_error = std::max(
                max_abs_error,
                std::abs(static_cast<double>(actual) - reference));
        }
    }

    passed = max_abs_error <= SAMPLE_ABS_TOLERANCE;
    return max_abs_error;
}

Result benchmark_mode(const std::string& name,
                      cublasMath_t math_mode,
                      cublasHandle_t handle,
                      cudaStream_t stream,
                      const float* dA,
                      const float* dB,
                      float* dC,
                      const std::vector<float>& hA,
                      const std::vector<float>& hB,
                      std::vector<float>& hC) {
    CUBLAS_CHECK(cublasSetMathMode(handle, math_mode));

    for (int i = 0; i < WARMUP_RUNS; ++i) {
        run_sgemm(handle, dA, dB, dC);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> samples_ms;
    samples_ms.reserve(NUM_SAMPLES);

    for (int sample = 0; sample < NUM_SAMPLES; ++sample) {
        CUDA_CHECK(cudaEventRecord(start, stream));
        for (int rep = 0; rep < REPEATS_PER_SAMPLE; ++rep) {
            run_sgemm(handle, dA, dB, dC);
        }
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
        samples_ms.push_back(
            static_cast<double>(elapsed_ms) / REPEATS_PER_SAMPLE);
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::sort(samples_ms.begin(), samples_ms.end());
    const double median_ms = samples_ms[samples_ms.size() / 2];
    const double min_ms = samples_ms.front();
    const double max_ms = samples_ms.back();

    CUDA_CHECK(cudaMemcpy(hC.data(), dC,
                         static_cast<size_t>(N) * N * sizeof(float),
                         cudaMemcpyDeviceToHost));

    bool check_passed = false;
    const double max_error = sampled_cpu_check(hA, hB, hC, check_passed);

    // 2*N^3 FLOPs. When time is in milliseconds, divide by ms*1e6 to get GFLOP/s.
    const double operations = 2.0 * N * N * N;
    const double gflops = operations / (median_ms * 1.0e6);

    Result r;
    r.mode_name = name;
    r.median_ms = median_ms;
    r.min_ms = min_ms;
    r.max_ms = max_ms;
    r.gflops = gflops;
    r.percent_peak = 100.0 * gflops / REFERENCE_PEAK_FP32_GFLOPS;
    r.max_sample_abs_error = max_error;
    r.sample_check_passed = check_passed;
    return r;
}

void write_csv(const std::string& path,
               const cudaDeviceProp& prop,
               const Result& r) {
    std::ifstream existing(path);
    const bool has_content = existing.peek() != std::ifstream::traits_type::eof();
    existing.close();

    std::ofstream out(path, std::ios::app);
    if (!out) {
        std::cerr << "Could not open CSV output: " << path << '\n';
        return;
    }

    if (!has_content) {
        out << "gpu,compute_capability,matrix_n,target_sm_clock_mhz,math_mode,"
               "warmup_runs,repeats_per_sample,num_samples,median_ms,min_ms,"
               "max_ms,gflops,reference_peak_gflops,percent_reference_peak,"
               "max_sample_abs_error,sampled_cpu_check\n";
    }

    out << '"' << prop.name << "\","
        << prop.major << '.' << prop.minor << ','
        << N << ',' << TARGET_SM_CLOCK_MHZ << ','
        << '"' << r.mode_name << "\","
        << WARMUP_RUNS << ',' << REPEATS_PER_SAMPLE << ',' << NUM_SAMPLES << ','
        << std::fixed << std::setprecision(4)
        << r.median_ms << ',' << r.min_ms << ',' << r.max_ms << ','
        << r.gflops << ',' << REFERENCE_PEAK_FP32_GFLOPS << ','
        << r.percent_peak << ',' << r.max_sample_abs_error << ','
        << (r.sample_check_passed ? "PASS" : "FAIL") << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    const std::string csv_path = (argc > 1) ? argv[1] : "cublas_N4096.csv";

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout << "GPU: " << prop.name << '\n'
              << "Compute capability: " << prop.major << '.' << prop.minor << '\n'
              << "Matrix size: " << N << " x " << N << '\n'
              << "Target locked SM clock (metadata): " << TARGET_SM_CLOCK_MHZ
              << " MHz\n"
              << "Reference FP32 peak used for percentage: "
              << REFERENCE_PEAK_FP32_GFLOPS << " GFLOP/s\n"
              << "Timing: " << WARMUP_RUNS << " warm-up calls, "
              << NUM_SAMPLES << " samples x " << REPEATS_PER_SAMPLE
              << " calls; report median per-call time\n\n";

    const size_t elements = static_cast<size_t>(N) * N;
    const size_t bytes = elements * sizeof(float);

    std::vector<float> hA(elements), hB(elements), hC(elements);
    std::mt19937 rng(123456u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < elements; ++i) {
        hA[i] = dist(rng);
        hB[i] = dist(rng);
    }

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dA), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dB), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dC), bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));

    const Result results[] = {
        benchmark_mode("pedantic_fp32", CUBLAS_PEDANTIC_MATH,
                       handle, stream, dA, dB, dC, hA, hB, hC),
        benchmark_mode("default_math", CUBLAS_DEFAULT_MATH,
                       handle, stream, dA, dB, dC, hA, hB, hC),
    };

    std::cout << std::left << std::setw(18) << "Math mode"
              << std::right << std::setw(13) << "Median ms"
              << std::setw(14) << "GFLOP/s"
              << std::setw(13) << "% peak"
              << std::setw(15) << "Sample check" << '\n';
    std::cout << std::string(73, '-') << '\n';
    for (const Result& r : results) {
        std::cout << std::left << std::setw(18) << r.mode_name
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(13) << r.median_ms
                  << std::setw(14) << std::setprecision(1) << r.gflops
                  << std::setw(12) << r.percent_peak << "%"
                  << std::setw(15)
                  << (r.sample_check_passed ? "PASS" : "FAIL") << '\n'
                  << "    sample max abs error: " << std::scientific
                  << r.max_sample_abs_error << std::fixed << '\n'
                  << "    sample range: " << std::setprecision(4)
                  << r.min_ms << " to " << r.max_ms << " ms per call\n";
        write_csv(csv_path, prop, r);
    }

    std::cout << "\nAppended benchmark rows to: " << csv_path << '\n'
              << "Note: the CPU check samples 25 output cells; it is not a full "
                 "matrix correctness test.\n"
              << "Note: compare your custom kernel against pedantic_fp32 for a "
                 "conservative FP32 comparison, and report default_math separately.\n";

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return EXIT_SUCCESS;
}
