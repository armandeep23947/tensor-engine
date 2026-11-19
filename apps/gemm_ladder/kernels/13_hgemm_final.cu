#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <fstream>
#include <stdio.h>
#include <sys/types.h>
#include <vector_types.h>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <iostream>
#include <cublas_v2.h>


__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    uint32_t addr;
    asm volatile(
        "{ .reg .u64 u64addr;\n"
        "  cvta.to.shared.u64 u64addr, %1;\n"
        "  cvt.u32.u64 %0, u64addr; }\n"
        : "=r"(addr) : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__ void cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(addr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_GROUPS>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_GROUPS) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t regA[4], const void* smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(regA[0]), "=r"(regA[1]), "=r"(regA[2]), "=r"(regA[3])
        : "r"(addr)
        : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t regB[4], const void* smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(regB[0]), "=r"(regB[1]), "=r"(regB[2]), "=r"(regB[3])
        : "r"(addr)
        : "memory"
    );
}

__device__ __forceinline__ void mma_m16n8k16(float acc[4], const uint32_t regA[4], const uint32_t regB[2]) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(regA[0]), "r"(regA[1]), "r"(regA[2]), "r"(regA[3]),
          "r"(regB[0]), "r"(regB[1])
    );
}

template <int COLS>
__device__ __forceinline__ uint swizzle(uint row, uint col) {
    static_assert(COLS == 16 || COLS == 32 || (COLS % 64 == 0),
                  "Swizzle requires COLS = 16, 32, or a multiple of 64");
    constexpr uint CHUNKS  = (COLS < 64) ? (COLS / 8) : 8;
    constexpr uint ROW_DIV = (COLS < 64) ? (64 / COLS) : 1;
    return col ^ (((row / ROW_DIV) & (CHUNKS - 1)) << 3);
}

template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES, int G, int MIN_BLOCKS = 2>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
hgemm_final(const __half* __restrict__ A,
            const __half* __restrict__ B,
            float* __restrict__ C,
            int M, int N, int k) {


  
    uint bid = blockIdx.y * gridDim.x + blockIdx.x;
    uint blocks_per_g = G * gridDim.x;
    uint group_id = bid / blocks_per_g;
    uint first_row = group_id * G;
    uint group_size_m = min(static_cast<uint>(G), gridDim.y - first_row);
    
    // tile indices for cta in the grid
    uint cRow = first_row + (bid % group_size_m); 
    uint cCol = (bid % blocks_per_g) / group_size_m;

    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
constexpr int WM          = BM / WARPS_M; 
constexpr int WN          = BN / WARPS_N; 
constexpr int M_TILES     = WM / 16;      
constexpr int N_TILES     = WN / 8;       
constexpr int K_TILES     = BK / 16;

constexpr uint A_THREADS_PER_ROW = BK / 8;
constexpr uint A_ROW_STRIDE      = NUM_THREADS / A_THREADS_PER_ROW;
constexpr uint A_ITERS           = BM / A_ROW_STRIDE;

constexpr uint B_THREADS_PER_ROW = BN / 8;
constexpr uint B_ROW_STRIDE      = NUM_THREADS / B_THREADS_PER_ROW;
constexpr uint B_ITERS           = BK / B_ROW_STRIDE;
    

    __shared__ alignas(16) __half As[STAGES][BM][BK];
    __shared__ alignas(16) __half Bs[STAGES][BK][BN];

    uint warp_id  = threadIdx.x / 32;
    uint lane_id  = threadIdx.x % 32;
    
    uint warp_row = (warp_id / WARPS_N) * WM;
    uint warp_col = (warp_id % WARPS_N) * WN;
    
    float threadResult[M_TILES][N_TILES][4] = {0.0f};

    A += cRow * BM * k;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;
    
    // for loading 16 by 16 As into registers using 2 by 2 grid of 8 by 8
    int a_row = lane_id % 16;
    int a_col_ldm = (lane_id / 16) * 8;

    const uint a_row0 = threadIdx.x / A_THREADS_PER_ROW;
const uint a_col0 = (threadIdx.x % A_THREADS_PER_ROW) * 8;
const uint b_row0 = threadIdx.x / B_THREADS_PER_ROW;
const uint b_col0 = (threadIdx.x % B_THREADS_PER_ROW) * 8;

auto load_tile = [&](int s) {
    #pragma unroll
    for (uint i = 0; i < A_ITERS; ++i) {
        uint r = a_row0 + i * A_ROW_STRIDE;
        cp_async_16B(&As[s][r][swizzle<BK>(r, a_col0)], &A[r * k + a_col0]);
    }
    #pragma unroll
    for (uint i = 0; i < B_ITERS; ++i) {
        uint r = b_row0 + i * B_ROW_STRIDE;
        cp_async_16B(&Bs[s][r][swizzle<BN>(r, b_col0)], &B[r * N + b_col0]);
    }
    cp_async_commit();
    A += BK;
    B += BK * N;
};
    
    auto load_frags = [&](int s, int kk,
                          uint32_t (&rA)[M_TILES][4],
                          uint32_t (&rB)[N_TILES][2]) {
        #pragma unroll
        for (int wm = 0; wm < M_TILES; ++wm) {
            uint r = warp_row + wm * 16 + a_row;
            ldmatrix_x4(rA[wm],
                        &As[s][r][swizzle<BK>(r, kk + a_col_ldm)]);
        }

       
        #pragma unroll
        for (int wn2 = 0; wn2 < N_TILES/2; ++wn2) {
            uint brow = kk + (lane_id & 7) + ((lane_id >> 3) & 1) * 8;
            uint bcol = warp_col + wn2 * 16 + (lane_id >> 4) * 8;
            uint32_t t4[4];
            ldmatrix_x4_trans(t4,
                              &Bs[s][brow][swizzle<BN>(brow, bcol)]);
            rB[2 * wn2][0]     = t4[0];
            rB[2 * wn2][1]     = t4[1];
            rB[2 * wn2 + 1][0] = t4[2];
            rB[2 * wn2 + 1][1] = t4[3];
        }
    };

    auto mma_all = [&](const uint32_t (&rA)[M_TILES][4],
                       const uint32_t (&rB)[N_TILES][2]) {
        #pragma unroll
        for (int wm = 0; wm < M_TILES; ++wm) {
            #pragma unroll
            for (int wn = 0; wn < N_TILES; ++wn) {
                mma_m16n8k16(threadResult[wm][wn], rA[wm], rB[wn]);
            }
        }
    };

    uint32_t rA[2][M_TILES][4];
uint32_t rB[2][N_TILES][2];
const int ktiles = k / BK;


#pragma unroll
for (int s = 0; s < STAGES - 1; ++s) {
    if (s < ktiles) load_tile(s);
    else            cp_async_commit();
}
cp_async_wait<STAGES - 2>();
__syncthreads();

load_frags(0, 0, rA[0], rB[0]);

// main k-tile loop
int rd = 0;
int wr = (STAGES - 1) % STAGES;

// Steady-state loop: zero branches on t, zero integer modulo
for (int t = 0; t < ktiles - (STAGES - 1); ++t) {
    #pragma unroll
    for (int ki = 0; ki < K_TILES; ++ki) {
        int cur = ki & 1;
        int nxt = (ki + 1) & 1;

        if (ki == 0) {
            load_tile(wr);
        }
        if (ki < K_TILES - 1) {
            load_frags(rd, (ki + 1) * 16, rA[nxt], rB[nxt]);
            mma_all(rA[cur], rB[cur]);
        } else {
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            int next_rd = (rd + 1 == STAGES) ? 0 : (rd + 1);
            load_frags(next_rd, 0, rA[0], rB[0]);
            mma_all(rA[cur], rB[cur]);
        }
    }
    rd = (rd + 1 == STAGES) ? 0 : (rd + 1);
    wr = (wr + 1 == STAGES) ? 0 : (wr + 1);
}

// Drain remaining min(ktiles, STAGES - 1) tiles
int rem = min(ktiles, STAGES - 1);
for (int t = 0; t < rem; ++t) {
    #pragma unroll
    for (int ki = 0; ki < K_TILES; ++ki) {
        int cur = ki & 1;
        int nxt = (ki + 1) & 1;

        if (ki < K_TILES - 1) {
            load_frags(rd, (ki + 1) * 16, rA[nxt], rB[nxt]);
            mma_all(rA[cur], rB[cur]);
        } else {
            if (t + 1 < rem) {
                cp_async_wait<0>();
                __syncthreads();
                int next_rd = (rd + 1 == STAGES) ? 0 : (rd + 1);
                load_frags(next_rd, 0, rA[0], rB[0]);
            }
            mma_all(rA[cur], rB[cur]);
        }
    }
    rd = (rd + 1 == STAGES) ? 0 : (rd + 1);
}
    int c_row_top = lane_id / 4;       // 0.7
    int c_row_bot = c_row_top + 8;     // 8.15
    int c_col     = (lane_id % 4) * 2; // 0, 2, 4, 6

    #pragma unroll
    for (int wm = 0; wm < M_TILES; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < N_TILES; ++wn) {
            int row_top = warp_row + wm * 16 + c_row_top;
            int row_bot = warp_row + wm * 16 + c_row_bot;
            int col     = warp_col + wn * 8  + c_col;
            reinterpret_cast<float2*>(&C[row_top * N + col])[0] =
                make_float2(threadResult[wm][wn][0], threadResult[wm][wn][1]);
            reinterpret_cast<float2*>(&C[row_bot * N + col])[0] =
                make_float2(threadResult[wm][wn][2], threadResult[wm][wn][3]);
        }
    }
}

template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES, int G, int MIN_BLOCKS = 2>
void run_config(int M, int N, int K, const __half* A, const __half* B, float* C) {
    dim3 block(WARPS_M * WARPS_N * 32);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    hgemm_final<BM, BN, BK, WARPS_M, WARPS_N, STAGES, G, MIN_BLOCKS>
        <<<grid, block>>>(A, B, C, M, N, K);
}
void launch_hgemm_final_cfg(int N, int M, int K, __half* x, __half* y, float* z, int config_id) {
    if (config_id == 0) return run_config<64,  64,  32, 2, 2, 3, 4, 2>(M, N, K, x, y, z);
    if (config_id == 1) return run_config<64,  128, 32, 2, 2, 3, 4, 2>(M, N, K, x, y, z);
    if (config_id == 2) return run_config<128, 64,  32, 2, 2, 3, 4, 2>(M, N, K, x, y, z);
    if (config_id == 3) return run_config<128, 128, 32, 2, 4, 2, 4, 2>(M, N, K, x, y, z);
    if (config_id == 4) return run_config<128, 128, 32, 2, 4, 3, 4, 2>(M, N, K, x, y, z);

    // Heuristic selection when config_id == -1 (production path)
    if (M <= 128 && N <= 128) {
        run_config<64, 64, 32, 2, 2, 3, 4, 2>(M, N, K, x, y, z);
    } else if (M <= 128) {
        run_config<64, 128, 32, 2, 2, 3, 4, 2>(M, N, K, x, y, z);
    } else if (N <= 128) {
        run_config<128, 64, 32, 2, 2, 3, 4, 2>(M, N, K, x, y, z);
    } else {
        run_config<128, 128, 32, 2, 4, 2, 4, 2>(M, N, K, x, y, z);
    }
}

void launch_hgemm_final(int N, int M, int K, __half* x, __half* y, float* z) {
    launch_hgemm_final_cfg(N, M, K, x, y, z, -1);
}