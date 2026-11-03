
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


#define BM 128
#define BN 128
#define BK 32

#define G 4
#define STAGES 3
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

__device__ __forceinline__ uint swizzle_A(uint row, uint col) {
    return col ^ (((row >> 1) & 0x3) << 3);
}
__device__ __forceinline__ uint swizzle_B(uint row, uint col) {
    return col ^ ((row & 0x7) << 3);
}
// Request register allocation for two 256thread CTAs per SM.
__global__ void __launch_bounds__(256, 2)
hgemm_final(const __half* __restrict__ A,
            const __half* __restrict__ B,
            float* __restrict__ C,
            int M, int N, int k) {

  
    uint bid = blockIdx.y * gridDim.x + blockIdx.x;
    uint blocks_per_g = G * gridDim.x;
    uint group_id = bid / blocks_per_g;
    uint first_row = group_id * G;
    uint group_size_m = min(G, gridDim.y - first_row);
    // tile indices for cta in the grid
    uint cRow = first_row + (bid % group_size_m); 
    uint cCol = (bid % blocks_per_g) / group_size_m;
   
    __shared__ alignas(16) __half As[STAGES][BM][BK];
    __shared__ alignas(16) __half Bs[STAGES][BK][BN];

    uint a_ld_row = threadIdx.x >> 2;       // 0..63
    uint a_ld_col = (threadIdx.x & 3) * 8;  // 0, 8, 16, 24 half elements
    uint a_ld_swz = swizzle_A(a_ld_row, a_ld_col);


    uint innerRowB = threadIdx.x / 16;       // 0..15
    uint b_col     = (threadIdx.x % 16) * 8; // 0, 8, ..., 120
    uint b_col_swz = swizzle_B(innerRowB, b_col);

    uint warp_id  = threadIdx.x / 32;
    uint lane_id  = threadIdx.x % 32;
    uint warp_row = (warp_id / 4) * 64;
    uint warp_col = (warp_id % 4) * 32;

    float threadResult[4][4][4] = {0.0f};

    A += cRow * BM * k;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;

    int a_row = lane_id % 16;
    int a_col_ldm = (lane_id / 16) * 8;

    auto load_tile = [&](int s) {
        cp_async_16B(&As[s][a_ld_row][a_ld_swz],
                     &A[a_ld_row * k + a_ld_col]);
        cp_async_16B(&As[s][a_ld_row + 64][a_ld_swz],
                     &A[(a_ld_row + 64) * k + a_ld_col]);

        cp_async_16B(&Bs[s][innerRowB][b_col_swz],
                     &B[innerRowB * N + b_col]);
        cp_async_16B(&Bs[s][innerRowB + 16]
                         [swizzle_B(innerRowB + 16, b_col)],
                     &B[(innerRowB + 16) * N + b_col]);

        cp_async_commit();
        A += BK;
        B += BK * N;
    };

    auto load_frags = [&](int s, int kk,
                          uint32_t (&rA)[4][4],
                          uint32_t (&rB)[4][2]) {
        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            uint r = warp_row + wm * 16 + a_row;
            ldmatrix_x4(rA[wm],
                        &As[s][r][swizzle_A(r, kk + a_col_ldm)]);
        }

       
        #pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
            uint brow = kk + (lane_id & 7) + ((lane_id >> 3) & 1) * 8;
            uint bcol = warp_col + wn2 * 16 + (lane_id >> 4) * 8;
            uint32_t t4[4];
            ldmatrix_x4_trans(t4,
                              &Bs[s][brow][swizzle_B(brow, bcol)]);
            rB[2 * wn2][0]     = t4[0];
            rB[2 * wn2][1]     = t4[1];
            rB[2 * wn2 + 1][0] = t4[2];
            rB[2 * wn2 + 1][1] = t4[3];
        }
    };

    auto mma_all = [&](const uint32_t (&rA)[4][4],
                       const uint32_t (&rB)[4][2]) {
        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                mma_m16n8k16(threadResult[wm][wn], rA[wm], rB[wn]);
            }
        }
    };

    uint32_t rA0[4][4], rB0[4][2];
    uint32_t rA1[4][4], rB1[4][2];
    const int ktiles = k / BK;

    load_tile(0);
    cp_async_wait<0>();
    __syncthreads();
    load_frags(0, 0, rA0, rB0);

    int rd = 0;
    for (int t = 0; t < ktiles - 1; ++t) {
        int next = (rd + 1) % STAGES;
        load_tile(next);                  // prefetch the next BK=32 tile
        load_frags(rd, 16, rA1, rB1);    // capture current tile K=16 half
        mma_all(rA0, rB0);               // current tile K=0.15

        cp_async_wait<0>();
        __syncthreads();

        load_frags(next, 0, rA0, rB0);   // next tile K=0..15
        mma_all(rA1, rB1);               // current tile K=16.31
        rd = next;
    }

    // drain final tile, K=0 fragments are already in rA0/rB0
    load_frags(rd, 16, rA1, rB1);
    mma_all(rA0, rB0);
    mma_all(rA1, rB1);

    int c_row_top = lane_id / 4;       // 0.7
    int c_row_bot = c_row_top + 8;     // 8.15
    int c_col     = (lane_id % 4) * 2; // 0, 2, 4, 6

    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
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

 void launch_hgemm_final(int N,int M,int K,__half* x,__half* y,float*z) {

    dim3 block(256);

    dim3 gridDim(
    (N + BN - 1) / BN,
    (M + BM - 1) / BM
);

    hgemm_final<<<gridDim, block>>>( x,y,z,M,N, K);
}
