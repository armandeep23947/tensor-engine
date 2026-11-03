
#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>
#include <sys/types.h>
#include <vector_types.h>

#include <cstdint>
#include <cublas_v2.h>


#define BM 128
#define BN 128
#define BK 16
#define TK 8
#define PAD 8
#define G 4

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

// Loads a 16x16 FP16 matrix (four 8x8 squares) from As into regA[0..3] across the warp
__device__ __forceinline__ void ldmatrix_x4(uint32_t regA[4], const void* smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(regA[0]), "=r"(regA[1]), "=r"(regA[2]), "=r"(regA[3])
        : "r"(addr)
    );
}

// Loads & hardware-transposes a 16x8 FP16 matrix (two 8x8 squares) from Bs into regB[0..1]
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t regB[2], const void* smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(regB[0]), "=r"(regB[1])
        : "r"(addr)
    );
}

// C(16x8 FP32) += A(16x16 FP16) * B(16x8 FP16)
__device__ __forceinline__ void mma_m16n8k16(float acc[4], const uint32_t regA[4], const uint32_t regB[2]) {
    asm volatile(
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
__global__ void __launch_bounds__(256)
hgemm_mma_ptx(const __half* __restrict__ A,
            const __half* __restrict__ B,
            float* __restrict__ C,
            int M, int N, int k) {

  
    uint cRow = blockIdx.y;
    uint cCol = blockIdx.x;

   
    __shared__ alignas(16) __half As[BM][BK + PAD];
    __shared__ alignas(16) __half Bs[BK][BN + PAD];

    uint innerRowA = threadIdx.x / 2;        // 0..127
    uint a_col     = (threadIdx.x % 2) * 8;  // 0 or 8 halves

    
    uint innerRowB = threadIdx.x / 16;       // 0..15
    uint b_col     = (threadIdx.x % 16) * 8; // 0, 8, 16, ..., 120 halves

    
    // 256 threads = 8 Warps arranged in 2 rows x 4 cols. Each warp owns a 64x32 tile of C.
    uint warp_id  = threadIdx.x / 32;      
    uint lane_id  = threadIdx.x % 32;        
    uint warp_row = (warp_id / 4) * 64;      
    uint warp_col = (warp_id % 4) * 32;      

    float threadResult[4][4][4] = {0.0f};   
    uint32_t regA[4][4];  
    uint32_t regB[4][2];                   
    A += cRow * BM * k;  
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;

    for (int bkidx = 0; bkidx < k; bkidx += BK) {

        reinterpret_cast<float4*>(&As[innerRowA][a_col])[0] =
            reinterpret_cast<const float4*>(&A[innerRowA * k + a_col])[0];

        reinterpret_cast<float4*>(&Bs[innerRowB][b_col])[0] =
            reinterpret_cast<const float4*>(&B[innerRowB * N + b_col])[0];

        __syncthreads();
        A += BK;
        B += BK * N;

        int a_row = lane_id % 16;
        int a_col_ldm = (lane_id / 16) * 8;
        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            ldmatrix_x4(regA[wm], &As[warp_row + wm * 16 + a_row][a_col_ldm]);
        }

        int b_row = lane_id % 16;
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            ldmatrix_x2_trans(regB[wn], &Bs[b_row][warp_col + wn * 8]);
        }

        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                mma_m16n8k16(threadResult[wm][wn], regA[wm], regB[wn]);
            }
        }

        __syncthreads();
    }

   
    int c_row_top = lane_id / 4;       // 0..7
    int c_row_bot = c_row_top + 8;     // 8..15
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


 void launch_hgemm_mma_ptx(int N,int M,int K,__half* x,__half* y,float*z) {

    dim3 block(256);

    dim3 gridDim(
    (N + BN - 1) / BN,
    (M + BM - 1) / BM
);

    hgemm_mma_ptx<<<gridDim, block>>>( x,y,z,M,N, K);
}
