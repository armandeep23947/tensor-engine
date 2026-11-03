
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
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_GROUPS));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t regA[4], const void* smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(regA[0]), "=r"(regA[1]), "=r"(regA[2]), "=r"(regA[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t regB[2], const void* smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(regB[0]), "=r"(regB[1])
        : "r"(addr)
    );
}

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
// for As
__device__ __forceinline__ uint swizzle_A(uint row, uint col) {
    return col ^ (((row >> 2) & 0x1) << 3);
}

// for Bs
__device__ __forceinline__ uint swizzle_B(uint row, uint col) {
    return col ^ ((row & 0x7) << 3);
}
__global__ void __launch_bounds__(256)
hgemm_multistage(const __half* __restrict__ A,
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

    uint innerRowA = threadIdx.x / 2;        // 0..127
    uint a_col     = (threadIdx.x % 2) * 8;  // 0 or 8 halves
    uint a_col_swz=swizzle_A(innerRowA, a_col);
    
    uint innerRowB = threadIdx.x / 16;       // 0..15
    uint b_col     = (threadIdx.x % 16) * 8; // 0, 8, 16, ..., 120 halves
    uint b_col_swz=swizzle_B(innerRowB, b_col);
    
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


    int a_row = lane_id % 16;
    int a_col_ldm=(lane_id/16)*8;
    int b_row=a_row;
    for(int stage=0;stage<STAGES-1;stage++){
    cp_async_16B(&As[stage][innerRowA][a_col_swz], &A[innerRowA * k + a_col]);
    cp_async_16B(&Bs[stage][innerRowB][b_col_swz], &B[innerRowB * N + b_col]);
    cp_async_commit();
   

    A += BK;
        B += BK * N;
}
    cp_async_wait<STAGES-2>();
    __syncthreads();

        int read_idx = 0;
    int write_idx = 2;
    
   
    for (int bkidx = (STAGES-1) *BK; bkidx < k; bkidx += BK) {

        cp_async_16B(&As[write_idx][innerRowA][a_col_swz], &A[innerRowA * k + a_col]);
        cp_async_16B(&Bs[write_idx][innerRowB][b_col_swz], &B[innerRowB * N + b_col]);
        cp_async_commit();
        A += BK;
        B += BK * N;

       
        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            uint r = warp_row + wm * 16 + a_row;
            ldmatrix_x4(regA[wm], &As[read_idx][r][swizzle_A(r, a_col_ldm)]);
        }

        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            uint c = warp_col + wn * 8;
            ldmatrix_x2_trans(regB[wn], &Bs[read_idx][b_row][swizzle_B(b_row, c)]);
        }
        #pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                mma_m16n8k16(threadResult[wm][wn], regA[wm], regB[wn]);
            }
        }

        cp_async_wait<STAGES - 2>();
        __syncthreads();

        read_idx  = (read_idx + 1) % STAGES;
        write_idx = (write_idx + 1) % STAGES;
    }

    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        uint r = warp_row + wm * 16 + a_row;
        ldmatrix_x4(regA[wm], &As[read_idx][r][swizzle_A(r, a_col_ldm)]);
    }
    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        uint c = warp_col + wn * 8;
        ldmatrix_x2_trans(regB[wn], &Bs[read_idx][b_row][swizzle_B(b_row, c)]);
    }
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            mma_m16n8k16(threadResult[wm][wn], regA[wm], regB[wn]);
        }
    }

    cp_async_wait<0>();
    __syncthreads();
    read_idx= (read_idx+ 1) % STAGES;

     #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        uint r = warp_row + wm * 16 + a_row;
        ldmatrix_x4(regA[wm], &As[read_idx][r][swizzle_A(r, a_col_ldm)]);
    }
    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        uint c = warp_col + wn * 8;
        ldmatrix_x2_trans(regB[wn], &Bs[read_idx][b_row][swizzle_B(b_row, c)]);
    }
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            mma_m16n8k16(threadResult[wm][wn], regA[wm], regB[wn]);
        }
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

 void launch_hgemm_multistage(int N,int M,int K,__half* x,__half* y,float*z) {

    dim3 block(256);

    dim3 gridDim(
    (N + BN - 1) / BN,
    (M + BM - 1) / BM
);

    hgemm_multistage<<<gridDim, block>>>( x,y,z,M,N, K);
}
