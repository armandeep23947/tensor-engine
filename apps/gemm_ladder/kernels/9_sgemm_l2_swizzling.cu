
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
#define BK 8
#define TK 8
#define PAD 4
#define G 4

__device__ __forceinline__ void cp_async_4B_pred(void* smem_ptr, const void* global_ptr,bool pred) {
    uint32_t smem_int = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_int), "l"(global_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}


__global__ 
void sgemm_l2_swizzling(int N,int M,int k, float* A,float * B,float *C)
{   uint bid =blockIdx.y*gridDim.x+blockIdx.x;
    uint blocks_per_g=G*gridDim.x;
    uint group_id=bid/blocks_per_g;
    uint first_row=group_id*G;
    uint group_size_m=min(uint(G),gridDim.y-first_row);
    
    uint cRow=first_row+(bid%blocks_per_g)%group_size_m;
    uint cCol=(bid%blocks_per_g)/group_size_m;
    
    uint num_thread_cols = BN / TK;
    uint threadcol=threadIdx.x%num_thread_cols;
    uint threadrow=threadIdx.x/num_thread_cols;

    __shared__ float As[2][BM][BK+PAD];
    __shared__ float Bs[2][BK][BN+PAD];

     
    // A-> 128*2
    uint innerRowA=threadIdx.x/(BK/4); // BK/4->2
    uint innerColA=threadIdx.x%(BK/4); 

    uint innerRowB=threadIdx.x/(BN/4);
    uint innerColB=threadIdx.x%(BN/4);
    uint a_col = innerColA * 4; 
    uint b_col=  innerColB *4;
    float regA[TK];
    float regB[TK];
    float threadResult[TK][TK]={0.0f};

    uint global_rowA=cRow*BM+innerRowA;
    uint global_colB_base=cCol*BN+b_col;
   
    
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint global_colA = a_col + j; // bkidx = 0
        bool validA = (global_rowA < (uint)M) && (global_colA < (uint)k);
        cp_async_4B_pred(&As[0][innerRowA][a_col + j], &A[global_rowA * k + global_colA], validA);

        uint global_rowB = innerRowB; // bkidx = 0
        uint global_colB = global_colB_base + j;
        bool validB = (global_rowB < (uint)k) && (global_colB < (uint)N);
        cp_async_4B_pred(&Bs[0][innerRowB][b_col + j], &B[global_rowB * N + global_colB], validB);
    }
    
    cp_async_commit();
    cp_async_wait_0();
    __syncthreads();

    int load_idx=0;
    int write_idx=1;
    for(uint bkidx=BK;bkidx<k;bkidx+=BK){
    
    #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint global_colA = bkidx + a_col + j;
            bool validA = (global_rowA < (uint)M) && (global_colA < (uint)k);
            cp_async_4B_pred(&As[write_idx][innerRowA][a_col + j], &A[global_rowA * k + global_colA], validA);

            uint global_rowB = bkidx + innerRowB;
            uint global_colB = global_colB_base + j;
            bool validB = (global_rowB < (uint)k) && (global_colB < (uint)N);
            cp_async_4B_pred(&Bs[write_idx][innerRowB][b_col + j], &B[global_rowB * N + global_colB], validB);
        }

        
    cp_async_commit();
    cp_async_wait_1();
    __syncthreads();

        for(uint dotidx=0;dotidx<BK;dotidx++){
            for(uint i=0;i<TK;i++){
                regA[i]=As[load_idx][threadrow*TK+i][dotidx];
            }
            for(uint i=0;i<TK;i+=4){

            float4 b_vec=reinterpret_cast<float4*>(&Bs[load_idx][dotidx][threadcol*TK+i])[0];
            regB[i]=b_vec.x;
            regB[i+1]=b_vec.y;
            regB[i+2]=b_vec.z;
            regB[i+3]=b_vec.w;

            }
            for(uint resM=0;resM<TK;++resM){
            for(uint resN=0;resN<TK;resN++)
            threadResult[resM][resN]+=regA[resM]*regB[resN];

        }
        }
        load_idx^=1;
        write_idx^=1;
        __syncthreads();
    
}
cp_async_wait_0();
__syncthreads();

for(uint dotidx=0;dotidx<BK;dotidx++){
         
    for(uint i=0;i<TK;i++){
        regA[i]=As[load_idx][threadrow*TK+i][dotidx];
    }
        for(uint i=0;i<TK;i+=4){
           
            float4 b_vec=reinterpret_cast<float4*>(&Bs[load_idx][dotidx][threadcol*TK+i])[0];
            regB[i]=b_vec.x;
            regB[i+1]=b_vec.y;
            regB[i+2]=b_vec.z;
            regB[i+3]=b_vec.w;

        
    
    }
        for(uint resM=0;resM<TK;++resM){
            for(uint resN=0;resN<TK;resN++)
            threadResult[resM][resN]+=regA[resM]*regB[resN];

        }
}


for (uint resM = 0; resM < TK; ++resM) {
        uint global_rowC = cRow * BM + threadrow * TK + resM;
        if (global_rowC < (uint)M) {
            for (uint resN = 0; resN < TK; ++resN) {
                uint global_colC = cCol * BN + threadcol * TK + resN;
                if (global_colC < (uint)N) {
                    C[global_rowC * N + global_colC] = threadResult[resM][resN];
                }
            }
        }
    }
}


 void launch_sgemm_l2_swizzling(int N,int M,int K,float* x,float* y,float*z) {

    dim3 block(256);

    dim3 gridDim(
    (N + BN - 1) / BN,
    (M + BM - 1) / BM
);

    sgemm_l2_swizzling<<<gridDim, block>>>( N,M, K, x, y,z );
}

