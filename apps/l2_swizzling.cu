
#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>
#include <sys/types.h>
#include <vector_types.h>
#include "gemmUtils/gemm_utils.h"
#include <cstdint>
#include <cublas_v2.h>

// BK CHUNK SIZE
// BM BLOCK ROWS OF C
// BN BLOCK COLS OF C
// TK THREAD MULTIPLIER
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
void sgemm_tiled(int M,int N,int k, float a, float* A,float * B,float *C)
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



int main(){
    int dim=4096;
    int M =dim, N =dim, k =dim; 
        
  
  
    float *x,*y,*z,*d_x,*d_y,*d_z;
    //*d_cublas;
    
    x=(float*)std::malloc(k*M*sizeof(float));
    y=(float*)std::malloc(k*N*sizeof(float));
    z=(float*)std::malloc(N*M*sizeof(float));
    cudaMalloc(&d_x,M*k*sizeof(float));
    cudaMalloc(&d_y,N*k*sizeof(float));
    cudaMalloc(&d_z,M*N*sizeof(float));
    //cudaMalloc(&d_cublas, (size_t)M * N * sizeof(float));
    //cudaMemset(d_cublas, 0, (size_t)M * N * sizeof(float));
    
    // cpu
     float *cz;
    
     cz=(float*)std::malloc(N*M*sizeof(float));

    for(size_t i=0;i<M*k;i++){
        
        x[i]=1.0f;
        }
    for(size_t i=0;i<N*k;i++){
        y[i]=2.0f;
    }
     //cpu_naive(M, N,  k, x, y, cz);
   
    dim3 blockDim(256,1,1);
    dim3 gridDim(
    (N + BN - 1) / BN,
    (M + BM - 1) / BM
);
   cudaMemcpy(d_x,x,M*k*sizeof(float),cudaMemcpyHostToDevice);
   cudaMemcpy(d_y,y,N*k*sizeof(float),cudaMemcpyHostToDevice);
        cudaEvent_t start,stop;
     cudaEventCreate(&start);
     cudaEventCreate(&stop);

    cudaEventRecord(start);
 
     
    sgemm_tiled<<<gridDim,blockDim>>>(M, N,k, 2.0f, d_x, d_y,d_z);
    cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    printf("KERNEL PANIC: %s\n", cudaGetErrorString(err));
}
  
    cudaDeviceSynchronize();
     cudaEventRecord(stop);
     cudaEventSynchronize(stop);
    cudaDeviceSynchronize();
   

  
 float millisecond=0;
    cudaEventElapsedTime(&millisecond
        ,start,stop);

     printf("Total time ellapsed:%f,\n",millisecond);
     //check_accuracy(z,cz,  M,  N);
// cublasHandle_t handle;
//     cublasCreate(&handle);

//     cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);

//     float alpha = 1.0f;
//     float beta  = 0.0f;
    
//     cublasSgemm(
//         handle,
//         CUBLAS_OP_N, CUBLAS_OP_N,
//         N, M, k,          
//         &alpha,
//         d_y, N,           
//         d_x, k,
//         &beta,
//         d_cublas, N      
//     );
//     cudaDeviceSynchronize();

//     // Copy both results back to Host RAM:
//     cudaMemcpy(z,  d_z,      (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost);
//     cudaMemcpy(cz, d_cublas, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost);

//     float max_diff = 0.0f;
//     size_t mismatch_count = 0;
//     for (size_t i = 0; i < (size_t)M * N; i++) {
//         float diff = std::fabs(z[i] - cz[i]);
//         if (diff > max_diff) max_diff = diff;
//         if (diff > 1e-3f) {
//             if (mismatch_count < 5) {
//                 printf("Mismatch at index %zu (row %zu, col %zu): Custom = %f, cuBLAS = %f (diff = %e)\n",
//                        i, i / N, i % N, z[i], cz[i], diff);
//             }
//             mismatch_count++;
//         }
//     }

//     if (mismatch_count == 0) {
//         printf("VERIFICATION PASSED! 0 mismatches against cuBLAS (CUBLAS_PEDANTIC_MATH). Max diff = %e\n", max_diff);
//     } else {
//         printf("VERIFICATION FAILED! %zu mismatches found. Max diff = %e\n", mismatch_count, max_diff);
//     }

    //cublasDestroy(handle);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_z);
    //cudaFree(d_cublas);
    free(x);
    free(y);
    free(z);
    free(cz);

    return 0;
}