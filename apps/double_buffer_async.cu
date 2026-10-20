

#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>
#include <vector_types.h>
#include "gemmUtils/gemm_utils.h"
#include <cstdint>

// BK CHUNK SIZE
// BM BLOCK ROWS OF C
// BN BLOCK COLS OF C
// TK THREAD MULTIPLIER
#define BM 128
#define BN 128
#define BK 8
#define TK 8

__device__ __forceinline__ void cp_async_4B(void* smem_ptr, const void* global_ptr) {
    uint32_t smem_int = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(smem_int), "l"(global_ptr));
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
{ 
    uint cRow=blockIdx.y;
    uint cCol=blockIdx.x;
    
    uint num_thread_cols = BN / TK;
    uint threadcol=threadIdx.x%num_thread_cols;
    uint threadrow=threadIdx.x/num_thread_cols;

    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];

    


    A += cRow * BM * k;                  
B += cCol * BN;                   
C += (cRow * BM * N) + (cCol * BN);  
    // A-> 128*2
    uint innerRowA=threadIdx.x/(BK/4); // BK/4->2
    uint innerColA=threadIdx.x%(BK/4); 

    uint innerRowB=threadIdx.x/(BN/4);
    uint innerColB=threadIdx.x%(BN/4);
    float regA[TK];
    float regB[TK];
    float threadResult[TK][TK]={0.0f};


   
    uint a_col = innerColA * 4; 
    uint b_col=  innerColB *4;
    cp_async_4B(&As[0][a_col + 0][innerRowA] ,&A[innerRowA*k + a_col]);
    cp_async_4B(&As[0][a_col + 1][innerRowA] ,&A[innerRowA*k + a_col+1]);
    cp_async_4B(&As[0][a_col + 2][innerRowA] ,&A[innerRowA*k + a_col+2]);
    cp_async_4B(&As[0][a_col + 3][innerRowA] ,&A[innerRowA*k + a_col+3]);
    
    cp_async_4B(&Bs[0][innerRowB][b_col] ,&B[innerRowB*N + b_col]);
    cp_async_4B(&Bs[0][innerRowB][b_col+1] ,&B[innerRowB*N + b_col+1]);
    cp_async_4B(&Bs[0][innerRowB][b_col+2] ,&B[innerRowB*N + b_col+2]);
    cp_async_4B(&Bs[0][innerRowB][b_col+3] ,&B[innerRowB*N + b_col+3]);
    
    cp_async_commit();
    cp_async_wait_0();
    __syncthreads();

    int load_idx=0;
    int write_idx=1;
    for(uint bkidx=BK;bkidx<k;bkidx+=BK){
    
        A+=BK;
        B+=BK*N;

        cp_async_4B(&As[write_idx][a_col + 0][innerRowA] ,&A[innerRowA*k + a_col]);
    cp_async_4B(&As[write_idx][a_col + 1][innerRowA] ,&A[innerRowA*k + a_col+1]);
    cp_async_4B(&As[write_idx][a_col + 2][innerRowA] ,&A[innerRowA*k + a_col+2]);
    cp_async_4B(&As[write_idx][a_col + 3][innerRowA] ,&A[innerRowA*k + a_col+3]);

    cp_async_4B(&Bs[write_idx][innerRowB][b_col] ,&B[innerRowB*N + b_col]);
    cp_async_4B(&Bs[write_idx][innerRowB][b_col+1] ,&B[innerRowB*N + b_col+1]);
    cp_async_4B(&Bs[write_idx][innerRowB][b_col+2] ,&B[innerRowB*N + b_col+2]);
    cp_async_4B(&Bs[write_idx][innerRowB][b_col+3] ,&B[innerRowB*N + b_col+3]);


        
    cp_async_commit();
    cp_async_wait_1();
    __syncthreads();

        for(uint dotidx=0;dotidx<BK;dotidx++){
            for(uint i=0;i<TK;i+=4){
                float4 a_vec=reinterpret_cast<float4*>(&As[load_idx][dotidx][threadrow*TK+i])[0];
            regA[i]=a_vec.x;
            regA[i+1]=a_vec.y;
            regA[i+2]=a_vec.z;
            regA[i+3]=a_vec.w;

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
    
}
cp_async_wait_0();
__syncthreads();

for(uint dotidx=0;dotidx<BK;dotidx++){
         
        for(uint i=0;i<TK;i+=4){
            float4 a_vec=reinterpret_cast<float4*>(&As[load_idx][dotidx][threadrow*TK+i])[0];
            regA[i]=a_vec.x;
            regA[i+1]=a_vec.y;
            regA[i+2]=a_vec.z;
            regA[i+3]=a_vec.w;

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


for(uint resM=0;resM<TK;++resM){
    // packing 8 floats in 128 bit boxes 
    float4 c_box1 = make_float4(
            threadResult[resM][0], threadResult[resM][1], 
            threadResult[resM][2], threadResult[resM][3]);
        
        float4 c_box2 = make_float4(
            threadResult[resM][4], threadResult[resM][5], 
            threadResult[resM][6], threadResult[resM][7]);
    uint localrow=(threadrow*TK)+resM;
    uint localcol=(threadcol*TK)/4;
reinterpret_cast<float4*>(C)[localrow*(N/4)+localcol] = c_box1;
reinterpret_cast<float4*>(C)[localrow*(N/4)+localcol+1] = c_box2;

}}


int main(){

     int dim=4096;
    int M =dim , N =dim , k =dim ; 
        
  
  
    float *x,*y,*z,*d_x,*d_y,*d_z;
    
    x=(float*)std::malloc(k*M*sizeof(float));
    y=(float*)std::malloc(k*N*sizeof(float));
    z=(float*)std::malloc(N*M*sizeof(float));
    cudaMalloc(&d_x,M*k*sizeof(float));
    cudaMalloc(&d_y,N*k*sizeof(float));
    cudaMalloc(&d_z,M*N*sizeof(float));
    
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
   
    dim3 blockDim(256);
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
   cudaMemcpy(z,d_z,N*M*sizeof(float),cudaMemcpyDeviceToHost);

  
 float millisecond=0;
    cudaEventElapsedTime(&millisecond
        ,start,stop);

     printf("Total time ellapsed:%f,\n",millisecond);
     //check_accuracy(z,cz,  M,  N);

     cudaFree(d_x);
     cudaFree(d_y);
     cudaFree(d_z);
     free(z);
     free(x);
     free(y);
    free(cz);
}