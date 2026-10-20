
#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>
#include "gemmUtils/gemm_utils.h"

// BK CHUNK SIZE
// BM BLOCK ROWS OF C
// BN BLOCK COLS OF C
// TK THREAD MULTIPLIER
#define BM 64
#define BN 64
#define BK 8
#define TK 8

__global__ 
void sgemm_tiled(int M,int N,int k, float a, float* A,float * B,float *C)
{ uint cRow=blockIdx.y;
    uint cCol=blockIdx.x;
   
    uint threadcol=threadIdx.x%BN;
    uint threadrow=threadIdx.x/BN;

    __shared__ float As[BM*BK];
    __shared__ float Bs[BN*BK];


    A += cRow * BM * k;                  // Skip to the correct row band in A
B += cCol * BN;                      // Skip to the correct column band in B
C += (cRow * BM * N) + (cCol * BN);  // Skip to the exact tile in C
    uint innerRowA=threadIdx.x/BK;
    uint innerColA=threadIdx.x%BK;

    uint innerRowB=threadIdx.x/BN;
    uint innerColB=threadIdx.x%BN;
    float threadResult[TK]={0.0f};
    for(uint bkidx=0;bkidx<k;bkidx+=BK){

        As[innerRowA * BK + innerColA] = A[innerRowA * k + innerColA];
        Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];

        __syncthreads();
        A+=BK;
        B+=BK*N;

        for(uint dotidx=0;dotidx<BK;dotidx++){


        float Btemp=Bs[dotidx*BN+threadcol];
        for(uint res=0;res<TK;++res){
            threadResult[res]+=As[(threadrow*TK+res)*BK+dotidx]*Btemp;

        }
    }__syncthreads();

}

for(uint res=0;res<TK;++res){
    uint localrow=(threadrow*TK)+res;
    uint localcol=threadcol;
    C[localrow*N+localcol]=threadResult[res];
}

}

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
   //  cpu_naive(M, N,  k, x, y, cz);
   
    dim3 blockDim(512);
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
    // check_accuracy(z,cz,  M,  N);

     cudaFree(d_x);
     cudaFree(d_y);
     cudaFree(d_z);
     free(z);
     free(x);
     free(y);
    free(cz);
}