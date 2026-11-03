
#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>


#define BM 64
#define BN 64
#define BK 8
#define TK 8

__global__ 
void sgemm_tiled(int N,int M,int k, float* A,float * B,float *C)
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


 void launch_sgemm_1d_tiling(int N,int M,int K,float* x,float* y,float*z) {

    dim3 block(512);

    dim3 gridDim(
    (N + BN - 1) / BN,
    (M + BM - 1) / BM
);

    sgemm_tiled<<<gridDim, block>>>( N,M, K, x, y,z );
}

