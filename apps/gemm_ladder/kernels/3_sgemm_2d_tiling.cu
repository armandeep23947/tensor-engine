
#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>



#define BM 128
#define BN 128
#define BK 8
#define TK 8

__global__ 
void sgemm_2d_tiled(int N,int M,int k, float* A,float * B,float *C)
{ uint cRow=blockIdx.y;
    uint cCol=blockIdx.x;
  
    
    uint num_thread_cols = BN / TK;
    uint threadcol=threadIdx.x%num_thread_cols;
    uint threadrow=threadIdx.x/num_thread_cols;

    __shared__ float As[BM*BK];
    __shared__ float Bs[BN*BK];


    A += cRow * BM * k;                  
B += cCol * BN;                   
C += (cRow * BM * N) + (cCol * BN);  
    uint innerRowA=threadIdx.x/BK;
    uint innerColA=threadIdx.x%BK;

    uint innerRowB=threadIdx.x/BN;
    uint innerColB=threadIdx.x%BN;
    float regA[TK];
    float regB[TK];
    float threadResult[TK][TK]={0.0f};
    for(uint bkidx=0;bkidx<k;bkidx+=BK){


        for(uint offset = 0; offset < BM; offset += 32) {
            As[(innerRowA + offset) * BK + innerColA] = A[(innerRowA + offset) * k + innerColA];
        }
        for(uint offset = 0; offset < BK; offset += 2) {
            Bs[(innerRowB + offset) * BN + innerColB] = B[(innerRowB + offset) * N + innerColB];
        }

        __syncthreads();
        A+=BK;
        B+=BK*N;

        for(uint dotidx=0;dotidx<BK;dotidx++){
         
        for(uint i=0;i<8;i++){
            regA[i]=As[((threadrow * TK) +i)*BK+dotidx];
        regB[i]=Bs[dotidx*BN+threadcol*BK+i];
        
    
    }
        for(uint resM=0;resM<TK;++resM){
            for(uint resN=0;resN<TK;resN++)
            threadResult[resM][resN]+=regA[resM]*regB[resN];

        }
    }__syncthreads();

}

for(uint resM=0;resM<TK;++resM){
    for(uint resN=0;resN<TK;resN++){
    uint localrow=(threadrow*TK)+resM;
    uint localcol=threadcol*TK+resN;
    C[localrow*N+localcol]=threadResult[resM][resN];}
}

}

 void launch_sgemm_2d_tiling(int N,int M,int K,float* x,float* y,float*z) {

    dim3 block(256);

    dim3 gridDim(
    (N + BN - 1) / BN,
    (M + BM - 1) / BM
);

    sgemm_2d_tiled<<<gridDim, block>>>( N,M, K, x, y,z );
}

