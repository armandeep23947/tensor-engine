

#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>
#include <vector_types.h>



#define BM 128
#define BN 128
#define BK 8
#define TK 8

__global__ 
void sgemm_vec_smem(int N,int M,int k, float* A,float * B,float *C)
{ 
    uint cRow=blockIdx.y;
    uint cCol=blockIdx.x;
    
    uint num_thread_cols = BN / TK;
    uint threadcol=threadIdx.x%num_thread_cols;
    uint threadrow=threadIdx.x/num_thread_cols;

    __shared__ float As[BM*BK];
    __shared__ float Bs[BK*BN];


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
    for(uint bkidx=0;bkidx<k;bkidx+=BK){


        reinterpret_cast<float4*>(As)[innerRowA * (BK / 4) + innerColA] = 
            reinterpret_cast<float4*>(A)[innerRowA * (k / 4) + innerColA];
        
        reinterpret_cast<float4*>(Bs)[innerRowB * (BN / 4) + innerColB] = 
            reinterpret_cast<float4*>(B)[innerRowB * (N / 4) + innerColB];

        __syncthreads();
        A+=BK;
        B+=BK*N;

        for(uint dotidx=0;dotidx<BK;dotidx++){
         
        for(uint i=0;i<8;i++){
            regA[i]=As[((threadrow * TK) +i)*BK+dotidx];
        regB[i]=Bs[dotidx*BN+threadcol*TK+i];
        
    
    }
        for(uint resM=0;resM<TK;++resM){
            for(uint resN=0;resN<TK;resN++)
            threadResult[resM][resN]+=regA[resM]*regB[resN];

        }
    }__syncthreads();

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

 void launch_sgemm_vec_smem(int N,int M,int K,float* x,float* y,float*z) {

    dim3 block(256);

    dim3 gridDim(
    (N + BN - 1) / BN,
    (M + BM - 1) / BM
);

    sgemm_vec_smem<<<gridDim, block>>>( N,M, K, x, y,z );
}
