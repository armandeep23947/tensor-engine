
#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>


__global__
void sgemm_shared(int N,int M,int k,  float* x,float * y,float *z){
    const size_t col=blockIdx.x*blockDim.x+threadIdx.x;
    const size_t row=blockDim.y*blockIdx.y+threadIdx.y;
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    float temp=0.0f;
    for(size_t i=0;i<k/16;i++){
    As[ty][tx]=x[row*k +(i*16+tx)];
    Bs[ty][tx]=y[(i*16+ty)*N+col];

    __syncthreads();

    for(int i=0;i<16;i++){
        temp+=As[ty][i] * Bs[i][tx];;
    }

     __syncthreads(); 
}

    if(row<M && col<N)
    {
        z[row*N +col]=temp;

    }
}

void launch_sgemm_shared(int N,int M,int K,float* x,float* y,float*z) {

    dim3 block(16, 16);

    dim3 grid(
        (N + 15) / 16,
        (M + 15) / 16
    );

    sgemm_shared<<<grid, block>>>( N,M, K, x, y,z );
}

