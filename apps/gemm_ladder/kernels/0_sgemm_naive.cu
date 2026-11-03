
#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>



__global__
void sgemm_naive(int N,int M,int k, float* x,float * y,float *z){
    const size_t col=blockIdx.x*blockDim.x+threadIdx.x;
    const size_t row=blockDim.y*blockIdx.y+threadIdx.y;
    if(row<M && col<N){
        float temp=0;
        for(int t=0;t<k;t++){
         temp+=x[row*k+t]*y[t*N+col];
        }
        z[row*N+col]=temp;

    }
}
 void launch_sgemm_naive(int N,int M,int K,float* x,float* y,float*z) {

    dim3 block(16, 16);

    dim3 grid(
        (N + 15) / 16,
        (M + 15) / 16
    );

    sgemm_naive<<<grid, block>>>( N,M, K, x, y,z );
}
