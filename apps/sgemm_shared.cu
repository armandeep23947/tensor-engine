
#include <cstdlib>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <curand_mtgp32_kernel.h>
#include <driver_types.h>
#include <stdio.h>
#include "gemmUtils/gemm_utils.h"


__global__
void sgemm_shared(int M,int N,int k, float a, float* x,float * y,float *z){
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
}

    if(row<M && col<N)
    {
        z[row*N +col]=temp;

    }
}


int main(){

    // int sizes[] = {1, 17, 33, 100, 255, 256, 257, 1023};
    // int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    // for (int step = 0; step < num_sizes; step++) {
    //     int dim = sizes[step];
     int dim=4096;
    int M =dim , N =dim , k =dim ; 
        
    //     printf("Testing pathological size: %d x %d...\n", M, N);
  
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
    // cpu_naive(M, N,  k,  x, y, cz);
   
    dim3 blockDim(16,16);
    dim3 gridDim((N+blockDim.x-1)/blockDim.x,(M+blockDim.y-1)/blockDim.y);
   cudaMemcpy(d_x,x,M*k*sizeof(float),cudaMemcpyHostToDevice);
   cudaMemcpy(d_y,y,N*k*sizeof(float),cudaMemcpyHostToDevice);
 
     cudaEvent_t start,stop;
     cudaEventCreate(&start);
     cudaEventCreate(&stop);

    cudaEventRecord(start);
    sgemm_shared<<<gridDim,blockDim>>>(M, N,k, 2.0f, d_x, d_y,d_z);
    cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    printf("KERNEL PANIC: %s\n", cudaGetErrorString(err));
}
    cudaEventRecord(stop);
     cudaEventSynchronize(stop);
    cudaDeviceSynchronize();
   cudaMemcpy(z,d_z,N*M*sizeof(float),cudaMemcpyDeviceToHost);

     float millisecond=0;
    cudaEventElapsedTime(&millisecond
        ,start,stop);

     printf("Total time ellapsed:%f,\n",millisecond);
   //  check_accuracy(z,cz,  M,  N);

     cudaFree(d_x);
     cudaFree(d_y);
     cudaFree(d_z);
     free(z);
     free(x);
     free(y);
    free(cz);
}