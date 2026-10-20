#include "gemmUtils/gemm_utils.h"
#include <cmath>
#include <cstdio>
#include <cstddef>

// Function definitions go here.


void cpu_naive(int M,int N,int k , float a, float*x, float*y, float*z ){
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N; col++) {
            float temp = 0;
            for (int t = 0; t < k; t++) {
                temp += x[row * k + t] * y[t * N + col];
            }
            z[row * N + col] = temp;
        }
    }
}



void check_accuracy(float *z, float *cz,int M,int N){
double tolerance=1e-4;
bool match=true;
for(size_t i=0;i<M*N;i++){
    if(std::abs(cz[i]-z[i])>tolerance){
        printf("Mismatch at index %ld: CPU=%f, GPU=%f\n", i, cz[i], z[i]);
        match=false;
        break;
    }
}
if(match){
    printf("Values at cpu and gpu matches.\n");
}
}

