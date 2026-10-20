#include <driver_types.h>
#include <iostream>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(val) check_cuda((val),#val ,__FILE__,__LINE__)

inline void check_cuda(cudaError_t result,char const *func,const char * file,int const line){
    if(result!=cudaSuccess){
        std::cerr<<"Cuda error at"<<file<<":"<<line<<"\n"<<
        "Error code:"<<result<<" ("<<cudaGetErrorString(result)<<")\n"<<
        "Failing call:"<<func<<std::endl;
        std::exit(EXIT_FAILURE);

    }
}