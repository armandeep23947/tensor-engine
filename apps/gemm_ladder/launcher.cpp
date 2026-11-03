#include<iostream>
#include<unistd.h>
#include<sys/wait.h>
#include <bits/stdc++.h>

using namespace std;
struct padding{
int BM;
int BN;
int BK;

};

std::unordered_map<string,padding> store={
  {"0_sgemm_naive",{1,1,1}},
  {"1_sgemm_shared",{1,1,1}},
  {"2_sgemm_1d_tiling",{64,64,8}},
  {"3_sgemm_2d_tiling",{128,128,8}},
  {"4_sgemm_vec_smem",{128,128,8}},
  {"5_sgemm_transpose_smem",{128,128,8}},
  {"6_sgemm_double_buffer",{128,128,8}},
  {"7_sgemm_double_buffer_async",{128,128,8}},
  {"8_sgemm_async_without_transpose",{128,128,8}},
  {"9_sgemm_l2_swizzling",{128,128,8}},
  {"10_hgemm_mma_ptx",{128,128,16}},
  {"11_hgemm_xor_double_buffer",{128,128,16}},
  {"12_hgemm_multistage",{128,128,16}},
  {"13_hgemm_final",{128,128,16}},

};
int main(int argc,char *argv[]){
    if(argc!=6){
        std::cerr<<"Not enough ";
    }
    pid_t pid=fork();

    if(pid==0){

     execvp();
        perror("Exec failed!");
        return 1;
    }
    else if(pid>0){
       int status;
       wait(pid,&status ,0);
    }
    else{
        perror("Fork failed!");
        return 1;
    }
}