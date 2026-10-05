#include "tensor/tensor_core.h"
#include"tensor/value.h"
#include <iostream>


int main() {
    
    
    std::vector<size_t> shape={1024,1024};
    Tensor A(shape);
    Tensor B(shape);

    float counter = 1.0f;
    for (size_t b = 0; b < 1024; ++b) {
        for (size_t r = 0; r < 1024; ++r) {
            
                A({b, r}) = counter;
                counter += 1.0f;
                B({b,r})=counter;
            }
        }
    
    
   Tensor C= A.matmul(B);
   std::cout<<C({10,107})<<std::endl;
      return 0;
}