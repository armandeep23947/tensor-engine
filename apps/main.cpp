#include "tensor/tensor_core.h"
#include <iostream>
#include <stdexcept>

int main() {
    
    std::cout << "Creating a 2x3x4 Tensor...\n";
    Tensor A({2, 3, 4});

   
    float counter = 1.0f;
    for (size_t b = 0; b < 2; ++b) {
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 4; ++c) {
                A({b, r, c}) = counter;
                counter += 1.0f;
            }
        }
    }

    
    std::cout << "A({1, 2, 3}) = " << A({1, 2, 3}) << " (Expected: 24)\n\n";

   

    return 0;
}