#include <gtest/gtest.h>
#include "tensor/value.h"
#include "tensor/tensor_core.h"


std::shared_ptr<Value> sum_tensor(std::shared_ptr<Value> x) {
    float total = 0.0f;
    for (size_t i = 0; i < x->data.size(); i++) {
        total += x->data[i];
    }
    
    Tensor out_data({1});
    out_data[0] = total;
    
    auto out = std::make_shared<Value>(out_data, std::vector<std::shared_ptr<Value>>{x}, "sum");
    Value* raw_out = out.get();
    
    out->back_step = [x, raw_out]() {
        // The derivative of sum is 1.0 for every element
        for (size_t i = 0; i < x->data.size(); i++) {
            x->gradient.data_ptr()[i] += 1.0f * raw_out->gradient.data_ptr()[0];
        }
    };
    
    return out;
}

TEST(AutodiffTest, MatmulFiniteDifference) {
    // 1. Create Data Tensors (2x3 and 3x2)
    Tensor ta({2, 3});
    ta[0] = 1.0f; ta[1] = 2.0f; ta[2] = 3.0f;
    ta[3] = 4.0f; ta[4] = 5.0f; ta[5] = 6.0f;

    Tensor tb({3, 2});
    tb[0] = 7.0f;  tb[1] = 8.0f;
    tb[2] = 9.0f;  tb[3] = 10.0f;
    tb[4] = 11.0f; tb[5] = 12.0f;

    auto A = std::make_shared<Value>(ta);
    auto B = std::make_shared<Value>(tb);

    auto C = matmul(A, B); 
    auto Loss = sum_tensor(C); 
    
    Loss->backward();
    
    float exact_grad = A->gradient[0]; 

    float h = 0.01f;
    float old_loss = Loss->data[0];
    
    A->data[0] += h; 
    
    auto C_new = matmul(A, B);
    auto Loss_new = sum_tensor(C_new);
    float new_loss = Loss_new->data[0];
    
    float brute_force_grad = (new_loss - old_loss) / h;

    EXPECT_NEAR(exact_grad, brute_force_grad, 1e-2);
}