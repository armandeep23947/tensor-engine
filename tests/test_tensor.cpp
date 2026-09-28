#include <gtest/gtest.h>
#include "tensor/tensor_core.h"

// sample tests just to check if the pipeline works
TEST(TensorTest, BasicMath) {
    Tensor A({2, 2});
    Tensor B({2,2});
   
    for(size_t i=0;i<4;i++){
        A.data_ptr()[i]=1;B.data_ptr()[i]=1;
    }
    Tensor C=A+B;
    Tensor D=A*B;
    for(int i=0;i<4;i++){
        EXPECT_FLOAT_EQ(C.data_ptr()[i],2)<<"sum values didn't match"<<i;
        EXPECT_FLOAT_EQ(D.data_ptr()[i],1)<<"multiplicated values didn't match"<<i;

    }

}

TEST(TensorMem, TransposeAndContiguous) {
    Tensor A({2, 3});
   
    for(size_t i=0;i<6;i++){
        A.data_ptr()[i]=i+1;
    }

    
    Tensor  B=A.transpose().contiguous();
    EXPECT_EQ(B.cont_ptr(), true);
    EXPECT_FLOAT_EQ(B.data_ptr()[1],4 );
    EXPECT_FLOAT_EQ(B.data_ptr()[4], 3);
   
    
}