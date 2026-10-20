add_library(tencore STATIC tensor_core.cpp value.cpp)
target_include_directories(tencore PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_features(tencore PUBLIC cxx_std_20)
target_compile_options(tencore PRIVATE 
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>
    -O2 -g -fno-omit-frame-pointer
)

# GEMM utility library
add_library(gemm_utils STATIC
    gemm_utils.cpp
)

target_include_directories(gemm_utils PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_features(gemm_utils PUBLIC cxx_std_20)


target_compile_options(gemm_utils PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror;-Wno-unused-variable;-Wno-unused-parameter;-O2;-g;-fno-omit-frame-pointer>"
)