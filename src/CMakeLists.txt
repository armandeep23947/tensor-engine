add_library(tencore STATIC tensor_core.cpp value.cpp)
target_include_directories(tencore PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_features(tencore PUBLIC cxx_std_20)
target_compile_options(tencore PRIVATE 
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>
    -O2 -g -fno-omit-frame-pointer
)


