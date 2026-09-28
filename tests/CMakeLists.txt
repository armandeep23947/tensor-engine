
add_executable(tensor_test test_tensor.cpp)

target_link_libraries(tensor_test PRIVATE tencore GTest::gtest_main)


include(GoogleTest)
gtest_discover_tests(tensor_test)