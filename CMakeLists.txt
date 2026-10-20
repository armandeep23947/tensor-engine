cmake_minimum_required(VERSION 3.15...4.4)

set(CMAKE_CUDA_ARCHITECTURES 86)

project(tensorCore LANGUAGES CXX CUDA)

include(FetchContent)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)

FetchContent_MakeAvailable(googletest)

enable_testing()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(src)
add_subdirectory(apps)
add_subdirectory(tests)