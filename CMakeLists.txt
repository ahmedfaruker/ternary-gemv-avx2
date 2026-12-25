cmake_minimum_required(VERSION 3.20)
project(ternary_gemv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to Release; otherwise CMake sets no build type.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-O3 -mavx2 -Wall -Wextra)

add_executable(main src/main.cpp)
add_executable(bench src/bench.cpp)

enable_testing()
add_executable(test_pack tests/test_pack.cpp)
target_include_directories(test_pack PRIVATE src)
add_test(NAME pack COMMAND test_pack)

add_executable(test_dot tests/test_dot.cpp)
target_include_directories(test_dot PRIVATE src)
add_test(NAME dot COMMAND test_dot)

add_executable(test_gemv tests/test_gemv.cpp)
target_include_directories(test_gemv PRIVATE src)
add_test(NAME gemv COMMAND test_gemv)
