cmake_minimum_required(VERSION 3.20)
project(ternary_gemv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Derleme tipi verilmezse Release kullan; yoksa optimizasyonsuz derlenir.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-O3 -mavx2 -Wall -Wextra)

add_executable(main src/main.cpp)
