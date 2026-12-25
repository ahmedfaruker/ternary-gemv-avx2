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

# Optional comparison with llama.cpp. Build llama.cpp first, then configure with
#   -DLLAMA_CPP_DIR=<path to llama.cpp>
# LLAMA_CPP_BUILD selects another build of it, e.g. one with GGML_NATIVE=ON.
set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp folder, already built")
set(LLAMA_CPP_BUILD "build" CACHE STRING "Build folder inside LLAMA_CPP_DIR")
if(LLAMA_CPP_DIR)
  find_package(OpenMP REQUIRED)
  foreach(lib ggml ggml-cpu ggml-base)
    find_library(${lib}_LIBRARY ${lib} REQUIRED
                 PATHS ${LLAMA_CPP_DIR}/${LLAMA_CPP_BUILD}/ggml/src NO_DEFAULT_PATH)
  endforeach()
  add_executable(bench_llama src/bench_llama.cpp)
  target_include_directories(bench_llama PRIVATE ${LLAMA_CPP_DIR}/ggml/include)
  target_link_libraries(bench_llama PRIVATE ${ggml_LIBRARY} ${ggml-cpu_LIBRARY}
                        ${ggml-base_LIBRARY} OpenMP::OpenMP_CXX)
endif()
