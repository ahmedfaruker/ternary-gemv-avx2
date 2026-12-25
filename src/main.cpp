#include <cstdio>

int main() {
    // Asks the CPU the program is running on, not the compiler.
    if (!__builtin_cpu_supports("avx2")) {
        std::printf("AVX2: not supported\n");
        return 1;
    }
    std::printf("AVX2: supported\n");
    return 0;
}
