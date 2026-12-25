#include <cstdio>

int main() {
    // Derleyiciye değil, programın şu an çalıştığı işlemciye sorar.
    if (!__builtin_cpu_supports("avx2")) {
        std::printf("AVX2: yok\n");
        return 1;
    }
    std::printf("AVX2: var\n");
    return 0;
}
