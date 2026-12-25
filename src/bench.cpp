#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "dot.h"
#include "gemv.h"
#include "pack.h"

// Both row kernels have this signature, so one function can time either of them.
using Kernel = int32_t (*)(const uint8_t*, const int8_t*, int, int32_t);

// Calls multiply(repeat) repeatedly and returns the best time in seconds.
// multiply computes the whole product and returns one of its results.
template <class Fn>
static double best_seconds(Fn multiply) {
    volatile float sink = 0;  // uses the results, so the compiler cannot skip the work
    double best = 1e30;
    double total = 0;

    // At least 20 repeats and 0.5 s: small matrices need more repeats to be stable.
    for (int repeat = 0; repeat < 20 || total < 0.5; repeat++) {
        const auto start = std::chrono::steady_clock::now();
        const float result = multiply(repeat);
        const auto end = std::chrono::steady_clock::now();

        const double seconds = std::chrono::duration<double>(end - start).count();
        best = std::min(best, seconds);
        total += seconds;
        sink = sink + result;
    }
    return best;
}

// Times a row kernel over all rows. x is already int8 here.
static double kernel_seconds(Kernel kernel, const std::vector<uint8_t>& packed,
                             const std::vector<int8_t>& x, int rows, int cols) {
    const size_t row_bytes = static_cast<size_t>(cols / kBlockWeights) * kBlockBytes;
    int32_t sum_x = 0;
    for (int8_t v : x) sum_x += v;

    std::vector<int32_t> y(rows);
    return best_seconds([&](int repeat) {
        for (int r = 0; r < rows; r++) {
            y[r] = kernel(packed.data() + r * row_bytes, x.data(), cols, sum_x);
        }
        return static_cast<float>(y[repeat % rows]);
    });
}

// Times the full product, including the conversion of x from float to int8.
static double gemv_seconds(const std::vector<uint8_t>& packed, const std::vector<int8_t>& x,
                           int rows, int cols) {
    const std::vector<float> scale_w(rows, 1.0f), x_float(x.begin(), x.end());
    std::vector<float> y(rows);
    return best_seconds([&](int repeat) {
        gemv(packed.data(), scale_w.data(), rows, cols, x_float.data(), y.data());
        return y[repeat % rows];
    });
}

static void run(int rows, int cols) {
    const int row_bytes = cols / kBlockWeights * kBlockBytes;

    // Speed does not depend on the values, so every row gets the same weights.
    std::vector<int8_t> w(cols), x(cols);
    for (int j = 0; j < cols; j++) {
        w[j] = static_cast<int8_t>(j * 7 % 3 - 1);
        x[j] = static_cast<int8_t>(j * 37 % 255 - 127);
    }
    std::vector<uint8_t> packed(static_cast<size_t>(rows) * row_bytes);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < cols / kBlockWeights; b++) {
            pack_block(&w[b * kBlockWeights], &packed[r * row_bytes + b * kBlockBytes]);
        }
    }

    const double weights = static_cast<double>(rows) * cols;
    // Best times in seconds.
    const double scalar = kernel_seconds(dot_scalar, packed, x, rows, cols);
    const double avx2 = kernel_seconds(dot_avx2, packed, x, rows, cols);
    const double full = gemv_seconds(packed, x, rows, cols);
    std::printf("%d x %d\n", rows, cols);
    std::printf("  dot_scalar: %.2f Gweights/s\n", weights / scalar / 1e9);
    std::printf("  dot_avx2:   %.2f Gweights/s\n", weights / avx2 / 1e9);
    std::printf("  gemv:       %.2f Gweights/s\n", weights / full / 1e9);
}

int main() {
    run(1024, 1024);    // 256 KB, fits in cache
    run(32768, 16384);  // 128 MB, does not fit in cache
    return 0;
}
