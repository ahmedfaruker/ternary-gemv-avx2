// Compares our kernels with the Q4_0 and TQ2_0 kernels of llama.cpp on the same matrices.
// Built only when LLAMA_CPP_DIR is set, see CMakeLists.txt.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "dot.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "pack.h"

// llama.cpp kernels are called through a function pointer and cannot be inlined.
// Keep ours out of line too, so both sides pay for the call.
__attribute__((noinline)) static float call_scalar(const uint8_t* packed, const int8_t* x, int n,
                                                   int32_t sum_x) {
    return static_cast<float>(dot_scalar(packed, x, n, sum_x));
}
__attribute__((noinline)) static float call_avx2(const uint8_t* packed, const int8_t* x, int n,
                                                 int32_t sum_x) {
    return static_cast<float>(dot_avx2(packed, x, n, sum_x));
}

struct Entry {
    std::string name;
    std::function<void(float*)> multiply;  // multiplies the whole matrix with x, fills y
    std::vector<double> slices = {};       // best time of each slice, in seconds
};

// Wraps a row kernel into an Entry. The row loop is inside, so std::function costs one
// call per matrix and not one per row.
template <class RowFn>
static Entry make_entry(const char* name, std::vector<uint8_t> matrix, int rows, RowFn dot) {
    const size_t row_bytes = matrix.size() / rows;
    return {name, [matrix = std::move(matrix), rows, row_bytes, dot](float* y) {
                for (int r = 0; r < rows; r++) y[r] = dot(&matrix[r * row_bytes]);
            }};
}

// The CPU clock changes while we measure (turbo), so timing one kernel after the other
// favors whichever runs first. Short alternating slices give all of them the same clock,
// and the median over the slices ignores short jumps.
static void measure(std::vector<Entry>& entries, std::vector<float>& y) {
    const int kRounds = 25;
    const double kSliceSeconds = 0.02;

    volatile float sink = 0;  // uses the results, so the compiler cannot skip the work
    for (int round = 0; round < kRounds; round++) {
        for (Entry& e : entries) {
            double best = 1e30;
            double total = 0;
            while (total < kSliceSeconds) {
                const auto start = std::chrono::steady_clock::now();
                e.multiply(y.data());
                const auto end = std::chrono::steady_clock::now();

                const double seconds = std::chrono::duration<double>(end - start).count();
                best = std::min(best, seconds);
                total += seconds;
                sink = sink + y[round % y.size()];
            }
            e.slices.push_back(best);
        }
    }
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Builds a matrix in which every row is a copy of the given one.
static std::vector<uint8_t> repeat_row(const std::vector<uint8_t>& row, int rows) {
    std::vector<uint8_t> matrix(row.size() * rows);
    for (int r = 0; r < rows; r++) std::memcpy(&matrix[r * row.size()], row.data(), row.size());
    return matrix;
}

static bool run(int rows, int cols) {
    // Same ternary weights and x as bench.cpp.
    std::vector<int8_t> w(cols), x(cols);
    for (int j = 0; j < cols; j++) {
        w[j] = static_cast<int8_t>(j * 7 % 3 - 1);
        x[j] = static_cast<int8_t>(j * 37 % 255 - 127);
    }
    const int32_t sum_x = std::accumulate(x.begin(), x.end(), int32_t{0});
    std::vector<Entry> entries;

    std::vector<uint8_t> row(cols / kBlockWeights * kBlockBytes);
    for (int b = 0; b < cols / kBlockWeights; b++) {
        pack_block(&w[b * kBlockWeights], &row[b * kBlockBytes]);
    }
    entries.push_back(make_entry("dot_scalar", repeat_row(row, rows), rows, [&](const uint8_t* p) {
        return call_scalar(p, x.data(), cols, sum_x);
    }));
    entries.push_back(make_entry("dot_avx2", repeat_row(row, rows), rows, [&](const uint8_t* p) {
        return call_avx2(p, x.data(), cols, sum_x);
    }));

    // llama.cpp converts float data to its own formats.
    const std::vector<float> w_float(w.begin(), w.end()), x_float(x.begin(), x.end());
    for (ggml_type type : {GGML_TYPE_TQ2_0, GGML_TYPE_Q4_0}) {
        const auto* traits = ggml_get_type_traits_cpu(type);
        const ggml_type x_type = traits->vec_dot_type;

        std::vector<uint8_t> ggml_row(ggml_row_size(type, cols));
        std::vector<uint8_t> ggml_x(ggml_row_size(x_type, cols));
        traits->from_float(w_float.data(), ggml_row.data(), cols);
        ggml_get_type_traits_cpu(x_type)->from_float(x_float.data(), ggml_x.data(), cols);

        entries.push_back(make_entry(ggml_type_name(type), repeat_row(ggml_row, rows), rows,
                                     [vec_dot = traits->vec_dot, cols, ggml_x](const uint8_t* p) {
                                         float result = 0;
                                         vec_dot(cols, &result, 0, p, 0, ggml_x.data(), 0, 1);
                                         return result;
                                     }));
    }

    std::vector<float> y(rows);
    measure(entries, y);

    float expected = 0;
    for (int j = 0; j < cols; j++) expected += static_cast<float>(w[j] * x[j]);

    std::printf("%d x %d (exact dot = %.1f)\n", rows, cols, expected);
    bool ok = true;
    for (const Entry& e : entries) {
        const double weights = static_cast<double>(rows) * cols;
        e.multiply(y.data());
        const float dot = y[0];
        std::printf("  %-10s %6.1f Gweights/s   (dot = %.1f)\n", e.name.c_str(),
                    weights / median(e.slices) / 1e9, dot);
        // Q4_0 stores ternary weights only approximately; the others must be right.
        if (e.name != "q4_0" && std::fabs(dot - expected) > 0.5f) {
            std::printf("  ERROR: wrong result\n");
            ok = false;
        }
    }
    return ok;
}

int main() {
    ggml_cpu_init();
    // What the linked llama.cpp was compiled for. Our kernels always use AVX2 only.
    std::printf("llama.cpp build: AVX2=%d AVX512=%d AVX512_VNNI=%d\n", ggml_cpu_has_avx2(),
                ggml_cpu_has_avx512(), ggml_cpu_has_avx512_vnni());
    bool ok = run(1024, 1024);     // fits in cache
    ok = run(32768, 16384) && ok;  // does not fit in cache
    return ok ? 0 : 1;
}
