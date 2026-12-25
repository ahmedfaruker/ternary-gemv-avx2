#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "gemv.h"
#include "pack.h"

static int failures = 0;

static void check_near(const char* name, int index, double got, double expected, double tolerance) {
    if (!(std::fabs(got - expected) <= tolerance)) {  // written this way so NaN also fails
        std::printf("FAIL %s [%d]: %g, expected %g +- %g\n", name, index, got, expected, tolerance);
        failures++;
    }
}

static std::vector<uint8_t> pack_matrix(const std::vector<int8_t>& w) {
    std::vector<uint8_t> packed(w.size() / kBlockWeights * kBlockBytes);
    for (size_t b = 0; b < w.size() / kBlockWeights; b++) {
        pack_block(&w[b * kBlockWeights], &packed[b * kBlockBytes]);
    }
    return packed;
}

// Computed by hand: scale_x = 1.27 / 127 = 0.01, so q = [127, -50, 25].
static void test_quantize_known() {
    const float x[3] = {1.27f, -0.50f, 0.254f};
    const int expected[3] = {127, -50, 25};
    int8_t q[3];
    const float scale_x = quantize_x(x, 3, q);
    check_near("quantize scale", 0, scale_x, 0.01, 1e-6);
    for (int j = 0; j < 3; j++) check_near("quantize value", j, q[j], expected[j], 0);
}

static void test_zero_x() {
    const int cols = kBlockWeights;
    std::vector<int8_t> w(2 * cols, 1);
    std::vector<float> scale_w = {0.5f, 2.0f}, x(cols, 0.0f), y(2, -1.0f);
    gemv(pack_matrix(w).data(), scale_w.data(), 2, cols, x.data(), y.data());
    for (int r = 0; r < 2; r++) check_near("zero x", r, y[r], 0, 0);
}

// Columns that do not fill a whole block must be rejected, not silently ignored.
static void test_invalid_cols() {
    std::vector<uint8_t> packed(2 * kBlockBytes);
    std::vector<float> scale_w = {1.0f}, x(2 * kBlockWeights, 1.0f), y(1);
    for (int cols : {1, 127, 200}) {
        bool thrown = false;
        try {
            gemv(packed.data(), scale_w.data(), 1, cols, x.data(), y.data());
        } catch (const std::invalid_argument&) {
            thrown = true;
        }
        if (!thrown) {
            std::printf("FAIL invalid cols: cols=%d was accepted\n", cols);
            failures++;
        }
    }
}

// Compares gemv with the same ternary product computed in double.
// integer_x: x holds whole numbers with a maximum of 127, so scale_x = 1, nothing is
// rounded and the results must be equal. Otherwise each x[j] is off by at most
// scale_x / 2, which bounds the error of a row by |scale_w| * scale_x / 2 * nonzeros.
static void test_random(bool integer_x) {
    std::mt19937 rng(44);  // fixed seed, so a failure can be reproduced
    std::uniform_int_distribution<int> ternary(-1, 1);
    std::uniform_int_distribution<int> int8_value(-127, 127);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    const int rows = 17;
    for (int cols : {128, 256, 1024}) {
        for (int trial = 0; trial < 100; trial++) {
            std::vector<int8_t> w(rows * cols);
            std::vector<float> scale_w(rows), x(cols), y(rows);
            for (int8_t& v : w) v = static_cast<int8_t>(ternary(rng));
            // Powers of two keep the exact test exact.
            for (int r = 0; r < rows; r++) scale_w[r] = std::ldexp(1.0f, r % 5 - 2);
            for (float& v : x) v = integer_x ? static_cast<float>(int8_value(rng)) : normal(rng);
            if (integer_x) x[0] = 127.0f;

            gemv(pack_matrix(w).data(), scale_w.data(), rows, cols, x.data(), y.data());

            double max_abs = 0;
            for (float v : x) max_abs = std::fmax(max_abs, std::fabs(v));
            for (int r = 0; r < rows; r++) {
                double sum = 0;
                int nonzeros = 0;
                for (int j = 0; j < cols; j++) {
                    sum += static_cast<double>(w[r * cols + j]) * x[j];
                    nonzeros += w[r * cols + j] != 0;
                }
                // The extra 1% leaves room for float rounding.
                const double bound = scale_w[r] * (max_abs / 127) / 2 * nonzeros * 1.01;
                check_near(integer_x ? "gemv exact" : "gemv float", r, y[r], scale_w[r] * sum,
                           integer_x ? 0 : bound);
            }
            if (failures > 0) return;  // one failing matrix is enough to debug
        }
    }
}

int main() {
    test_quantize_known();
    test_zero_x();
    test_invalid_cols();
    test_random(true);
    test_random(false);

    if (failures == 0) std::printf("gemv tests passed\n");
    return failures == 0 ? 0 : 1;
}
