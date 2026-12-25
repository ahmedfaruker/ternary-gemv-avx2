#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "dot.h"
#include "pack.h"

static int failures = 0;

// Reference: plain dot product on the unpacked weights.
static int32_t dot_plain(const std::vector<int8_t>& w, const std::vector<int8_t>& x) {
    int32_t sum = 0;
    for (size_t j = 0; j < w.size(); j++) sum += w[j] * x[j];
    return sum;
}

// Packs w, runs dot_scalar and compares it with the expected value.
static void check_dot(const char* name, const std::vector<int8_t>& w,
                      const std::vector<int8_t>& x, int32_t expected) {
    const int n = static_cast<int>(w.size());
    std::vector<uint8_t> packed(n / kBlockWeights * kBlockBytes);
    for (int b = 0; b < n / kBlockWeights; b++) {
        pack_block(&w[b * kBlockWeights], &packed[b * kBlockBytes]);
    }
    const int32_t sum_x = std::accumulate(x.begin(), x.end(), int32_t{0});

    const int32_t got = dot_scalar(packed.data(), x.data(), n, sum_x);
    if (got != expected) {
        std::printf("FAIL %s (n=%d): %d, expected %d\n", name, n, got, expected);
        failures++;
    }
}

// Computed by hand: [+1, -1, 0] . [5, 3, 2] = 2, the rest is zero.
static void test_known_value() {
    std::vector<int8_t> w(kBlockWeights, 0), x(kBlockWeights, 0);
    w[0] = 1;
    w[1] = -1;
    x[0] = 5;
    x[1] = 3;
    x[2] = 2;
    check_dot("example", w, x, 2);
}

// The largest and smallest results a row can produce.
static void test_extremes() {
    const int n = 1024;
    for (int wv : {-1, 1}) {
        for (int xv : {-127, 127}) {
            std::vector<int8_t> w(n, static_cast<int8_t>(wv)), x(n, static_cast<int8_t>(xv));
            check_dot("extremes", w, x, wv * xv * n);
        }
    }
}

static void test_random() {
    std::mt19937 rng(42);  // fixed seed, so a failure can be reproduced
    std::uniform_int_distribution<int> ternary(-1, 1);
    std::uniform_int_distribution<int> int8_value(-127, 127);

    for (int n : {128, 256, 384, 1024}) {
        for (int trial = 0; trial < 1000; trial++) {
            std::vector<int8_t> w(n), x(n);
            for (int8_t& v : w) v = static_cast<int8_t>(ternary(rng));
            for (int8_t& v : x) v = static_cast<int8_t>(int8_value(rng));
            check_dot("random", w, x, dot_plain(w, x));
            if (failures > 0) return;  // one random failure is enough to debug
        }
    }
}

int main() {
    test_known_value();
    test_extremes();
    test_random();

    if (failures == 0) std::printf("dot tests passed\n");
    return failures == 0 ? 0 : 1;
}
