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

// Packs w, runs both row kernels and compares them with the expected value.
static void check_dot(const char* name, const std::vector<int8_t>& w,
                      const std::vector<int8_t>& x, int32_t expected) {
    const int n = static_cast<int>(w.size());
    std::vector<uint8_t> packed(n / kBlockWeights * kBlockBytes);
    for (int b = 0; b < n / kBlockWeights; b++) {
        pack_block(&w[b * kBlockWeights], &packed[b * kBlockBytes]);
    }
    const int32_t sum_x = std::accumulate(x.begin(), x.end(), int32_t{0});

    const int32_t scalar = dot_scalar(packed.data(), x.data(), n, sum_x);
    if (scalar != expected) {
        std::printf("FAIL dot_scalar, %s (n=%d): %d, expected %d\n", name, n, scalar, expected);
        failures++;
    }
    const int32_t avx2 = dot_avx2(packed.data(), x.data(), n, sum_x);
    if (avx2 != expected) {
        std::printf("FAIL dot_avx2, %s (n=%d): %d, expected %d\n", name, n, avx2, expected);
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
    for (int n : {1024, 16384}) {  // 16384: the longest row used in the benchmark
        for (int wv : {-1, 1}) {
            for (int xv : {-127, 127}) {
                std::vector<int8_t> w(n, static_cast<int8_t>(wv)), x(n, static_cast<int8_t>(xv));
                check_dot("extremes", w, x, wv * xv * n);
            }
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

// One block: the eight lanes of dot_block_avx2 must add up to the dot_scalar result.
// They do not include the sum_x correction, so dot_scalar is called with sum_x = 0.
static void check_block(const char* name, const int8_t* w, const int8_t* x) {
    uint8_t packed[kBlockBytes];
    pack_block(w, packed);

    const int32_t expected = dot_scalar(packed, x, kBlockWeights, 0);
    int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), dot_block_avx2(packed, x));
    const int32_t got = std::accumulate(lanes, lanes + 8, int32_t{0});
    if (got != expected) {
        std::printf("FAIL avx2 block, %s: %d, expected %d\n", name, got, expected);
        failures++;
    }
}

static void test_block_avx2() {
    int8_t w[kBlockWeights], x[kBlockWeights];

    for (int wv : {-1, 1}) {
        for (int xv : {-127, 127}) {
            std::fill(w, w + kBlockWeights, static_cast<int8_t>(wv));
            std::fill(x, x + kBlockWeights, static_cast<int8_t>(xv));
            check_block("extremes", w, x);
        }
    }

    std::mt19937 rng(43);  // fixed seed, so a failure can be reproduced
    std::uniform_int_distribution<int> ternary(-1, 1);
    std::uniform_int_distribution<int> int8_value(-127, 127);
    for (int trial = 0; trial < 10000; trial++) {
        for (int8_t& v : w) v = static_cast<int8_t>(ternary(rng));
        for (int8_t& v : x) v = static_cast<int8_t>(int8_value(rng));
        check_block("random", w, x);
        if (failures > 0) return;  // one random failure is enough to debug
    }
}

int main() {
    test_known_value();
    test_extremes();
    test_random();
    test_block_avx2();

    if (failures == 0) std::printf("dot tests passed\n");
    return failures == 0 ? 0 : 1;
}
