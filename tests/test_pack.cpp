#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>

#include "pack.h"

static int failures = 0;

// We avoid assert: Release builds (-DNDEBUG) strip it out.
static void check_byte(const char* name, uint8_t got, uint8_t expected) {
    if (got != expected) {
        std::printf("FAIL %s: 0x%02X, expected 0x%02X\n", name, got, expected);
        failures++;
    }
}

static void test_known_bytes() {
    int8_t w[kBlockWeights];
    uint8_t packed[kBlockBytes];

    // Computed by hand: byte 0 = [+1, -1, 0, +1] -> 10 01 00 10
    std::fill(w, w + kBlockWeights, int8_t{-1});
    w[0] = 1;
    w[32] = -1;
    w[64] = 0;
    w[96] = 1;
    pack_block(w, packed);
    check_byte("example", packed[0], 0x92);
    for (int i = 1; i < kBlockBytes; i++) check_byte("example, other bytes", packed[i], 0x00);

    // Layout: w33 must land in the second 2-bit field of byte 1.
    std::fill(w, w + kBlockWeights, int8_t{-1});
    w[33] = 1;
    pack_block(w, packed);
    for (int i = 0; i < kBlockBytes; i++) check_byte("w33", packed[i], i == 1 ? 0x08 : 0x00);

    // All weights equal: 0 -> 01010101, +1 -> 10101010
    std::fill(w, w + kBlockWeights, int8_t{0});
    pack_block(w, packed);
    for (int i = 0; i < kBlockBytes; i++) check_byte("all 0", packed[i], 0x55);

    std::fill(w, w + kBlockWeights, int8_t{1});
    pack_block(w, packed);
    for (int i = 0; i < kBlockBytes; i++) check_byte("all +1", packed[i], 0xAA);
}

// Packing and then unpacking must return the original weights.
static void test_round_trip() {
    std::mt19937 rng(42);  // fixed seed, so a failure can be reproduced
    std::uniform_int_distribution<int> ternary(-1, 1);

    for (int trial = 0; trial < 10000; trial++) {
        int8_t w[kBlockWeights];
        uint8_t packed[kBlockBytes];
        int8_t unpacked[kBlockWeights];

        for (int8_t& x : w) x = static_cast<int8_t>(ternary(rng));
        pack_block(w, packed);
        unpack_block(packed, unpacked);

        for (int j = 0; j < kBlockWeights; j++) {
            if (unpacked[j] != w[j]) {
                std::printf("FAIL round trip: trial %d, w[%d] = %d, expected %d\n",
                            trial, j, unpacked[j], w[j]);
                failures++;
                return;
            }
        }
    }
}

int main() {
    test_known_bytes();
    test_round_trip();

    if (failures == 0) std::printf("pack tests passed\n");
    return failures == 0 ? 0 : 1;
}
