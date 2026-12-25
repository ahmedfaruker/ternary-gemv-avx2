#pragma once

#include <cstdint>

#include "pack.h"

// Dot product of one packed row with x. n must be a multiple of 128.
// sum_x is the sum of all n values in x; the caller computes it once for all rows.
inline int32_t dot_scalar(const uint8_t* packed, const int8_t* x, int n, int32_t sum_x) {
    int32_t sum = 0;
    for (int b = 0; b < n / kBlockWeights; b++) {
        const uint8_t* block = packed + b * kBlockBytes;  // this block's 32 bytes
        const int8_t* xb = x + b * kBlockWeights;         // this block's 128 x values

        for (int i = 0; i < kBlockBytes; i++) {
            for (int k = 0; k < 4; k++) {
                // Field k of byte i holds the code (0, 1, 2) of weight i + 32 * k.
                int code = (block[i] >> (2 * k)) & 3;
                sum += code * xb[i + 32 * k];
            }
        }
    }
    // Codes are w + 1, so the loop computed w.x + sum_x. Remove the extra part.
    return sum - sum_x;
}
