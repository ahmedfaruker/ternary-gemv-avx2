#pragma once

#include <cstdint>
#include <immintrin.h>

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

// Sum of code * x over one 128-weight block, as eight 32-bit partial sums.
// The caller adds up the eight lanes and subtracts sum_x.
inline __m256i dot_block_avx2(const uint8_t* block, const int8_t* x) {
    const __m256i mask = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);

    const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block));

    // Extract the four 2-bit fields of every byte. AVX2 has no 8-bit shift, so we
    // shift 16-bit lanes; the mask removes bits that leak in from the next byte.
    __m256i code0 = _mm256_and_si256(packed, mask);
    __m256i code1 = _mm256_and_si256(_mm256_srli_epi16(packed, 2), mask);
    __m256i code2 = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
    __m256i code3 = _mm256_and_si256(_mm256_srli_epi16(packed, 6), mask);

    // Load the x values that belong to each field.
    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + kBlockBytes));
    __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + kBlockBytes * 2));
    __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + kBlockBytes * 3));

    // Multiply and add up as 16-bit values. A lane holds 8 products of at most
    // 2 * 127 = 254, so it stays within +-2032 and cannot overflow.
    __m256i sum16 = _mm256_maddubs_epi16(code0, x0);
    sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(code1, x1));
    sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(code2, x2));
    sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(code3, x3));

    // Widen to eight 32-bit sums.
    return _mm256_madd_epi16(sum16, ones);
}

// AVX2 version of dot_scalar. Same arguments, same result.
inline int32_t dot_avx2(const uint8_t* packed, const int8_t* x, int n, int32_t sum_x) {
    // Eight running 32-bit sums, kept in a register for the whole row.
    __m256i total = _mm256_setzero_si256();
    for (int b = 0; b < n / kBlockWeights; b++) {
        const __m256i block_sum = dot_block_avx2(packed + b * kBlockBytes, x + b * kBlockWeights);
        total = _mm256_add_epi32(total, block_sum);
    }

    // Add up the eight sums once, at the end of the row.
    int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), total);
    int32_t sum = 0;
    for (int32_t v : lanes) sum += v;

    return sum - sum_x;
}
