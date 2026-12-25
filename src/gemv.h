#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "dot.h"

// Converts x to int8 values in [-127, 127]. Returns scale_x, so x[j] ~ q[j] * scale_x.
inline float quantize_x(const float* x, int n, int8_t* q) {
    float max_abs = 0.0f;
    for (int j = 0; j < n; j++) max_abs = std::max(max_abs, std::fabs(x[j]));

    // All zeros: any scale works, and this avoids dividing by zero.
    if (max_abs == 0.0f) {
        std::fill(q, q + n, int8_t{0});
        return 1.0f;
    }

    const float scale_x = max_abs / 127.0f;  // the largest |x| maps to 127
    for (int j = 0; j < n; j++) {
        q[j] = static_cast<int8_t>(std::lround(x[j] / scale_x));
    }
    return scale_x;
}

// y = W * x for a packed ternary matrix. cols must be a multiple of 128.
// Row r of W is scale_w[r] * (-1, 0, +1 weights).
inline void gemv(const uint8_t* packed, const float* scale_w, int rows, int cols,
                 const float* x, float* y) {
    std::vector<int8_t> q(cols);
    const float scale_x = quantize_x(x, cols, q.data());

    // Same for every row, so compute it once.
    int32_t sum_x = 0;
    for (int j = 0; j < cols; j++) sum_x += q[j];

    const int row_bytes = kBlockBytes * (cols / kBlockWeights);  // packed size of one row
    for (int r = 0; r < rows; r++) {
        const int32_t dot = dot_avx2(packed + r * row_bytes, q.data(), cols, sum_x);
        // dot is in units of q; scale it back to the units of W and x.
        y[r] = dot * scale_w[r] * scale_x;
    }
}
