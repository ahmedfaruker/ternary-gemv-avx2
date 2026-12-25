#pragma once

#include <cstdint>

constexpr int kBlockWeights = 128;  // number of weights in one block
constexpr int kBlockBytes = 32;     // packed size: 128 * 2 bits = 256 bits

// Packs 128 weights (-1, 0, +1) into 32 bytes.
// Encoding: -1 -> 0, 0 -> 1, +1 -> 2
// byte i:  bits 0-1 = w[i], bits 2-3 = w[i+32], bits 4-5 = w[i+64], bits 6-7 = w[i+96]
inline void pack_block(const int8_t* w, uint8_t* out) {
    for (int i = 0; i < kBlockBytes; i++) {
        uint8_t byte = 0;
        for (int k = 0; k < 4; k++) {
            uint8_t code = static_cast<uint8_t>(w[i + 32 * k] + 1);
            byte |= static_cast<uint8_t>(code << (2 * k));
        }
        out[i] = byte;
    }
}

// Unpacks 32 bytes back into 128 weights. Inverse of pack_block.
inline void unpack_block(const uint8_t* in, int8_t* w) {
    for (int i = 0; i < kBlockBytes; i++) {
        for (int k = 0; k < 4; k++) {
            // Shift the wanted 2-bit field to the bottom, then mask off the rest.
            uint8_t code = (in[i] >> (2 * k)) & 3;
            // Undo the +1 offset: 0, 1, 2 -> -1, 0, +1
            w[i + 32 * k] = static_cast<int8_t>(code - 1);
        }
    }
}
