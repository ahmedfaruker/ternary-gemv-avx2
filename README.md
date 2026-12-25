# ternary-gemv-avx2

A matrix-vector product (GEMV) for ternary matrices, written in C++ with AVX2 intrinsics. Every weight is -1, 0 or +1 and takes 2 bits, 16 times less than a 32-bit float. The input vector is quantized to int8.

On an i7-11800H with one thread, the kernel processes about 79 billion weights per second when the matrix fits in cache and 54 billion when it does not. That is 1.2-1.3x (cache) and at most 1.1x (RAM) the speed of llama.cpp's kernel for its ternary format, TQ2_0. The inner loops are nearly the same; the difference comes from [a trade-off in how values are scaled](#why-it-is-faster-than-tq2_0).

This is a small learning project, not a library: one instruction set, one thread, and rows whose length is a multiple of 128.

## Results

Billions of weights per second (Gweights/s), higher is better:

| Kernel | Bits per weight | In cache (1024 × 1024) | In RAM (32768 × 16384) |
|---|---|---|---|
| `dot_scalar` | 2 | 12.5 | 11.6 |
| **`dot_avx2`** | **2** | **78.8** | **54.1** |
| llama.cpp TQ2_0, AVX2 build | 2.06 | 59.9 | 49.4 |
| llama.cpp TQ2_0, native build | 2.06 | 64.3 | 49.2 |
| llama.cpp Q4_0, AVX2 build | 4.5 | 20.6 | 17.4 |
| llama.cpp Q4_0, native build | 4.5 | 23.3 | 19.6 |

Setup: Intel Core i7-11800H, 32 GB DDR4-3200 (2 × 16 GB), Windows 11, GCC 16.2 (MSYS2 UCRT64), llama.cpp commit `26d4e03`. Each number is the median of 5 runs of `bench_llama`. Single runs vary by about 10% because the CPU clock changes, so compare kernels within one run.

How to read the table:

- **`dot_scalar` is not really scalar.** GCC vectorizes the plain C++ loop at `-O3 -mavx2`. With auto-vectorization turned off it drops to about 2.8 Gweights/s.
- **The llama.cpp native build** (`GGML_NATIVE=ON`) can also use AVX-512. `dot_avx2` uses only AVX2 in every row.
- **Q4_0 is not a ternary format.** It stores 16 levels per weight, so it is more general and has more data to read. It is here as a familiar reference point.
- **The lead in RAM is small.** On the same machine in a Linux VM (GCC 11.4, AVX2 build), it was only 1-3%, while the lead in cache stayed at about 1.3x.
- **Only the row kernels (`vec_dot`) are compared.** llama.cpp also has code paths that process several rows at once, which are not measured here.
- **The full `gemv` is slower than `dot_avx2`,** because it also converts `x` to int8. In the same VM, `bench` showed it about 25% slower for 1024 × 1024 and about 4% slower for 32768 × 16384. The conversion is done once, so more rows make it matter less.

### Why it is faster than TQ2_0

Both kernels use the same 2-bit encoding, the same layout and the same multiply instructions. They differ in what happens around that loop:

| | `dot_avx2` | TQ2_0 |
|---|---|---|
| Offset correction | once per row | every 256 weights |
| Scaling | once per row | every 256 weights |

Adding the per-256 work to `dot_avx2` as an experiment brought it down from about 79 to 55 Gweights/s in cache, which accounts for the whole difference.

TQ2_0 gets accuracy in return. Here, one scale covers all of `x`, so a single very large value makes every other value round more coarsely. In TQ2_0 it affects only its own block of 256.

## How it works

### Packing

Weights are stored as `w + 1`, so -1, 0, +1 become the codes 0, 1, 2. A block of 128 weights fills 32 bytes, exactly one AVX2 register. The four weights in a byte are 32 positions apart:

```
          bits 0-1   bits 2-3   bits 4-5   bits 6-7
byte 0:   w0         w32        w64        w96
byte 1:   w1         w33        w65        w97
...
byte 31:  w31        w63        w95        w127
```

With this layout, one shift and one mask give 32 consecutive weights, already in the same order as `x`.

### Row product

For each block of 128 weights:

1. Extract the four groups of 32 codes with a shift and a mask.
2. Multiply each group by 32 values of `x` and add neighboring pairs into 16-bit sums (`_mm256_maddubs_epi16`).
3. Add the four groups together. The sums stay within ±2032, so 16 bits are enough.
4. Widen to eight 32-bit sums (`_mm256_madd_epi16`) and add them to the running total of the row.

The codes are one larger than the weights, so the total is too large by exactly the sum of `x`:

```
sum(code * x) = sum((w + 1) * x) = sum(w * x) + sum(x)
```

`sum(x)` is the same for every row. It is computed once and subtracted at the end of each row.

### Full product

`gemv` quantizes `x` to int8 with `scale_x = max|x| / 127`, then computes for every row:

```
y[r] = dot_avx2(row r, q) * scale_w[r] * scale_x
```

The integer part is exact. The only approximation is rounding `x`: each value is off by at most `scale_x / 2`.

## Build and run

You need an x86-64 CPU with AVX2, GCC, CMake 3.20 or newer, and Ninja. Tested on Windows (GCC 16.2 from MSYS2) and in an Ubuntu 22.04 VM (GCC 11.4).

```
git clone https://github.com/ahmedfaruker/ternary-gemv-avx2
cd ternary-gemv-avx2
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
```

Then, from the `build` folder:

- `main` checks that the CPU supports AVX2.
- `bench` measures `dot_scalar`, `dot_avx2` and the full `gemv`. It needs no other project.

### Comparison with llama.cpp

Clone and build llama.cpp next to this repository, then point CMake to it:

```
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
cmake -S ../llama.cpp -B ../llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF
cmake --build ../llama.cpp/build --target ggml

cmake -S . -B build -G Ninja -DLLAMA_CPP_DIR=../llama.cpp
cmake --build build
```

This adds `bench_llama` to the `build` folder. For the native rows of the table, build llama.cpp into a second folder with `-DGGML_NATIVE=ON` and select it with `-DLLAMA_CPP_BUILD=<folder name>`.

`bench_llama` times the kernels in short alternating slices. Measuring them one after another favors whichever runs first, because the CPU starts at a higher clock speed.

## Using the kernel

The code is header-only. Include `gemv.h` and compile with `-mavx2`:

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>

#include "gemv.h"
#include "pack.h"

int main() {
    const int rows = 2, cols = 128;                 // cols must be a multiple of 128
    std::vector<int8_t> weights(rows * cols, 1);    // -1, 0 or +1, row by row
    std::vector<float> scale_w = {0.5f, 2.0f};      // one scale per row
    std::vector<float> x(cols, 1.0f), y(rows);

    std::vector<uint8_t> packed(rows * cols / 4);
    for (int b = 0; b < rows * cols / kBlockWeights; b++) {
        pack_block(&weights[b * kBlockWeights], &packed[b * kBlockBytes]);
    }

    gemv(packed.data(), scale_w.data(), rows, cols, x.data(), y.data());
    std::printf("%g %g\n", y[0], y[1]);             // 64 256
}
```

## Files

| File | Contents |
|---|---|
| `src/pack.h` | Packing and unpacking of 128-weight blocks |
| `src/dot.h` | Row products: `dot_scalar` and `dot_avx2` |
| `src/gemv.h` | Quantization of `x` and the full matrix-vector product |
| `src/bench.cpp` | Benchmark of our two kernels and `gemv` |
| `src/bench_llama.cpp` | Comparison with llama.cpp |
| `tests/` | Tests against hand-computed values, plain dot products and extreme inputs |

## References

- [bitnet.cpp paper](https://arxiv.org/html/2410.16144v2), section on I2_S: the 2-bit ternary kernel this one is based on
- [llama.cpp PR #8151](https://github.com/ggml-org/llama.cpp/pull/8151), which added TQ1_0 and TQ2_0
- [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)

## License

[MIT](LICENSE)
