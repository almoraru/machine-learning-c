# ☠️ Neural-C: The Caveman's Learning Framework

> "Libraries? Where we're going, we don't need libraries." - *Captain Espadara*

**Neural-C** is a raw, bare-metal Machine Learning framework written in strict **ISO C99**. While the rest of the world is drowning in Python dependencies and 4GB Conda environments, this project fits in a single source file, compiles with zero warnings under GCC and Clang, and rips through `100,042` epochs in **~8.1 ms** with `-O3 -march=native` (~30.6 ms with portable `-O3`).

**Current Status:**

  * **Neurons:** 64 Hidden Units (Overkill mode, configurable via `HIDDEN_NEURONS`).
  * **Iterations:** `100,042` training epochs (*The Pirate's number*) in **8.14 ms** (GCC `-std=c99 -O3 -march=native -ffp-contract=fast`, Ryzen 9 9950X3D).
  * **External Dependencies:** `0` (pure ISO C99 standard library + `-lm`).
  * **Memory Leaks:** `0` bytes (verified under ASan, UBSan, and strict LSan).

## ⚓ Features

  * **Zero External Dependencies:** No Python, no NumPy, no PyTorch, no BLAS. Just the ISO C99 standard library (`assert.h`, `math.h`, `stdbool.h`, `stdint.h`, `stdio.h`, `stdlib.h`, `string.h`) and `-lm` (for `sqrtf` during initialization).
  * **Hand-Rolled Flat Matrix Engine:** 2D matrices (`Mat` and read-only `MatView`) are flattened into row-major 1D memory (`i * m.cols + j`) with bounds-checked `mat_at()` accessors and `restrict` pointers for cache-friendly auto-vectorization.
  * **High-Precision Auto-Vectorizing Sigmoid:** `fast_sigmoid()` evaluates `1 / (1 + 2^(-x * log2(e)))` in pure branchless C99 with `< 1 ULP of 1.0` (`< FLT_EPSILON`) absolute accuracy (verified max abs error `1.012e-7` on `[-100, 100]`), auto-vectorizing cleanly to SSE2, AVX2, and AVX-512 without `-ffast-math` or scalar `libm` stalls.
  * **Fused Batched Forward & Backpropagation:** Computes the Chain Rule from scratch over the full 4-sample batch (`4x2 -> 4x64 -> 4x1`), fusing matmul + bias + sigmoid forward and accumulating batch-averaged MSE gradients in registers for an in-place SGD update.
  * **Xavier/Glorot Init & True MSE Tracking:** Initializes weights with Xavier/Glorot uniform bounds ($\pm\sqrt{6 / (\text{fan}_{\text{in}} + \text{fan}_{\text{out}})}$) and zero biases, averages gradients by `1 / BATCH_SIZE`, and reports true 4-sample Mean Squared Error throughout training.
  * **Battle-Tested Memory Safety:** Single 64-byte-aligned arena (`xor_alloc()` / `xor_free()`) with overflow-checked size arithmetic (`safe_mul_size`, `safe_add_size`, `safe_align_up`), runtime `NULL` checks (`EXIT_FAILURE`), and `<assert.h>` dimension, bounds, and non-aliasing assertions. Zero warnings (`-Werror`, `gcc -fanalyzer`) and zero errors or leaks under ASan, UBSan, and strict LSan.
  * **Pirate Certified:** ASCII skull header included.

## 🔧 Under the Hood: Why is it so fast?

Most "beginner" neural networks use **Finite Difference** to learn. They wiggle one weight, run the whole network to check the error, and wiggle it back. If your network has $N$ trainable weights/parameters, Finite Difference must run $O(N)$ forward passes of $O(N)$ work each—$O(N^2)$ per training step.

**Neural-C uses Backpropagation.**

Instead of guessing, we use Calculus. By applying the **Chain Rule**, we compute the exact gradient for *every single weight* in the network in a single forward and backward pass:

1.  **Forward Pass:** Data flows input $\to$ output across the full batch.
2.  **Backward Pass:** Error flows output $\to$ input, computing batch-averaged MSE gradients.
3.  **Update:** All weights and biases step simultaneously in registers.

In terms of weight/parameter count $N$, this cuts per-step complexity from $O(N^2)$ to $O(N)$.

### Level 4 Bare-Metal Optimizations

Algorithmic $O(N)$ gets the ship out of harbor; bare-metal C99 puts wind in every sail. Profiling the original baseline revealed ~26 million scalar `libm` `expf()` calls per run alongside unbatched memory traffic. Here is what powers the current `xor_32.c`:

  * **Branchless SIMD-Friendly `fast_sigmoid()`:** Standard `expf()` under plain `-O3` blocks auto-vectorization because of `-fmath-errno`. `fast_sigmoid()` replaces it with range-reduced $\sigma(x) = 1 / (1 + 2^{-x \log_2 e})$, using branchless integer-domain clamping (`|y| <= 126.0f`, eliminating overflow, underflow, and subnormals) and a degree-5 Chebyshev/minimax polynomial on `[-0.5, 0.5]` evaluated via Estrin's scheme. It stays within `< 1 ULP of 1.0` (`< FLT_EPSILON`, verified `max_abs_err = 1.012e-7` vs `double` sigmoid over 2M points in `[-100, 100]`, `sig(0) = 0.50000000`, `sig(+inf) = 1.0`, `sig(-inf) = 1.175e-38`) while auto-vectorizing to 4-wide SSE2 under `-O3` and 16-wide AVX-512 + FMA under `-O3 -march=native`.
  * **Full-Batch Fused Forward Pass (`mat_dot_bias_sig`):** Running all 4 XOR samples together (`4x2 -> 4x64 -> 4x1`) loads `w1` and `b1` once per epoch instead of 4 times and fuses matmul + bias + sigmoid into one cache pass—with specialized `K == 2` hidden-layer unrolling, 16-lane SIMD dot-product accumulators for `N == 1`, and cache-friendly `i-k-j` general matmul.
  * **Fused Backprop + In-Place SGD (`backprop_and_update`):** Accumulates batch gradients in registers per hidden neuron—eliminating dedicated gradient buffers, `memset` clears, and memory round-trips—and pre-folds `rate * (2.0f / BATCH_SIZE)` into the 4 output deltas `sd2[s]`, cutting 256 scalar multiplies every epoch.
  * **Single 64-Byte-Aligned Arena (`xor_alloc` / `xor_free`):** Packs `w1`, `b1`, `w2`, `b2`, `a1`, and `a2` into a single 64-byte-aligned contiguous block (**2,176 bytes active**), fitting completely inside L1D cache and aligning every matrix for AVX2 / AVX-512 loads. `Xor *` is passed by pointer everywhere, avoiding struct copies.

## ⚡ Benchmarks

Independently verified via interleaved A/B benchmarking against the original `HEAD` baseline (`100,042` epochs, `HIDDEN_NEURONS=64`, `RNG_SEED=69`):

  * **Hardware & Harness:** AMD Ryzen 9 9950X3D, pinned to CPU 0 (`taskset -c 0`), `powersave` governor, 5 warmups + 15 interleaved runs per configuration, `stdout` redirected to `/dev/null`.
  * **Compilers:** GCC `16.2.1` and Clang `23.1.7`.

| Compiler & Flags | Baseline (Median) | Optimized (Median) | Speedup (Median / Mean) |
| :--- | ---: | ---: | ---: |
| `gcc -Wall -Wextra -Wpedantic -O3` | 96.35 ms | 30.63 ms | **3.15x** (3.12x) |
| `gcc -Wall -Wextra -Wpedantic -O3 -march=native` | 84.59 ms | 8.25 ms | **10.25x** (9.80x) |
| `gcc -std=c99 -Wall -Wextra -Wpedantic -O3 -march=native` | 83.37 ms | 9.91 ms | **8.41x** (8.29x) |
| `gcc -std=c99 -Wall -Wextra -Wpedantic -O3 -march=native -ffp-contract=fast` | 83.86 ms | 8.14 ms | **10.31x** (10.28x) |
| `clang -Wall -Wextra -Wpedantic -O3` | 91.55 ms | 29.53 ms | **3.10x** (2.97x) |
| `clang -Wall -Wextra -Wpedantic -O3 -march=native` | 109.32 ms | 8.71 ms | **12.56x** (11.85x) |

> **FMA Note for GCC `-std=c99`:** Strict `-std=c99` disables GCC's default floating-point contraction (`-ffp-contract=off`), preventing hardware FMA instructions. Adding `-ffp-contract=fast` restores FMA3/AVX-512 `vfmadd`s and recovers full native throughput (`8.14 ms`).

### Verified Accuracy & Safety

  * **XOR Predictions (`RNG_SEED=69`, `100,042` epochs):**
    * Portable `-O3`: `0^0 = 0.001213`, `0^1 = 0.998255`, `1^0 = 0.998284`, `1^1 = 0.002401` (**Final MSE: `0.00000331`**).
    * Native `-O3 -march=native`: `0^0 = 0.001213`, `0^1 = 0.998251`, `1^0 = 0.998286`, `1^1 = 0.002404` (**Final MSE: `0.00000331`**).
  * **Multi-Seed Stability:** `25/25` seeds (`0..24`) converged cleanly (`max Final MSE: 0.00000388`).
  * **Static Analysis & Sanitizers:** `0` warnings across `-std=c99/c11/c17/c23` with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wmissing-prototypes -Wstrict-prototypes -Wdouble-promotion -Wcast-qual -Werror`, `-DNDEBUG`, and `gcc -fanalyzer`. `0` errors and `0` memory leaks under ASan + UBSan + strict LSan (`LSAN_OPTIONS=use_registers=0:use_stacks=0`), eliminating all 11 leaked allocations (`2,324 B`) from the original baseline.

## 🏴‍☠️ The Architecture

The model lives in `xor_32.c`—a legacy filename from an earlier 32-neuron voyage—and defaults to **`HIDDEN_NEURONS 64`** (easily changed via `#define HIDDEN_NEURONS`). It is a Multi-Layer Perceptron (MLP) trained in full batches of `BATCH_SIZE = 4` samples:

```text
[Input Layer]         [Hidden Layer]         [Output Layer]
 (4 x 2 batch)   -->  (4 x 64, Sigmoid)  -->  (4 x 1, Sigmoid)
    x1, x2             "The Black Box"            Result
```

### The Matrix Engine

We store 2D matrices in flat row-major 1D arrays indexed by `i * m.cols + j` (no pointer-to-pointer indirection and no extra `stride` field). Mutable buffers use `Mat`, read-only inputs use `MatView`, and element lookups go through the bounds-checked inline helper `mat_at()`:

```c
typedef struct {
    size_t rows;
    size_t cols;
    float *es;
} Mat;

typedef struct {
    size_t rows;
    size_t cols;
    const float *es;
} MatView;

static inline float *mat_at(Mat m, size_t i, size_t j) {
    assert(m.es != NULL);
    assert(i < m.rows && j < m.cols);
    return &m.es[i * m.cols + j];
}
```

All parameter matrices (`w1`, `b1`, `w2`, `b2`) and batched activation caches (`a1`, `a2`) are carved from a single 64-byte-aligned arena inside `Xor`, allocated in `xor_alloc()` and released cleanly in `xor_free()`.

## ⚔️ Usage

Compile it like a pirate—strict C99 and full optimization flags.

### Portable ISO C99 Build

```bash
gcc -std=c99 -Wall -Wextra -Wpedantic -O3 xor_32.c -o neural_c -lm
./neural_c
```

### Full Broadside (Native SIMD: AVX2 / AVX-512 + FMA)

```bash
gcc -std=c99 -Wall -Wextra -Wpedantic -O3 -march=native -ffp-contract=fast xor_32.c -o neural_c -lm
./neural_c
```

*(Clang compiles cleanly with `clang -std=c99 -Wall -Wextra -Wpedantic -O3 -march=native xor_32.c -o neural_c -lm`.)*

### Sanitizer Inspection (ASan + UBSan + Strict LSan)

```bash
gcc -std=c99 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -g -O1 xor_32.c -o neural_c_san -lm
LSAN_OPTIONS=use_registers=0:use_stacks=0 ./neural_c_san
```

### Verified Output (`-O3`)

```text
--- Results (The 64 Neurons have spoken) ---
0 ^ 0 = 0.001213
0 ^ 1 = 0.998255
1 ^ 0 = 0.998284
1 ^ 1 = 0.002401
Final MSE: 0.00000331
```

## 📜 The Evolution

This project documents the journey from "Caveman's" logic to bare-metal performance:

1.  **Level 1: The Guesser.** Randomly wiggling weights (Finite Difference).
2.  **Level 2: The Architect.** Building a generic flat 1D Matrix engine.
3.  **Level 3: The Mathematician.** Implementing Backpropagation with the Chain Rule.
4.  **Level 4: The Quartermaster.** Single 64-byte-aligned leak-free arena, strict ISO C99 + sanitizer hardening, full-batch fused forward/backward passes, register-accumulated gradients, and branchless `< 1 ULP of 1.0` (`~1e-7` max abs error) auto-vectorizing Sigmoid (**3.1x** portable / **10.3x–12.6x** native speedup).

## 🗺️ Uncharted Waters: Optional Tradeoffs

`xor_32.c` deliberately preserves the original 64-neuron, `100,042`-epoch, Sigmoid + MSE setup. If you want to tinker further, these tradeoff experiments were prototyped during optimization (measured separately from the verified table above):

  * **Early Stopping:** The network crosses `MSE < 1e-3` by epoch `1,005` (~100x fewer epochs), `< 1e-4` by epoch `4,941` (~20x fewer, ~0.4 ms), and `< 1e-5` by epoch `36,271`.
  * **Binary Cross-Entropy (BCE) Loss:** Cancels the output `y * (1 - y)` sigmoid saturation term, reaching `MSE < 1e-5` in `2,140` epochs (~17x faster convergence) and `MSE = 8.6e-10` at `100,042` epochs with the same per-epoch cost.
  * **ReLU Hidden Layer (He Init) + Sigmoid Output:** ~1.5x faster per epoch (skips hidden exponentials/divisions), hitting `MSE < 1e-3` in `688` epochs (`Final MSE: 2.95e-6`), at the tradeoff of non-smooth hidden units and potential dying-ReLU risk on tiny nets.
  * **Fast Rational Sigmoid (`0.5 * (1 + x / (1 + |x|))`):** ~1.5x faster per epoch, but heavy tails stall convergence (`MSE = 3.92e-4`, never reaching `1e-4`)—proving the `< 1 ULP of 1.0` (`~1e-7` max abs error) polynomial Sigmoid earns its keep.
  * **`-ffast-math`:** Adds negligible speedup over strict `-O3 -march=native` (with `-ffp-contract=fast` on GCC `-std=c99`) because `fast_sigmoid()` already auto-vectorizes cleanly under strict IEEE 754 rules.

## ⚠️ Warning

May contain traces of pointer arithmetic, 64-byte alignment bit-masks, and manual arena management. The bilge pumps are welded tight (`xor_free()` keeps the hull bone-dry under ASan/LSan/UBSan), but if ye rip out the arena and forget to `free()`, the ship still sinks.

-----

*By espadara [espadara@pirate.capn.gg](mailto:amoraru.dev@gmail.com)*

-----
