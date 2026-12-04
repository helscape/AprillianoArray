# AprillianoArray

`AprillianoArray<T>` is a header-only C++17/C++20 contiguous, arena-backed Copy-on-Write (CoW) dynamic array designed for explicit value sharing across arbitrary indices.

Unlike persistent segment trees or rope-like tree structures that require $O(\log N)$ pointer chasing per access, `AprillianoArray<T>` stores 32-bit integer handles in a dense contiguous array (`idx`) pointing into an arena (`pool`) of reference-counted nodes. Reads execute in $O(1)$ time with two indexed loads, while aliasing any index to another executes in $O(1)$ regardless of spatial distance.

## Repository Contents

| File | Purpose |
| :--- | :--- |
| [`aprilliano_array.hpp`](aprilliano_array.hpp) | Header-only implementation of `AprillianoArray<T>` (the core data structure). |
| [`bench.cpp`](bench.cpp) | 14-scenario microbenchmark suite comparing `AprillianoArray<T>` against `std::vector<T>`. |
| [`cses1737_bench.cpp`](cses1737_bench.cpp) | Comparative benchmark on CSES 1737 (Range Queries and Copies) using Persistent Sqrt Decomposition (`std::vector<std::vector<Block>>` vs. `AprillianoArray<Block>`). |
| [`cses1737.cpp`](cses1737.cpp) | Clean, standalone submission file for CSES 1737 with `AprillianoArray` inlined (AC-tested on CSES). |

---

## How `AprillianoArray<T>` Works

### 1. Memory Layout and Handle Indirection

```
idx:   [  0  |  1  |  0  |  2  |  0  ]   (std::vector<uint32_t>, 4 bytes/slot)
          |     |     |     |     |
          v     v     |     v     |
pool:  [ Node 0 (ref=3) | Node 1 (ref=1) | Node 2 (ref=1) | Dead Slot (ref=0, next_free) ]
         (std::vector<Node>, contiguous arena with intrusive free list rooted at free_head)
```

Each logical slot `i` stores only a `uint32_t` index into `pool`. Multiple logical indices can point to the same `Node`, independent of whether those indices are adjacent or scattered across the array.

Each `Node` places an anonymous union at offset 0 followed by a 32-bit reference count:

```cpp
union {
    T val;
    uint32_t next_free;
};
uint32_t ref;
```

- **Implicit tag:** `ref > 0` means `val` is constructed and active; `ref == 0` means the slot is dead and `next_free` forms a node in an intrusive singly-linked free list rooted at `free_head`.
- **Triviality specialization (`NodeImpl<T, Trivial>`):** When `std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>`, `Node` is specialized with defaulted special member functions so `Node` remains `std::is_trivially_copyable_v`. This allows `std::vector<Node>` to grow and copy via `memcpy` rather than element-wise conditional dispatch. Non-trivial `T` uses an explicit Rule-of-Five dispatched on `ref`.
- **Memory overhead:** Each node adds `sizeof(Node) - sizeof(T)` bytes (4 bytes for `ref` plus any alignment tail padding required by `alignof(T)`), and each logical index adds 4 bytes in `idx`.

### 2. Sharing and Copy-on-Write Semantics

`AprillianoArray<T>` does **not** perform automatic value interning (no hash consing on `push_back` or `emplace_back`). Sharing is explicit:

- **Aliasing operations (`O(1)`):**
  - `AprillianoArray(n, init_val)` constructs `T` once (`ref = n`) and writes `n` identical 32-bit handles into `idx`.
  - `copy_slot(dst, src)` increments `pool[idx[src]].ref`, releases `idx[dst]`, and overwrites `idx[dst]`.
  - `push_back_ref(src)` appends `idx[src]` and increments its `ref`.
- **Copy-on-Write mutation (`modify(i, fn)`, `get_mut(i)`, `set(i, v)`):**
  - If `pool[idx[i]].ref == 1`, mutation runs in place with zero copies or allocations.
  - If `pool[idx[i]].ref > 1`, `modify` and `get_mut` allocate a detached node (`ref = 1`) via `alloc_ref` (reusing `free_head` if non-empty, otherwise appending to `pool`), decrement the old `ref`, rebind `idx[i]`, and mutate the detached value.
- **Pool compaction (`shrink_to_fit()`):** Dead slots (`ref == 0`) remain in `pool` for $O(1)$ reuse via `free_head` until `shrink_to_fit()` compacts `pool`, remaps `idx`, and releases excess vector capacity in $O(\lvert\text{pool}\rvert + N)$.

### 3. Complexity and Contracts

| Operation | Time Complexity | Notes |
| :--- | :--- | :--- |
| Fill ctor (`n`, `val`) | $O(N)$ handle writes, $O(1)$ `T` ctor | Requires $N \le$ `UINT32_MAX`. |
| `operator[](i)`, `share_count(i)` | $O(1)$ | Two array lookups (`pool[idx[i]]`). |
| `copy_slot`, `push_back_ref`, `pop_back` | $O(1)$ | `push_back_ref` is $O(1)$ amortized on `idx` growth. |
| `modify(i, fn)`, `get_mut(i)`, `set(i, v)` | $O(1)$ amortized (+ copy of `T` if `ref > 1`) | In-place when uniquely owned (`ref == 1`). |
| `push_back`, `emplace_back` | $O(1)$ amortized | Reuses `free_head` before growing `pool`. |
| `count(x)` | $O(\lvert\text{pool}\rvert)$ | Sums `n.ref` across matching live nodes; scans dead slots until compacted. |
| `shrink_to_fit()` | $O(\lvert\text{pool}\rvert + N)$ | Compacts dead slots and remaps `idx`. |
| **Space** | $O(N \cdot 4\text{B} + \lvert\text{pool}\rvert \cdot \text{sizeof(Node)})$ | `sizeof(Node)` includes `ref` and tail padding. |

**Type and usage contracts:**
- `T` must satisfy `std::is_nothrow_destructible_v<T>` and (`std::is_nothrow_move_constructible_v<T>` or `std::is_copy_constructible_v<T>`), enforced via `static_assert`.
- `modify(i, fn)` callbacks must not call mutating methods on the same container (pool reallocation invalidates `T&`).
- References returned by `operator[]` or `get_mut()` are invalidated by subsequent pool reallocation or `shrink_to_fit()`.

---

## Benchmarks

### Test Environment

- **Machine:** MacBook Air (Apple M3, 16 GB unified memory, `arm64`)
- **OS:** macOS 27.2.1 (Build 26B131)
- **Compiler:** Apple clang version 21.0.0 (`arm64-apple-darwin27.2.0`)
- **Timing & Allocation Instrumentation:**
  - `bench.cpp` runs 1 warmup iteration followed by 9 timed iterations (5 for ECS tests 11a/11b; 7 with untimed setup for `shrink_to_fit`) using `std::chrono::steady_clock`, reporting `median (min..max)` in milliseconds.
  - Both `bench.cpp` and `cses1737_bench.cpp` override global `operator new` / `operator delete` to measure exact heap bytes allocated inside each timed region (`Alloc` in `bench.cpp`, `Peak Heap` in `cses1737_bench.cpp`).

---

### 1. Microbenchmark Suite: `AprillianoArray<T>` vs. `std::vector<T>` (`bench.cpp`)

Compiled and executed with `g++ -O3 -march=native -std=c++20 -Wall -Wextra bench.cpp -o bench && ./bench`:

| Benchmark Scenario | `std::vector` med (min..max) ms | `AprillianoArray` med (min..max) ms | Speedup | Vec Alloc | Apr Alloc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Fill Ctor (`string` 512B, 200k) | 18.20 (7.13..20.17) | 0.01 (0.01..0.01) | **2679.71x** | 106250 KB | 781 KB |
| 2. Fill + 1% Mutate (`string` 512B) | 13.98 (7.00..17.87) | 0.08 (0.08..0.10) | **180.44x** | 106250 KB | 1918 KB |
| 3. 200k Slot Copy (`Payload256`) | 6.11 (5.97..6.72) | 0.33 (0.33..0.35) | **18.50x** | 0 KB | 0 KB |
| 4. Seq Read (256B, 16 unique) | 0.44 (0.44..0.46) | 0.04 (0.04..0.04) | **10.74x** | 0 KB | 0 KB |
| 5. `count(x)` (256B, 16 unique) | 1.02 (1.01..1.06) | 0.00 (0.00..0.00) | **24397.81x** | 0 KB | 0 KB |
| 6. Seq Read (`u64`, 100% unique) | 0.01 (0.01..0.01) | 0.04 (0.04..0.05) | 0.31x | 0 KB | 0 KB |
| 7. Rand Read (`u64`, 100% unique) | 0.11 (0.11..0.12) | 0.21 (0.21..0.22) | 0.52x | 0 KB | 0 KB |
| 8a. Push 200k `u64` (reserved) | 0.08 (0.08..0.08) | 0.50 (0.49..0.53) | 0.15x | 1562 KB | 3906 KB |
| 8b. Push 200k `u64` (unreserved) | 0.08 (0.07..0.09) | 0.55 (0.53..0.57) | 0.14x | 4095 KB | 10239 KB |
| 9. Fill + 100% Mutate (`Payload256`) | 1.99 (1.97..2.07) | 1.80 (1.73..1.86) | **1.11x** | 50000 KB | 52344 KB |
| 10. Hot `push_back_ref` (200k, 256B) | 1.12 (1.10..1.15) | 0.35 (0.35..0.35) | **3.22x** | 50000 KB | 797 KB |
| 11a. ECS Build (1M ent, 100k act) | 6.78 (6.75..7.00) | 0.93 (0.93..0.95) | **7.28x** | 250000 KB | 29688 KB |
| 11b. ECS Full Scan (1M x 256B) | 2.86 (2.85..3.06) | 0.92 (0.84..1.01) | **3.12x** | 0 KB | 0 KB |
| 12. Undo Snapshot (50k x 256B) | 0.32 (0.31..0.37) | 0.18 (0.18..0.20) | **1.76x** | 12500 KB | 0 KB |

Compaction and pool-scan results (200,000 `Payload256` entries, 99% popped leaving 2,000 live):
- **13. `shrink_to_fit` (200k -> 2k live):** `0.90 (0.89..1.00) ms` (isolated compaction)
- **14. `count(x)` pre-shrink (`pool=200k`):** `0.53 (0.50..0.64) ms`
- **14. `count(x)` post-shrink (`pool=2k`):** `0.00 (0.00..0.00) ms` (`168.4x` speedup)

#### Analysis of Results

1. **Where `AprillianoArray` dominates (Sections I & III):**
   - **Shared construction and sparse mutation (1, 2):** Constructing 200k 512-byte `std::string`s allocates 106,250 KB on the heap for `std::vector`, whereas `AprillianoArray` allocates 781 KB (one 512B string + 200k 4B handles) and runs `2679.71x` faster (`0.01 ms` vs `18.20 ms`). Mutating 1% of elements triggers only 2,000 CoW splits (`0.08 ms`, `1918 KB`).
   - **Cache-resident working set under duplication (4, 5, 11b):** When 200k logical elements of `Payload256` (50,000 KB unpacked) reference only 16 unique nodes (`4,224 B`), the value pool stays in L1 cache while `idx` streams at `4 B/elem` (`781 KB`). Sequential read speeds up `10.74x` (`0.04 ms` vs `0.44 ms`), and `count(x)` scans 16 nodes instead of 200k elements (`24397.81x`). Even at 10% unique density (1M entities, 100k unique 256B components in 11b), full scan improves `3.12x` (`0.92 ms` vs `2.86 ms`).
   - **Zero-allocation undo/snapshot in steady state (12):** Copying 50k handles via `push_back_ref`, mutating 100 slots, and rolling back with `pop_back` reuses `free_head` slots and reserved `idx` capacity (`0 KB` heap allocation after warmup), compared to `12500 KB` per snapshot for `std::vector`.
   - **Worst-case 100% divergence (9):** Even when every element of a 200k `Payload256` fill array is mutated (`ref` splits on all 200k indices), `AprillianoArray` slightly beats `std::vector` (`1.80 ms` vs `1.99 ms`) because `AprillianoArray` initializes 1 node + 200k 4-byte handles before splitting, whereas `std::vector` writes 50 MB twice (fill + overwrite).

2. **Where `std::vector` dominates (Section II, Unshared Small PODs):**
   - For 100% unique 8-byte `uint64_t` values, `AprillianoArray` incurs a 4-byte handle lookup plus a 16-byte `Node` (`8B` payload + `4B` ref + `4B` alignment padding = `20 B/element` vs `8 B/element`).
   - Sequential read drops to `0.31x` (`0.04 ms` vs `0.01 ms`), random read drops to `0.52x` (`0.21 ms` vs `0.11 ms`) due to two dependent cache misses instead of one, and unique `push_back` drops to `0.14x-0.15x` (`0.50-0.55 ms` vs `0.08 ms`) while allocating `2.5x` more memory (`3906 KB` vs `1562 KB` reserved).

*(Note: Running `bench.cpp` with `-O2 -std=c++20` produces the same structural behavior, with key results of `1843.08x` on Test 1, `212.32x` on Test 2, `20.09x` on Test 3, `0.31x` / `0.52x` / `0.15x` on Tests 6/7/8b, and `7.00x` / `3.02x` on Tests 11a/11b.)*

---

### 2. Application Benchmark: CSES 1737 (`cses1737_bench.cpp`)

[CSES 1737 (Range Queries and Copies)](https://cses.fi/problemset/task/1737) requires maintaining a dynamic list of arrays (initially 1 array of size $N \le 200{,}000$) across $Q \le 200{,}000$ online queries:
1. Point set `a[pos] = x` on array `k`
2. Range sum `[l, r]` on array `k`
3. Copy array `k` into a new array version

CSES enforces a **1000 ms** time limit and **512 MB** memory limit.

#### Formulation: Persistent Sqrt Decomposition

Both solvers partition the array into $K = \lceil N / B \rceil$ blocks (`struct Block<B>` holding `int64_t sum` and `std::array<int32_t, B> a`):
- **`SqrtVectorSolver<B>` (`std::vector<std::vector<Block<B>>>`):** Each version copy clones all $K$ blocks ($O(K \cdot B)$). Point updates modify in place ($O(1)$).
- **`SqrtAprillianoSolver<B>` (`AprillianoArray<Block<B>>`):** All versions are flattened into one `AprillianoArray<Block<B>>`. Version copy executes $K$ calls to `push_back_ref` ($O(K)$ 4-byte handle copies). Point updates call `blocks.modify`, cloning only the single touched block if shared ($O(B)$ worst case, $O(1)$ once detached). Range queries execute in $O(B + K)$ using `operator[]`.

Workload mix generated by `cses1737_bench.cpp`: 35% point updates, 40% range sums, 25% version copies (~25% of $Q$ versions created).

#### Results (`-O3 -march=native` and `-O2`)

**Phase 1: Head-to-Head (`N = 20,000`, `Q = 20,000`, `B = 144`, ~5,000 copies)**

| Solver | `-O3 -march=native` Time | `-O2` Time | Peak Heap | Checksum |
| :--- | ---: | ---: | ---: | :--- |
| `std::vector<std::vector<Block>>` | 47.79 ms | 45.75 ms | 389.82 MB | Match |
| `AprillianoArray<Block>` | **3.27 ms** | **4.27 ms** | **11.54 MB** | Match |
| **Relative Ratio** | **14.60x faster** | **10.72x faster** | **33.79x less RAM** | Verified |

**Phase 2: Full CSES 1737 Constraints (`N = 200,000`, `Q = 200,000`, `B = 448`, ~50,000 copies)**

| Solver | `-O3 -march=native` Time | `-O2` Time | Peak Heap | CSES Limit |
| :--- | ---: | ---: | ---: | :--- |
| `std::vector<std::vector<Block>>` | Omitted (~40.2 GB theoretical)<sup>*</sup> | Omitted | ~40.2 GB<sup>*</sup> | Exceeds 512 MB |
| `AprillianoArray<Block>` | **120.62 ms** | **125.65 ms** | **407.71 MB** | 1000 ms / 512 MB |

<sup>*</sup> *50,000 copies × 447 blocks × 1,800 B/block ≈ 40.23 GB.*

Note on `Peak Heap` in `cses1737_bench.cpp` vs. `cses1737.cpp`: `SqrtAprillianoSolver` in `cses1737_bench.cpp` executes online without pre-reserving `pool` or `idx`, so `std::vector` capacity doubling temporarily retains both old and new buffers during growth (`407.71 MB` peak). In [`cses1737.cpp`](cses1737.cpp), the clean submission pre-reads queries to reserve exact upper bounds `max_slots = (copies + 1) * K` and `max_unique = min(max_slots, K + updates)` up front, eliminating reallocation spikes.

#### CSES Judge Verification ([`cses1737.cpp`](cses1737.cpp))

- **Task:** Range Queries and Copies (CSES 1737)
- **Language:** C++ (C++20)
- **Verdict:** **ACCEPTED** (`7 / 7` tests, max test time `0.61 s` under the `1.00 s` limit)

| Test | #1 | #2 | #3 | #4 | #5 | #6 | #7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Verdict** | ACCEPTED | ACCEPTED | ACCEPTED | ACCEPTED | ACCEPTED | ACCEPTED | ACCEPTED |
| **Time** | 0.00 s | 0.49 s | 0.41 s | 0.00 s | 0.00 s | 0.61 s | 0.09 s |

---

## Build and Run

```bash
# Microbenchmark suite vs. std::vector (C++20)
g++ -O3 -march=native -std=c++20 -Wall -Wextra bench.cpp -o bench && ./bench

# CSES 1737 comparative benchmark (C++20)
g++ -O3 -march=native -std=c++20 -Wall -Wextra cses1737_bench.cpp -o cses1737_bench && ./cses1737_bench

# Standalone CSES 1737 AC solution (standard CP flags, C++20)
g++ -O2 -std=c++20 -Wall -Wextra cses1737.cpp -o cses1737
```
