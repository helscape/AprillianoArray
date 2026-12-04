// Benchmark: CSES 1737 (Range Queries and Copies) via Persistent Sqrt Decomposition
// Compares std::vector<std::vector<Block>> vs. AprillianoArray<Block>
// Build: g++ -O3 -march=native -std=c++20 -Wall -Wextra cses1737_bench.cpp -o cses1737_bench && ./cses1737_bench

#include "aprilliano_array.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <new>
#include <random>
#include <vector>

// Global heap instrumentation (tracks live and peak allocated bytes per run).
static size_t g_live_bytes = 0;
static size_t g_peak_bytes = 0;

struct AllocHeader {
    size_t sz;
    size_t pad; // preserves 16-byte alignment (max_align_t on ARM64/x86-64)
};

void* operator new(size_t sz) {
    auto* hdr = static_cast<AllocHeader*>(std::malloc(sz + sizeof(AllocHeader)));
    if (!hdr) throw std::bad_alloc();
    hdr->sz = sz;
    g_live_bytes += sz;
    if (g_live_bytes > g_peak_bytes) g_peak_bytes = g_live_bytes;
    return hdr + 1;
}

void operator delete(void* p) noexcept {
    if (!p) return;
    auto* hdr = static_cast<AllocHeader*>(p) - 1;
    g_live_bytes -= hdr->sz;
    std::free(hdr);
}

void operator delete(void* p, size_t) noexcept { operator delete(p); }

static void reset_mem_stats() {
    g_live_bytes = 0;
    g_peak_bytes = 0;
}

struct Query {
    int type; // 1: set(k, a, x), 2: sum(k, a, b), 3: copy(k)
    size_t k;
    size_t a;
    size_t b; // value x for type 1; right bound r for type 2
};

template <size_t B>
struct Block {
    int64_t sum = 0;
    std::array<int32_t, B> a{};
};

// Fair baseline: per-version std::vector<Block> avoids reallocating historical versions.
template <size_t B>
struct SqrtVectorSolver {
    size_t n, K;
    std::vector<std::vector<Block<B>>> versions;

    explicit SqrtVectorSolver(const std::vector<int32_t>& init)
        : n(init.size()), K((n + B - 1) / B) {
        std::vector<Block<B>> v0(K);
        for (size_t i = 0; i < n; ++i) {
            v0[i / B].a[i % B] = init[i];
            v0[i / B].sum += init[i];
        }
        versions.push_back(std::move(v0));
    }

    void set_val(size_t k, size_t pos, int32_t x) {
        Block<B>& blk = versions[k][pos / B];
        size_t off = pos % B;
        blk.sum += static_cast<int64_t>(x) - blk.a[off];
        blk.a[off] = x;
    }

    int64_t range_sum(size_t k, size_t l, size_t r) const {
        const auto& ver = versions[k];
        size_t bl = l / B, br = r / B;
        int64_t res = 0;
        if (bl == br) {
            const auto& blk = ver[bl];
            for (size_t i = l % B; i <= r % B; ++i) res += blk.a[i];
            return res;
        }
        const auto& left = ver[bl];
        for (size_t i = l % B; i < B; ++i) res += left.a[i];
        for (size_t b = bl + 1; b < br; ++b) res += ver[b].sum;
        const auto& right = ver[br];
        for (size_t i = 0; i <= r % B; ++i) res += right.a[i];
        return res;
    }

    size_t copy_array(size_t k) {
        auto copy = versions[k];
        versions.push_back(std::move(copy));
        return versions.size() - 1;
    }
};

// CoW solver: flattened AprillianoArray<Block> sharing blocks across versions.
template <size_t B>
struct SqrtAprillianoSolver {
    size_t n, K;
    AprillianoArray<Block<B>> blocks;
    size_t versions = 1;

    explicit SqrtAprillianoSolver(const std::vector<int32_t>& init)
        : n(init.size()), K((n + B - 1) / B) {
        blocks.reserve(K, K);
        for (size_t b = 0; b < K; ++b) {
            Block<B> blk{};
            size_t start = b * B;
            size_t end = std::min(n, start + B);
            for (size_t i = start; i < end; ++i) {
                blk.a[i - start] = init[i];
                blk.sum += init[i];
            }
            blocks.push_back(blk);
        }
    }

    void set_val(size_t k, size_t pos, int32_t x) {
        size_t off = pos % B;
        blocks.modify(k * K + pos / B, [off, x](Block<B>& blk) {
            blk.sum += static_cast<int64_t>(x) - blk.a[off];
            blk.a[off] = x;
        });
    }

    int64_t range_sum(size_t k, size_t l, size_t r) const {
        size_t bl = l / B, br = r / B;
        size_t base = k * K;
        int64_t res = 0;
        if (bl == br) {
            const auto& blk = blocks[base + bl];
            for (size_t i = l % B; i <= r % B; ++i) res += blk.a[i];
            return res;
        }
        const auto& left = blocks[base + bl];
        for (size_t i = l % B; i < B; ++i) res += left.a[i];
        for (size_t b = bl + 1; b < br; ++b) res += blocks[base + b].sum;
        const auto& right = blocks[base + br];
        for (size_t i = 0; i <= r % B; ++i) res += right.a[i];
        return res;
    }

    size_t copy_array(size_t k) {
        size_t src = k * K;
        for (size_t b = 0; b < K; ++b) blocks.push_back_ref(src + b);
        return versions++;
    }
};

std::vector<Query> generate_workload(size_t n, size_t q, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<Query> qs;
    qs.reserve(q);
    size_t versions = 1;
    for (size_t i = 0; i < q; ++i) {
        int r = static_cast<int>(rng() % 100);
        size_t k = rng() % versions;
        if (r < 35) {
            qs.push_back({1, k, rng() % n, static_cast<size_t>(rng() % 1'000'000'000)});
        } else if (r < 75) {
            size_t l = rng() % n;
            size_t rr = rng() % n;
            if (l > rr) std::swap(l, rr);
            qs.push_back({2, k, l, rr});
        } else {
            qs.push_back({3, k, 0, 0});
            ++versions;
        }
    }
    return qs;
}

struct RunReport {
    double ms;
    double peak_mb;
    int64_t checksum;
};

template <typename Solver>
RunReport execute(const std::vector<int32_t>& init, const std::vector<Query>& qs) {
    reset_mem_stats();
    auto t0 = std::chrono::steady_clock::now();

    Solver solver(init);
    int64_t checksum = 0;
    for (const auto& q : qs) {
        if (q.type == 1) {
            solver.set_val(q.k, q.a, static_cast<int32_t>(q.b));
        } else if (q.type == 2) {
            checksum ^= solver.range_sum(q.k, q.a, q.b);
        } else {
            solver.copy_array(q.k);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double peak_mb = static_cast<double>(g_peak_bytes) / (1024.0 * 1024.0);
    return {ms, peak_mb, checksum};
}

int main() {
    std::cout << std::fixed << std::setprecision(2);

    // Phase 1: Head-to-Head Comparison (N = 20,000, Q = 20,000, ~5,000 copies)
    {
        constexpr size_t N = 20'000;
        constexpr size_t Q = 20'000;
        constexpr size_t B = 144;

        std::mt19937 rng(123);
        std::vector<int32_t> init(N);
        for (auto& x : init) x = static_cast<int32_t>(rng() % 1'000'000'000);
        auto qs = generate_workload(N, Q, 456);

        auto r_vec = execute<SqrtVectorSolver<B>>(init, qs);
        auto r_apr = execute<SqrtAprillianoSolver<B>>(init, qs);
        assert(r_vec.checksum == r_apr.checksum);

        std::cout << "=== Phase 1: CSES 1737 Head-to-Head (N=20k, Q=20k, ~5k copies) ===\n";
        std::cout << "std::vector<std::vector<Block>>: " << std::setw(8) << r_vec.ms
                  << " ms | Peak Heap: " << std::setw(7) << r_vec.peak_mb << " MB\n";
        std::cout << "AprillianoArray<Block>:          " << std::setw(8) << r_apr.ms
                  << " ms | Peak Heap: " << std::setw(7) << r_apr.peak_mb << " MB\n";
        std::cout << "Speedup: " << (r_vec.ms / r_apr.ms) << "x | Memory Reduction: "
                  << (r_vec.peak_mb / r_apr.peak_mb) << "x | Checksum: MATCH\n\n";
    }

    // Phase 2: Full CSES 1737 Max Constraints (N = 200,000, Q = 200,000, ~50,000 copies)
    // Limits: 1000 ms / 512 MB. Baseline std::vector would require ~40 GB.
    {
        constexpr size_t N = 200'000;
        constexpr size_t Q = 200'000;
        constexpr size_t B = 448;

        std::mt19937 rng(789);
        std::vector<int32_t> init(N);
        for (auto& x : init) x = static_cast<int32_t>(rng() % 1'000'000'000);
        auto qs = generate_workload(N, Q, 999);

        auto r_apr = execute<SqrtAprillianoSolver<B>>(init, qs);

        std::cout << "=== Phase 2: Full CSES 1737 Constraints (N=200k, Q=200k, ~50k copies) ===\n";
        std::cout << "AprillianoArray<Block>:          " << std::setw(8) << r_apr.ms
                  << " ms | Peak Heap: " << std::setw(7) << r_apr.peak_mb
                  << " MB (CSES limit: 1000 ms / 512 MB)\n";
        std::cout << "Checksum: " << r_apr.checksum << "\n";
    }

    return 0;
}
