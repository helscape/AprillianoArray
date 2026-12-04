// Benchmark Suite: AprillianoArray vs. std::vector
// Build: g++ -O3 -march=native -std=c++20 -Wall -Wextra bench.cpp -o bench && ./bench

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
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

// Compile-time verification of Node triviality specialization.
static_assert(std::is_trivially_copyable_v<AprillianoArray<uint64_t>::Node>,
              "Node<uint64_t> must be trivially copyable.");
static_assert(!std::is_trivially_copyable_v<AprillianoArray<std::string>::Node>,
              "Node<std::string> must select the non-trivial specialization.");

// Global heap allocation instrumentation (tracks cumulative bytes per timed iteration).
static size_t g_alloc_bytes = 0;

void* operator new(size_t sz) {
    g_alloc_bytes += sz;
    if (void* p = std::malloc(sz ? sz : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

// Compiler optimization barrier to prevent dead-code elimination of benchmark results.
template <typename T>
inline void do_not_optimize(const T& value) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r,m"(value) : "memory");
#else
    volatile auto sink = &value;
    (void)sink;
#endif
}

// Fixed-size trivially-copyable payload (256 bytes, 8-byte aligned).
struct Payload256 {
    std::array<uint64_t, 32> d{};
    bool operator==(const Payload256& o) const = default;
};

static_assert(std::is_trivially_copyable_v<AprillianoArray<Payload256>::Node>,
              "Node<Payload256> must be trivially copyable.");

struct BenchStats {
    double min_ms;
    double med_ms;
    double max_ms;
    size_t alloc_kb;
};

// Executes one warmup run followed by `iters` timed runs; reports min, median, and max latency.
template <typename Fn>
BenchStats measure(Fn&& fn, int iters = 9) {
    fn();
    std::vector<double> samples;
    samples.reserve(iters);
    size_t last_bytes = 0;

    for (int i = 0; i < iters; ++i) {
        g_alloc_bytes = 0;
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        last_bytes = g_alloc_bytes;
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return {samples.front(), samples[iters / 2], samples.back(), last_bytes / 1024};
}

// Variant with an untimed setup phase executed prior to each timed iteration.
template <typename SetupFn, typename BenchFn>
BenchStats measure_with_setup(SetupFn&& setup, BenchFn&& fn, int iters = 7) {
    {
        auto state = setup();
        fn(state);
    }
    std::vector<double> samples;
    samples.reserve(iters);
    size_t last_bytes = 0;

    for (int i = 0; i < iters; ++i) {
        auto state = setup();
        g_alloc_bytes = 0;
        auto t0 = std::chrono::steady_clock::now();
        fn(state);
        auto t1 = std::chrono::steady_clock::now();
        last_bytes = g_alloc_bytes;
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return {samples.front(), samples[iters / 2], samples.back(), last_bytes / 1024};
}

std::string format_latency(const BenchStats& s) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << s.med_ms << " (" << s.min_ms << ".." << s.max_ms << ")";
    return os.str();
}

void print_header() {
    std::cout << std::left << std::setw(36) << "Benchmark Scenario"
              << std::right << std::setw(22) << "std::vec med(min..max)"
              << std::setw(22) << "Apr med(min..max)"
              << std::setw(10) << "Speedup"
              << std::setw(13) << "Vec Alloc"
              << std::setw(13) << "Apr Alloc" << "\n"
              << std::string(116, '-') << "\n";
}

void print_row(const std::string& name, const BenchStats& v, const BenchStats& a) {
    double speedup = v.med_ms / std::max(a.med_ms, 1e-6);
    std::cout << std::left << std::setw(36) << name
              << std::right << std::setw(22) << format_latency(v)
              << std::setw(22) << format_latency(a)
              << std::fixed << std::setprecision(2)
              << std::setw(9) << speedup << "x"
              << std::setw(10) << v.alloc_kb << " KB"
              << std::setw(10) << a.alloc_kb << " KB\n";
}

int main() {
    constexpr size_t N = 200'000;
    constexpr size_t OPS = 200'000;

    std::mt19937_64 rng(42);
    std::vector<size_t> rand_idx(OPS);
    std::vector<size_t> rand_src(OPS);
    for (size_t i = 0; i < OPS; ++i) {
        rand_idx[i] = rng() % N;
        rand_src[i] = rng() % N;
    }

    const std::string heavy_str(512, 'A');
    Payload256 heavy_pod{};
    heavy_pod.d.fill(0xCAFEBABEULL);

    print_header();

    // -------------------------------------------------------------------------
    // Section I: Shared & Heavy-Payload Workloads
    // -------------------------------------------------------------------------

    // 1. Fill construction of 200,000 identical 512-byte heap-allocated strings.
    print_row(
        "1. Fill Ctor (string 512B, 200k)",
        measure([&] {
            std::vector<std::string> v(N, heavy_str);
            do_not_optimize(v.data());
        }),
        measure([&] {
            AprillianoArray<std::string> a(N, heavy_str);
            do_not_optimize(a[0]);
        })
    );

    // 2. Fill construction followed by 1% sparse CoW mutations (2,000 elements).
    print_row(
        "2. Fill + 1% Mutate (string 512B)",
        measure([&] {
            std::vector<std::string> v(N, heavy_str);
            for (size_t i = 0; i < N / 100; ++i) v[rand_idx[i]][0] = 'Z';
            do_not_optimize(v[rand_idx[0]]);
        }),
        measure([&] {
            AprillianoArray<std::string> a(N, heavy_str);
            for (size_t i = 0; i < N / 100; ++i) {
                a.modify(rand_idx[i], [](std::string& s) { s[0] = 'Z'; });
            }
            do_not_optimize(a[rand_idx[0]]);
        })
    );

    // 3. Random slot aliasing vs. element-wise copy assignment (256-byte POD).
    {
        std::vector<Payload256> v_base(N, heavy_pod);
        AprillianoArray<Payload256> a_base(N, heavy_pod);
        for (size_t i = 0; i < 64; ++i) {
            v_base[i].d[0] = i;
            a_base.modify(i, [i](Payload256& p) { p.d[0] = i; });
        }
        print_row(
            "3. 200k Slot Copy (Payload256)",
            measure([&] {
                for (size_t i = 0; i < OPS; ++i) v_base[rand_idx[i]] = v_base[rand_src[i]];
                do_not_optimize(v_base[0]);
            }),
            measure([&] {
                for (size_t i = 0; i < OPS; ++i) a_base.copy_slot(rand_idx[i], rand_src[i]);
                do_not_optimize(a_base[0]);
            })
        );
    }

    // 4 & 5. Sequential read bandwidth and value frequency query (16 unique 256B payloads).
    {
        std::vector<Payload256> v(N, heavy_pod);
        AprillianoArray<Payload256> a(N, heavy_pod);
        for (size_t i = 0; i < 16; ++i) {
            v[i].d[0] = i;
            a.modify(i, [i](Payload256& p) { p.d[0] = i; });
        }
        for (size_t i = 16; i < N; ++i) {
            size_t k = i & 15;
            v[i] = v[k];
            a.copy_slot(i, k);
        }
        print_row(
            "4. Seq Read (256B, 16 unique)",
            measure([&] {
                uint64_t sum = 0;
                for (size_t i = 0; i < N; ++i) sum += v[i].d[0];
                do_not_optimize(sum);
            }),
            measure([&] {
                uint64_t sum = 0;
                for (size_t i = 0; i < N; ++i) sum += a[i].d[0];
                do_not_optimize(sum);
            })
        );

        const Payload256 target = v[7];
        print_row(
            "5. count(x) (256B, 16 unique)",
            measure([&] {
                size_t c = static_cast<size_t>(std::count(v.begin(), v.end(), target));
                do_not_optimize(c);
            }),
            measure([&] {
                size_t c = a.count(target);
                do_not_optimize(c);
            })
        );
    }

    // -------------------------------------------------------------------------
    // Section II: Unshared & Small-POD Workloads (Indirection Overhead Baseline)
    // -------------------------------------------------------------------------

    {
        std::vector<uint64_t> v;
        AprillianoArray<uint64_t> a;
        v.reserve(N);
        a.reserve(N, N);
        for (size_t i = 0; i < N; ++i) {
            uint64_t val = i * 1315423911ULL;
            v.push_back(val);
            a.push_back(val);
        }

        // 6. Sequential read over 100% unique 8-byte scalars.
        print_row(
            "6. Seq Read (u64, 100% unique)",
            measure([&] {
                uint64_t sum = 0;
                for (size_t i = 0; i < N; ++i) sum += v[i];
                do_not_optimize(sum);
            }),
            measure([&] {
                uint64_t sum = 0;
                for (size_t i = 0; i < N; ++i) sum += a[i];
                do_not_optimize(sum);
            })
        );

        // 7. Random read over 100% unique 8-byte scalars (evaluates double cache-miss cost).
        print_row(
            "7. Rand Read (u64, 100% unique)",
            measure([&] {
                uint64_t sum = 0;
                for (size_t i = 0; i < OPS; ++i) sum += v[rand_idx[i]];
                do_not_optimize(sum);
            }),
            measure([&] {
                uint64_t sum = 0;
                for (size_t i = 0; i < OPS; ++i) sum += a[rand_idx[i]];
                do_not_optimize(sum);
            })
        );
    }

    // 8a. Unique insertion with pre-reserved capacity (isolates per-iteration push overhead).
    print_row(
        "8a. Push 200k u64 (reserved)",
        measure([&] {
            std::vector<uint64_t> v;
            v.reserve(N);
            for (size_t i = 0; i < N; ++i) v.push_back(i);
            do_not_optimize(v.data());
        }),
        measure([&] {
            AprillianoArray<uint64_t> a;
            a.reserve(N, N);
            for (size_t i = 0; i < N; ++i) a.push_back(i);
            do_not_optimize(a[0]);
        })
    );

    // 8b. Unique insertion without reserve (evaluates trivial-Node memcpy reallocation).
    print_row(
        "8b. Push 200k u64 (unreserved)",
        measure([&] {
            std::vector<uint64_t> v;
            for (size_t i = 0; i < N; ++i) v.push_back(i);
            do_not_optimize(v.data());
        }),
        measure([&] {
            AprillianoArray<uint64_t> a;
            for (size_t i = 0; i < N; ++i) a.push_back(i);
            do_not_optimize(a[0]);
        })
    );

    // 9. Fill construction followed by 100% CoW split (evaluates worst-case CoW divergence).
    print_row(
        "9. Fill + 100% Mutate (Payload256)",
        measure([&] {
            std::vector<Payload256> v(N, heavy_pod);
            for (size_t i = 0; i < N; ++i) v[i].d[0] = i;
            do_not_optimize(v.data());
        }),
        measure([&] {
            AprillianoArray<Payload256> a(N, heavy_pod);
            a.reserve(N, N);
            for (size_t i = 0; i < N; ++i) {
                a.modify(i, [i](Payload256& p) { p.d[0] = i; });
            }
            do_not_optimize(a[0]);
        })
    );

    // -------------------------------------------------------------------------
    // Section III: Structural Sharing, ECS, Snapshot, & Compaction
    // -------------------------------------------------------------------------

    // 10. Growth via explicit aliasing (push_back_ref over 64 distinct 256B templates).
    print_row(
        "10. Hot push_back_ref (200k, 256B)",
        measure([&] {
            std::vector<Payload256> v;
            v.reserve(N);
            for (size_t i = 0; i < 64; ++i) {
                Payload256 p = heavy_pod;
                p.d[0] = i;
                v.push_back(p);
            }
            for (size_t i = 64; i < N; ++i) v.push_back(v[i & 63]);
            do_not_optimize(v.back());
        }),
        measure([&] {
            AprillianoArray<Payload256> a;
            a.reserve(N, 64);
            for (size_t i = 0; i < 64; ++i) {
                Payload256 p = heavy_pod;
                p.d[0] = i;
                a.push_back(p);
            }
            for (size_t i = 64; i < N; ++i) a.push_back_ref(i & 63);
            do_not_optimize(a[N - 1]);
        })
    );

    // 11a & 11b. Sparse ECS workload: 1M entities, 10% populated (100k unique 256B components).
    constexpr size_t ENTITIES = 1'000'000;
    constexpr size_t ACTIVE = 100'000;
    print_row(
        "11a. ECS Build (1M ent, 100k act)",
        measure([&] {
            std::vector<Payload256> v(ENTITIES, heavy_pod);
            for (size_t i = 0; i < ACTIVE; ++i) v[i * 10].d[0] = i + 1;
            do_not_optimize(v.data());
        }, 5),
        measure([&] {
            AprillianoArray<Payload256> a(ENTITIES, heavy_pod);
            a.reserve(ENTITIES, ACTIVE + 1);
            for (size_t i = 0; i < ACTIVE; ++i) {
                a.modify(i * 10, [i](Payload256& p) { p.d[0] = i + 1; });
            }
            do_not_optimize(a[0]);
        }, 5)
    );

    {
        std::vector<Payload256> v(ENTITIES, heavy_pod);
        AprillianoArray<Payload256> a(ENTITIES, heavy_pod);
        a.reserve(ENTITIES, ACTIVE + 1);
        for (size_t i = 0; i < ACTIVE; ++i) {
            v[i * 10].d[0] = i + 1;
            a.modify(i * 10, [i](Payload256& p) { p.d[0] = i + 1; });
        }
        print_row(
            "11b. ECS Full Scan (1M x 256B)",
            measure([&] {
                uint64_t sum = 0;
                for (size_t i = 0; i < ENTITIES; ++i) sum += v[i].d[0];
                do_not_optimize(sum);
            }, 5),
            measure([&] {
                uint64_t sum = 0;
                for (size_t i = 0; i < ENTITIES; ++i) sum += a[i].d[0];
                do_not_optimize(sum);
            }, 5)
        );
    }

    // 12. Snapshot/undo checkpoint: retain 50,000 slots prior to mutating 100 entries.
    {
        constexpr size_t SNAP = 50'000;
        std::vector<Payload256> v_base(SNAP, heavy_pod);
        AprillianoArray<Payload256> a_base(SNAP, heavy_pod);
        for (size_t i = 0; i < 1000; ++i) {
            v_base[i].d[0] = i;
            a_base.modify(i, [i](Payload256& p) { p.d[0] = i; });
        }
        print_row(
            "12. Undo Snapshot (50k x 256B)",
            measure([&] {
                std::vector<Payload256> undo;
                undo.reserve(SNAP);
                for (size_t i = 0; i < SNAP; ++i) undo.push_back(v_base[i]);
                for (size_t i = 0; i < 100; ++i) v_base[i].d[1] = i;
                do_not_optimize(undo.back());
            }),
            measure([&] {
                size_t mark = a_base.size();
                a_base.reserve(mark + SNAP);
                for (size_t i = 0; i < SNAP; ++i) a_base.push_back_ref(i);
                for (size_t i = 0; i < 100; ++i) {
                    a_base.modify(i, [i](Payload256& p) { p.d[1] = i; });
                }
                do_not_optimize(a_base[mark + SNAP - 1]);
                for (size_t i = 0; i < SNAP; ++i) a_base.pop_back();
            })
        );
    }

    // 13 & 14. Pool compaction latency and its impact on O(|pool|) count(x) scans.
    {
        AprillianoArray<Payload256> fragmented;
        fragmented.reserve(N, N);
        for (size_t i = 0; i < N; ++i) {
            Payload256 p = heavy_pod;
            p.d[0] = i;
            fragmented.push_back(p);
        }
        // Release 99% of entries to induce high pool fragmentation (200k slots, 2k live).
        for (size_t i = 0; i < N - 2000; ++i) fragmented.pop_back();
        assert(fragmented.size() == 2000);
        assert(fragmented.unique_count() == 2000);
        assert(fragmented.pool_size() == N);

        Payload256 target = heavy_pod;
        target.d[0] = 42;

        BenchStats pre_count = measure([&] {
            size_t c = fragmented.count(target);
            do_not_optimize(c);
        });

        // Isolate shrink_to_fit() timing by cloning the fragmented array in the untimed setup.
        BenchStats compact_stats = measure_with_setup(
            [&] { return fragmented; },
            [&](AprillianoArray<Payload256>& arr) {
                arr.shrink_to_fit();
                do_not_optimize(arr[0]);
            }
        );

        fragmented.shrink_to_fit();
        assert(fragmented.pool_size() == 2000);
        assert(fragmented.unique_count() == 2000);
        assert(fragmented[42].d[0] == 42);

        BenchStats post_count = measure([&] {
            size_t c = fragmented.count(target);
            do_not_optimize(c);
        });

        std::cout << std::string(116, '-') << "\n";
        std::cout << "13. shrink_to_fit (200k -> 2k live):  "
                  << format_latency(compact_stats) << " ms (isolated compaction)\n";
        std::cout << "14. count(x) Pre-shrink  (pool=200k): "
                  << format_latency(pre_count) << " ms\n"
                  << "    count(x) Post-shrink (pool=2k):   "
                  << format_latency(post_count) << " ms ("
                  << std::fixed << std::setprecision(1)
                  << pre_count.med_ms / std::max(post_count.med_ms, 1e-6) << "x speedup)\n";
    }

    return 0;
}
