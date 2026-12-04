#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

template <typename T>
struct AprillianoArray {
    static_assert(std::is_nothrow_destructible_v<T>,
                  "AprillianoArray requires nothrow-destructible T.");
    static_assert(std::is_nothrow_move_constructible_v<T> || std::is_copy_constructible_v<T>,
                  "AprillianoArray requires nothrow-move or copyable T.");

    static constexpr uint32_t NONE = ~0u;

    template <typename U, bool Trivial = std::is_trivially_copyable_v<U> &&
                                         std::is_trivially_destructible_v<U>>
    struct NodeImpl;

    template <typename U>
    struct NodeImpl<U, true> {
        union {
            U val;
            uint32_t next_free;
        };
        uint32_t ref;

        NodeImpl() noexcept : next_free(NONE), ref(0) {}

        template <typename... Args>
        explicit NodeImpl(uint32_t r, Args&&... args)
            : val(std::forward<Args>(args)...), ref(r) {
            assert(r > 0);
        }

        NodeImpl(const NodeImpl&) = default;
        NodeImpl(NodeImpl&&) = default;
        NodeImpl& operator=(const NodeImpl&) = default;
        NodeImpl& operator=(NodeImpl&&) = default;
        ~NodeImpl() = default;
    };

    template <typename U>
    struct NodeImpl<U, false> {
        union {
            U val;
            uint32_t next_free;
        };
        uint32_t ref;

        NodeImpl() noexcept : next_free(NONE), ref(0) {}

        template <typename... Args>
        explicit NodeImpl(uint32_t r, Args&&... args)
            : val(std::forward<Args>(args)...), ref(r) {
            assert(r > 0);
        }

        NodeImpl(const NodeImpl& o) : ref(o.ref) {
            if (ref) ::new (&val) U(o.val);
            else next_free = o.next_free;
        }

        NodeImpl(NodeImpl&& o) noexcept(std::is_nothrow_move_constructible_v<U>) : ref(o.ref) {
            if (ref) {
                ::new (&val) U(std::move(o.val));
                o.val.~U();
                o.next_free = NONE;
                o.ref = 0;
            } else {
                next_free = o.next_free;
            }
        }

        NodeImpl& operator=(const NodeImpl& o) {
            if (this == &o) return *this;
            if (ref) { val.~U(); next_free = NONE; ref = 0; }
            if (o.ref) { ::new (&val) U(o.val); ref = o.ref; }
            else next_free = o.next_free;
            return *this;
        }

        NodeImpl& operator=(NodeImpl&& o) noexcept(std::is_nothrow_move_constructible_v<U>) {
            if (this == &o) return *this;
            if (ref) { val.~U(); next_free = NONE; ref = 0; }
            if (o.ref) {
                ::new (&val) U(std::move(o.val));
                ref = o.ref;
                o.val.~U();
                o.next_free = NONE;
                o.ref = 0;
            } else {
                next_free = o.next_free;
            }
            return *this;
        }

        ~NodeImpl() noexcept {
            if (ref) val.~U();
        }
    };

    using Node = NodeImpl<T>;

private:
    std::vector<Node> pool;
    std::vector<uint32_t> idx;
    uint32_t free_head = NONE;
    uint32_t alive = 0;

    template <typename... Args>
    inline uint32_t alloc_ref(uint32_t r, Args&&... args) {
        assert(r > 0);
        uint32_t id;
        if (free_head != NONE) {
            id = free_head;
            free_head = pool[id].next_free;
            try {
                ::new (&pool[id].val) T(std::forward<Args>(args)...);
            } catch (...) {
                pool[id].next_free = free_head;
                free_head = id;
                throw;
            }
            pool[id].ref = r;
        } else {
            if (pool.size() == NONE) {
                throw std::length_error("AprillianoArray pool capacity exceeded");
            }
            id = static_cast<uint32_t>(pool.size());
            pool.emplace_back(r, std::forward<Args>(args)...);
        }
        ++alive;
        return id;
    }

    inline void release(uint32_t id) noexcept {
        Node& n = pool[id];
        assert(n.ref > 0);
        if (--n.ref == 0) {
            n.val.~T();
            n.next_free = free_head;
            free_head = id;
            --alive;
        }
    }

public:
    AprillianoArray() = default;
    AprillianoArray(const AprillianoArray&) = default;
    AprillianoArray& operator=(const AprillianoArray&) = default;

    AprillianoArray(AprillianoArray&& o) noexcept
        : pool(std::move(o.pool)),
          idx(std::move(o.idx)),
          free_head(std::exchange(o.free_head, NONE)),
          alive(std::exchange(o.alive, 0)) {}

    AprillianoArray& operator=(AprillianoArray&& o) noexcept {
        if (this != &o) {
            pool = std::move(o.pool);
            idx = std::move(o.idx);
            free_head = std::exchange(o.free_head, NONE);
            alive = std::exchange(o.alive, 0);
        }
        return *this;
    }

    void reserve(size_t n_slots, size_t n_unique = 0) {
        idx.reserve(n_slots);
        if (n_unique) pool.reserve(n_unique);
    }

    inline const T& operator[](size_t i) const noexcept {
        return pool[idx[i]].val;
    }

    template <typename Fn>
    inline void modify(size_t i, Fn&& fn) {
        uint32_t id = idx[i];
        if (pool[id].ref > 1) {
            T copy(pool[id].val);
            uint32_t nid = alloc_ref(1, std::move(copy));
            --pool[id].ref;
            idx[i] = nid;
            id = nid;
        }
        fn(pool[id].val);
    }

    template <typename... Args>
    inline void emplace_back(Args&&... args) {
        uint32_t id = alloc_ref(1, std::forward<Args>(args)...);
        try {
            idx.push_back(id);
        } catch (...) {
            release(id);
            throw;
        }
    }

    inline void push_back(T v) {
        emplace_back(std::move(v));
    }

    inline void push_back_ref(size_t src) {
        uint32_t id = idx[src];
        assert(pool[id].ref < UINT32_MAX);
        idx.push_back(id);
        ++pool[id].ref;
    }
};

constexpr size_t B = 448;

struct Block {
    int64_t sum = 0;
    std::array<int32_t, B> a{};
};

struct Query {
    uint32_t type;
    uint32_t k;
    uint32_t a;
    uint32_t b;
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    size_t n, q;
    if (!(std::cin >> n >> q)) return 0;

    std::vector<int32_t> init(n);
    for (size_t i = 0; i < n; ++i) std::cin >> init[i];

    std::vector<Query> qs(q);
    size_t copies = 0;
    size_t updates = 0;
    for (size_t i = 0; i < q; ++i) {
        std::cin >> qs[i].type >> qs[i].k;
        if (qs[i].type == 1) {
            std::cin >> qs[i].a >> qs[i].b;
            ++updates;
        } else if (qs[i].type == 2) {
            std::cin >> qs[i].a >> qs[i].b;
        } else {
            ++copies;
        }
    }

    const size_t K = (n + B - 1) / B;
    const size_t max_slots = (copies + 1) * K;
    const size_t max_unique = std::min(max_slots, K + updates);

    AprillianoArray<Block> blocks;
    blocks.reserve(max_slots, max_unique);

    for (size_t b = 0; b < K; ++b) {
        Block blk{};
        size_t start = b * B;
        size_t end = std::min(n, start + B);
        for (size_t i = start; i < end; ++i) {
            blk.a[i - start] = init[i];
            blk.sum += init[i];
        }
        blocks.push_back(blk);
    }

    std::vector<int32_t>().swap(init);

    for (const auto& qry : qs) {
        const size_t k = static_cast<size_t>(qry.k) - 1;
        if (qry.type == 1) {
            const size_t pos = static_cast<size_t>(qry.a) - 1;
            const int32_t x = static_cast<int32_t>(qry.b);
            const size_t off = pos % B;
            blocks.modify(k * K + pos / B, [off, x](Block& blk) {
                blk.sum += static_cast<int64_t>(x) - blk.a[off];
                blk.a[off] = x;
            });
        } else if (qry.type == 2) {
            const size_t l = static_cast<size_t>(qry.a) - 1;
            const size_t r = static_cast<size_t>(qry.b) - 1;
            const size_t bl = l / B;
            const size_t br = r / B;
            const size_t base = k * K;
            int64_t res = 0;
            if (bl == br) {
                const Block& blk = blocks[base + bl];
                for (size_t i = l % B; i <= r % B; ++i) res += blk.a[i];
            } else {
                const Block& left = blocks[base + bl];
                for (size_t i = l % B; i < B; ++i) res += left.a[i];
                for (size_t b = bl + 1; b < br; ++b) res += blocks[base + b].sum;
                const Block& right = blocks[base + br];
                for (size_t i = 0; i <= r % B; ++i) res += right.a[i];
            }
            std::cout << res << '\n';
        } else {
            const size_t src = k * K;
            for (size_t b = 0; b < K; ++b) {
                blocks.push_back_ref(src + b);
            }
        }
    }

    return 0;
}
