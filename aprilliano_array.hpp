#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

/**
 * Author: Fabian Aprilliano
 * Description: Aprilliano Array — a contiguous, arena-backed Copy-on-Write (CoW)
 *   dynamic array for explicit value-sharing across scattered indices.
 *
 *   Logical elements are stored as 32-bit handles into an intrusive reference-counted
 *   pool. Explicitly aliased indices (via fill-ctor, `copy_slot`, or `push_back_ref`)
 *   share a single backing node regardless of spatial locality, eliminating O(N)
 *   pointer relinking upon mutating a shared value.
 *   Note: `push_back` / `emplace_back` do not perform value interning (no hash consing).
 *
 *   Memory layout invariant:
 *     - Each Node places `union { T val; uint32_t next_free; }` at offset 0,
 *       tagged implicitly by `ref` (ref > 0 => `val` active; ref == 0 => `next_free` active).
 *     - Dead slots form an intrusive singly-linked free list rooted at `free_head`.
 *     - For trivially copyable and trivially destructible `T`, `Node` is specialized to
 *       remain trivially copyable, enabling memcpy-based pool reallocation and copying.
 *     - Actual per-node metadata overhead is `sizeof(Node) - sizeof(T)`, which depends
 *       on `alignof(T)` due to struct tail padding.
 *
 *   Type & usage contracts:
 *     - `T` must be nothrow-destructible, and either nothrow-move-constructible or
 *       copy-constructible (enforced via static_assert).
 *     - `modify()` callbacks must not re-enter this container (any mutating call may
 *       reallocate `pool` and invalidate the passed `T&`).
 *     - `get_mut()` references are invalidated by any subsequent pool reallocation/compaction.
 *     - `set()` provides basic exception safety when uniquely owned (`ref == 1`), or
 *       strong exception safety if `T` is nothrow-move-assignable.
 *     - Per-node refcount must not exceed UINT32_MAX (asserted in debug; UB in release).
 *
 * Complexity:
 *   - Fill construction of N aliases: O(N) handle writes, O(1) T constructions.
 *   - Read (operator[]), Alias (copy_slot, push_back_ref), Pop, share_count: O(1).
 *   - Write (modify, set, push_back): O(1) amortized (+ O(copy T) on CoW split).
 *   - Value frequency query (count): O(|pool|), where |pool| is the high-water mark.
 *   - Compaction (shrink_to_fit): O(|pool| + N).
 * Space: O(N * 4B + |pool| * sizeof(Node)).
 */
template <typename T>
struct AprillianoArray {
    static_assert(std::is_nothrow_destructible_v<T>,
                  "AprillianoArray requires nothrow-destructible T.");
    static_assert(std::is_nothrow_move_constructible_v<T> || std::is_copy_constructible_v<T>,
                  "AprillianoArray requires nothrow-move or copyable T "
                  "(move-only + throwing-move breaks pool/shrink_to_fit invariants).");

    static constexpr uint32_t NONE = ~0u;

    template <typename U, bool Trivial = std::is_trivially_copyable_v<U> &&
                                         std::is_trivially_destructible_v<U>>
    struct NodeImpl;

    // Trivial specialization: preserves trivial copyability for memcpy-based pool growth.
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

    // Non-trivial specialization: explicit Rule-of-Five dispatched on the `ref` tag.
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

        // Transfers ownership and transitions `o` into a valid dead node (ref == 0).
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
            if (ref) {
                val.~U();
                next_free = NONE;
                ref = 0;
            }
            if (o.ref) {
                ::new (&val) U(o.val);
                ref = o.ref;
            } else {
                next_free = o.next_free;
            }
            return *this;
        }

        NodeImpl& operator=(NodeImpl&& o) noexcept(std::is_nothrow_move_constructible_v<U>) {
            if (this == &o) return *this;
            if (ref) {
                val.~U();
                next_free = NONE;
                ref = 0;
            }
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

    // Strong-exception-safe slot acquisition: restores free_head if T's ctor throws.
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

    // Resets primitive state on moved-from instances so they remain safely reusable.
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

    // Reserves handle storage prior to node allocation to prevent orphaned nodes on bad_alloc.
    AprillianoArray(size_t n, const T& init_val) {
        if (n > UINT32_MAX) {
            throw std::length_error("AprillianoArray initial size exceeds uint32_t refcount");
        }
        if (n == 0) return;
        idx.reserve(n);
        uint32_t id = alloc_ref(static_cast<uint32_t>(n), init_val);
        idx.assign(n, id);
    }

    void reserve(size_t n_slots, size_t n_unique = 0) {
        idx.reserve(n_slots);
        if (n_unique) pool.reserve(n_unique);
    }

    inline const T& operator[](size_t i) const noexcept {
        return pool[idx[i]].val;
    }

    // Non-reentrant hot-path mutator: detaches on shared ownership, then invokes `fn(T&)`.
    // Precondition: `fn` must not invoke mutating operations on this container.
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

    // Unscoped mutable reference. Invalidated by any subsequent pool reallocation or compaction.
    inline T& get_mut(size_t i) {
        uint32_t id = idx[i];
        if (pool[id].ref == 1) return pool[id].val;
        T copy(pool[id].val);
        uint32_t nid = alloc_ref(1, std::move(copy));
        --pool[id].ref;
        idx[i] = nid;
        return pool[nid].val;
    }

    // Basic exception guarantee when ref == 1 (strong if T is nothrow-move-assignable).
    inline void set(size_t i, T v) {
        uint32_t id = idx[i];
        if (pool[id].ref == 1) {
            pool[id].val = std::move(v);
        } else {
            uint32_t nid = alloc_ref(1, std::move(v));
            release(id);
            idx[i] = nid;
        }
    }

    inline void copy_slot(size_t dst, size_t src) noexcept {
        uint32_t a = idx[dst], b = idx[src];
        if (a == b) return;
        assert(pool[b].ref < UINT32_MAX && "Refcount overflow");
        idx[dst] = b;
        ++pool[b].ref;
        release(a);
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

    // Appends handle prior to incrementing refcount to prevent refcount leaks on bad_alloc.
    inline void push_back_ref(size_t src) {
        uint32_t id = idx[src];
        assert(pool[id].ref < UINT32_MAX && "Refcount overflow");
        idx.push_back(id);
        ++pool[id].ref;
    }

    inline void pop_back() noexcept {
        assert(!idx.empty());
        release(idx.back());
        idx.pop_back();
    }

    // O(1): number of indices currently sharing the same backing node as index `i`.
    inline uint32_t share_count(size_t i) const noexcept {
        return pool[idx[i]].ref;
    }

    // O(|pool|): exact frequency of value `x` across all live nodes.
    // Scans dead slots until `shrink_to_fit()` compacts the pool.
    size_t count(const T& x) const {
        size_t total = 0;
        for (const Node& n : pool) {
            if (n.ref > 0 && n.val == x) total += n.ref;
        }
        return total;
    }

    // Compacts dead slots out of the pool, remaps handles, and releases excess capacity.
    void shrink_to_fit() {
        if (alive < pool.size()) {
            std::vector<uint32_t> remap(pool.size(), NONE);
            std::vector<Node> new_pool;
            new_pool.reserve(alive);
            for (uint32_t i = 0; i < pool.size(); ++i) {
                if (pool[i].ref > 0) {
                    remap[i] = static_cast<uint32_t>(new_pool.size());
                    new_pool.push_back(std::move_if_noexcept(pool[i]));
                }
            }
            for (uint32_t& id : idx) id = remap[id];
            pool = std::move(new_pool);
            free_head = NONE;
        }
        pool.shrink_to_fit();
        idx.shrink_to_fit();
    }

    size_t size() const noexcept { return idx.size(); }
    bool empty() const noexcept { return idx.empty(); }
    size_t unique_count() const noexcept { return alive; }
    size_t pool_size() const noexcept { return pool.size(); }
    size_t pool_capacity() const noexcept { return pool.capacity(); }
};
