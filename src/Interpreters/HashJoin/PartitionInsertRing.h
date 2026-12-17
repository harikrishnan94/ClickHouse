#pragma once

#include <Interpreters/HashJoin/AmacRing.h>
#include <Interpreters/RowRefs.h>
#include <base/defines.h>
#include <base/types.h>
#include <Common/CacheLine.h>
#include <Common/HashTable/HashTable.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <type_traits>

namespace DB::JoinPartitionedBuild
{

/// Small batches can spend more time filling and draining the ring than they save by overlapping cache misses.
constexpr size_t insert_ring_min_rows = 256;
constexpr size_t max_insert_rows = 65'536;

/// The zero key counts toward the fill limit even though it lives outside the cell buffer.
template <typename Map>
ALWAYS_INLINE size_t roomBeforeGrowth(const Map & map)
{
    const size_t max_fill = map.getGrower().maxFill();
    return max_fill > map.size() ? max_fill - map.size() : 0;
}

/// Only `MapsAll` reads the mapped value to append a duplicate row.
template <typename Cell>
constexpr size_t ring_read_bytes
    = std::is_same_v<typename Cell::mapped_type, RowRef> || std::is_same_v<typename Cell::mapped_type, VoidMapped>
    ? sizeof(typename Cell::key_type)
    : sizeof(Cell);

/// In a cache-line-aligned buffer, cell offsets within a line are multiples of the GCD of the cell and line sizes.
template <typename Cell>
constexpr bool ring_reads_cross_lines = (ring_read_bytes<Cell> > std::gcd(sizeof(Cell), CH_CACHE_LINE_SIZE));

/// Equal keys follow the same probe chain. Advancing one cell per pass preserves their input order.
template <typename Map, typename KeyAt, typename Store>
struct PartitionInsertPolicy
{
    using Cell = typename Map::cell_type;
    static constexpr HashTableNoState no_state{};

    /// Cell positions can exceed 32 bits. Row offsets are relative to `first` and fit in 32 bits.
    struct Ring
    {
        std::array<size_t, amac_ring_size> pos{};
        std::array<UInt32, amac_ring_size> row{};
    };

    Map & map;
    Cell * cells;
    size_t mask;
    size_t first;
    KeyAt key_at;
    Store store;

    static ALWAYS_INLINE void prefetchCell(const Cell * cell)
    {
        const char * address = reinterpret_cast<const char *>(cell);
#if defined(__aarch64__)
        /// Keep the address in a register to avoid a scaled prefetch on AArch64. See `prefetchAddress`.
        __asm__("" : "+r"(address));
#endif
        /// Locality 3 requests an L1 write prefetch on AArch64.
        __builtin_prefetch(address, 1, 3);
        if constexpr (ring_reads_cross_lines<Cell>)
            __builtin_prefetch(address + sizeof(Cell) - 1, 1, 3);
    }

    ALWAYS_INLINE bool start(Ring & ring, size_t s, size_t r)
    {
        const size_t i = first + r;
        const auto key = key_at(i);
        const size_t hash_value = map.hash(key);
        typename Map::LookupResult it;
        bool inserted = false;
        if (map.emplaceIfZero(key, it, inserted, hash_value)) [[unlikely]]
        {
            store(i, it, inserted);
            return false;
        }
        const size_t pos = hash_value & mask;
        ring.pos[s] = pos;
        ring.row[s] = static_cast<UInt32>(r);
        prefetchCell(cells + pos);
        return true;
    }

    ALWAYS_INLINE AmacStepResult step(Ring & ring, size_t s)
    {
        const size_t i = first + ring.row[s];
        Cell * cell = cells + ring.pos[s];
        const auto key = key_at(i);
        if (cell->isZero(no_state))
        {
            map.claimEmptyCell(cell, key, map.hash(key));
            store(i, cell, true);
            return AmacStepResult::Done;
        }
        if (cell->keyEquals(key))
        {
            store(i, cell, false);
            return AmacStepResult::Done;
        }
        const size_t pos = (ring.pos[s] + 1) & mask;
        ring.pos[s] = pos;
        prefetchCell(cells + pos);
        return AmacStepResult::Advance;
    }
};

/// The ring handles fixed-size keys while the map uses linear probing. On success, `i` points to the first unprocessed
/// row or equals `end`. If the map refuses growth, the row at `i` has already been stored and the function returns false.
template <typename Map, typename KeyAt, typename Store, typename EmplaceRow>
ALWAYS_INLINE bool insertWithRing(Map & map, size_t & i, size_t end, const KeyAt & key_at, const Store & store, EmplaceRow && emplace_row)
{
    chassert(end - i < (1uz << 32));
    while (i < end && !map.isRobinHood())
    {
        /// Each row adds at most one key, so limiting the run to the available room keeps cell addresses valid.
        if (const size_t room = roomBeforeGrowth(map); room >= insert_ring_min_rows)
        {
            const size_t n = std::min(room, end - i);
            PartitionInsertPolicy<Map, KeyAt, Store> policy{
                .map = map, .cells = map.cells(), .mask = map.getBufferSizeInCells() - 1, .first = i, .key_at = key_at, .store = store};
            [[clang::always_inline]] amacRun(policy, n);
            i += n;
            continue;
        }
        for (; i < end && roomBeforeGrowth(map) < insert_ring_min_rows; ++i)
            if (!emplace_row(i))
                return false;
    }
    return true;
}

}
