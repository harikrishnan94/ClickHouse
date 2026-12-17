#pragma once

#include <base/arithmeticOverflow.h>
#include <base/defines.h>
#include <base/types.h>
#include <Common/Allocator.h>
#include <Common/HashTable/HashTable.h>
#include <Common/HashTable/HashTableGrowthBudget.h>
#include <Common/HashTable/HashTableKeyHolder.h>
#include <Common/HashTable/TwoLevelHashTable.h>
#include <Common/ProfileEvents.h>
#include <Common/VectorWithMemoryTracking.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>

namespace ProfileEvents
{
extern const Event HashJoinPartitionTableResizes;
}

namespace DB
{

/// Whether a map of a join table may grow, and whether an insert found the map at its fill limit. A round sets
/// `growth_disabled` and clears `growth_refused` while no insert runs. The insert into the map reads `growth_disabled` and sets
/// `growth_refused`, see `JoinHashTableGrower`.
struct JoinGrowthStop
{
    bool growth_disabled = false;
    bool growth_refused = false;
};

/// While `growth_stop` refuses the growth, an insert that fills the map above its limit keeps the key and leaves the map as it
/// is, and the insert loop stops after that row. The map still has free cells: its fill limit is below its size.
template <typename Base>
class JoinHashTableGrower : public Base
{
public:
    JoinGrowthStop * growth_stop = nullptr;

    /// Called by the hash table instead of a resize, see `HashTable::emplaceNonZeroImpl`.
    [[nodiscard]] bool refuseGrowthIfDisabled() const
    {
        if (!growth_stop || !growth_stop->growth_disabled)
            return false;
        growth_stop->growth_refused = true;
        return true;
    }
};

/// The grower of a partition. A partition starts with 2 cells, grows by 4 times while it has fewer than 2^15 cells, and by 2
/// times after. In the mode `RobinHoodMode::Always` a partition of 2^16 cells or more switches to the Robin Hood mode in place
/// instead of growing; in `RobinHoodMode::OnMemoryPressure` a partition switches when its `HashTableGrowthBudget` prefers the
/// smaller table. See `HashTableGrowerWithPrecalculationAndRobinHood::increaseSize`.
using JoinPartitionGrower = JoinHashTableGrower<TwoLevelHashTableGrower<1>>;

/// The grower of the map of the single form. The map starts with 256 cells, grows by 4 times while it has fewer than 2^23
/// cells, and by 2 times after, and has no Robin Hood mode. Growing by 2 times suits the many small partitions, but one map
/// would rehash more often.
using JoinSingleMapGrower = JoinHashTableGrower<HashTableGrowerWithPrecalculation<>>;

/// The allocator of a partition. The thread that inserts into a partition allocates it. `HashTableAllocator` pre-faults only
/// from 16 MiB, so on fresh memory `calloc` leaves the pages of a smaller partition to be faulted in the random order of the
/// inserts. Zeroing the buffer here faults them in order.
class JoinPartitionAllocator
{
public:
    void * alloc(size_t size, size_t alignment = 0)
    {
        void * buf = heap.alloc(size, alignment);
        memset(buf, 0, size);
        return buf;
    }

    void free(void * buf, size_t size, size_t alignment = 0) { heap.free(buf, size, alignment); }

    void * realloc(void * buf, size_t old_size, size_t new_size, size_t alignment = 0)
    {
        void * new_buf = heap.realloc(buf, old_size, new_size, alignment);
        if (new_size > old_size)
            memset(static_cast<char *>(new_buf) + old_size, 0, new_size - old_size);
        return new_buf;
    }

private:
    Allocator<false, false> heap;
};

/// A map of a join table: a partition, or the base of the single form.
template <typename Table>
class JoinPartitionMap : public Table
{
public:
    using Table::emplaceIfZero;
    using Table::isRobinHood;
    using Table::Table;

    [[nodiscard]] const typename Table::cell_type * cells() const { return this->buf; }
    [[nodiscard]] typename Table::cell_type * cells() { return this->buf; }

    /// Claim empty cells only for fixed-size keys under linear probing.
    /// The caller must keep the map within `maxFill`.
    ALWAYS_INLINE void claimEmptyCell(typename Table::cell_type * cell, const typename Table::key_type & key, size_t hash_value)
    {
        new (cell) typename Table::cell_type(key, *this);
        cell->setHash(hash_value);
        ++this->m_size;
    }
};

/// How a round sizes the maps of a join table, see `HashJoinTable::setRoundBucketSize`. A map takes it at its first insert of
/// the round, on the inserting thread.
struct JoinRoundSize
{
    /// 0 in a round that leaves the maps unsized: a map then reserves `unsized_keys` keys.
    size_t cells = 0;
    size_t max_fill_percent = 0;
    bool robin_hood = false;
    size_t unsized_keys = 0;

    /// A map that has more cells keeps them, see `HashTable::resizeWithMaxFill`.
    template <typename Map>
    void applyTo(Map & map) const
    {
        if (cells)
            map.resizeWithMaxFill(cells, max_fill_percent, robin_hood);
        else
            map.reserve(unsized_keys);
    }
};

namespace detail
{

template <typename Key, typename Cell, typename Hash, typename Grower, typename Allocator>
Hash joinMapHashOf(const HashTable<Key, Cell, Hash, Grower, Allocator> &);

}

template <typename Map>
using JoinMapHashOf = decltype(detail::joinMapHashOf(std::declval<const Map &>()));

/// Which published partitions of a `JoinPartitionedView` are in the Robin Hood mode.
enum class JoinRobinHoodSummary : uint8_t
{
    None,
    All,
    Mixed,
};

/// The single form of a join table: one map with `JoinSingleMapGrower`. A round sizes it and may refuse its growth, as for a
/// partition. It also has the bucket fields of the AMAC lookup, which sees it as a map of one bucket, see `AmacFindPolicy`.
template <typename Map>
class JoinSingleView : public Map
{
public:
    using Impl = Map;
    using cell_type = typename Map::cell_type;
    using hasher_type = JoinMapHashOf<Map>;
    static constexpr size_t NUM_BUCKETS = 1;

    struct alignas(32) BucketCells
    {
        const cell_type * cells;
        const cell_type * cells_end;
        size_t mask; /// home cell is `cells[hash & mask]`
        size_t prefix;
    };

    /// Set by `freeze`.
    VectorWithMemoryTracking<BucketCells> bucket_cells;

    static size_t getBucketFromHash(size_t) { return 0; }

    JoinSingleView() { this->getGrower().growth_stop = &stop; }

    /// The grower points to `stop`.
    JoinSingleView(const JoinSingleView &) = delete;
    JoinSingleView & operator=(const JoinSingleView &) = delete;

    /// The map takes `size` at its first insert of the next round, see `prepareRound`, and grows only if `may_grow`. Call while
    /// no insert runs.
    void setRoundSize(const JoinRoundSize & size, bool may_grow)
    {
        chassert(!size.robin_hood);
        round = size;
        stop = {.growth_disabled = !may_grow};
        needs_round_size = true;
    }

    /// Call before each insert of rows.
    void prepareRound()
    {
        if (std::exchange(needs_round_size, false))
            round.applyTo(*this);
    }

    /// Whether an insert found the map at its fill limit in a round that refuses growth.
    [[nodiscard]] ALWAYS_INLINE bool growthRefused() const { return stop.growth_refused; }

    void freeze()
    {
        const size_t cells = this->getBufferSizeInCells();
        bucket_cells.assign(1, {.cells = this->cells(), .cells_end = this->cells() + cells, .mask = cells - 1, .prefix = 0});
    }

private:
    JoinGrowthStop stop;
    JoinRoundSize round;
    bool needs_round_size = false;
};

/// `2^k` maps, the partitions. A key goes to partition `UInt32(h) >> (32 - k)` of its hash `h`, and to a cell of it by the low
/// bits of `h`. Each partition is sized at its first insert of a round, grows, refuses to grow and switches to the Robin Hood
/// mode on its own, as its grower decides. The thread that first inserts into a partition creates it.
///
/// The lookups read the descriptors that `publishPartitionDescriptors` fills: `hot[p]` for the cells of partition `p`, and
/// `prefix[p]`, the cells of the partitions before it, for the offset `prefix[p] + index + 1` of a cell across the partitions.
/// Offset 0 is the zero key, see `offsetInternal`.
///
/// The route of a key, `routeOfHash`, is 16 bits of its hash that hold its partition for every `k`: its top `k` bits.
template <typename Map>
class JoinPartitionedView
{
public:
    using map_type = Map;
    using hasher_type = JoinMapHashOf<Map>;
    /// `routeOf` hashes without a view, so the hash must have no state.
    static_assert(std::is_empty_v<hasher_type>);
    using key_type = typename Map::key_type;
    using mapped_type = typename Map::mapped_type;
    using cell_type = typename Map::cell_type;
    using LookupResult = typename Map::LookupResult;
    using ConstLookupResult = typename Map::ConstLookupResult;

    /// What a lookup reads to reach the cells of a partition. They end at `cells + mask + 1`.
    struct Desc
    {
        const cell_type * cells = nullptr;
        size_t mask = 0;
    };

    /// Each partition gets the grower mode `robin_hood_mode_`, and asks `growth_budget_`, which must outlive the view, in
    /// `RobinHoodMode::OnMemoryPressure`.
    JoinPartitionedView(size_t partition_bits, RobinHoodMode robin_hood_mode_, HashTableGrowthBudget * growth_budget_)
        : shift(32 - partition_bits)
        , robin_hood_mode(robin_hood_mode_)
        , growth_budget(growth_budget_)
        , maps(1uz << partition_bits)
        , stops(1uz << partition_bits)
        , active(1uz << partition_bits, nullptr)
        , counted_degree(1uz << partition_bits, 0)
    {
        chassert(partition_bits >= 1 && partition_bits <= max_partition_bits);
    }

    [[nodiscard]] size_t numPartitions() const { return maps.size(); }

    /// Gives a view that has no partition yet `2^partition_bits` of them. Call while no insert, lookup or publish runs. `hash`
    /// and `routeOf` may run meanwhile: they read no member of the view.
    void setPartitionBits(size_t partition_bits)
    {
        chassert(!published && std::ranges::none_of(maps, [](const auto & map) { return map != nullptr; }));
        *this = JoinPartitionedView(partition_bits, robin_hood_mode, growth_budget);
    }

    Map * partitionOrNull(size_t p) { return maps[p].get(); }
    [[nodiscard]] const Map * partitionOrNull(size_t p) const { return maps[p].get(); }

    /// A partition takes `size` at its first insert of the next round, see `preparePartition`, and grows only if `may_grow`. A
    /// partition that gets no key in the round keeps its size and mode. Call while no insert runs.
    void setRoundSize(const JoinRoundSize & size, bool may_grow)
    {
        countGrowth();
        round = size;
        std::ranges::fill(stops, JoinGrowthStop{.growth_disabled = !may_grow});
        std::ranges::fill(active, nullptr);
        published = false;
    }

    /// Fills the descriptors of the lookups. Creates each missing partition empty, and in the Robin Hood mode if the round sized
    /// the partitions in it, so that it does not make the summary mixed. A view that has no partition creates none: every
    /// descriptor then points to one empty cell, so that a lookup misses. No insert may run until the next `setRoundSize`.
    /// The allocations come first, so that a throw leaves the view unpublished, see `isPublished`.
    void publishPartitionDescriptors()
    {
        published = false;
        countGrowth();
        const size_t num_partitions = numPartitions();
        hot.resize(num_partitions);
        prefix.resize(num_partitions);
        partition_is_robin_hood.resize(num_partitions);
        const bool has_partitions = std::ranges::any_of(maps, [](const auto & map) { return map != nullptr; });
        if (has_partitions)
            for (size_t p = 0; p < num_partitions; ++p)
                createMissingPartition(p);

        published_cells = 0;
        published_bytes = 0;
        robin_hood_summary = JoinRobinHoodSummary::None;
        if (!has_partitions)
        {
            std::ranges::fill(hot, Desc{.cells = noCells(), .mask = 0});
            std::ranges::fill(prefix, 0);
            std::ranges::fill(partition_is_robin_hood, 0);
            published = true;
            return;
        }

        size_t robin_hood_partitions = 0;
        for (size_t p = 0; p < num_partitions; ++p)
        {
            const Map & map = *maps[p];
            const size_t cells = map.getBufferSizeInCells();
            hot[p] = {.cells = map.cells(), .mask = cells - 1};
            prefix[p] = published_cells;
            published_cells += cells;
            published_bytes += map.getBufferSizeInBytes();
            partition_is_robin_hood[p] = map.isRobinHood();
            robin_hood_partitions += map.isRobinHood();
        }
        if (robin_hood_partitions == num_partitions)
            robin_hood_summary = JoinRobinHoodSummary::All;
        else if (robin_hood_partitions)
            robin_hood_summary = JoinRobinHoodSummary::Mixed;
        published = true;
    }
    void freeze() { publishPartitionDescriptors(); }

    /// Creates partition `p` empty if it is missing: at the smallest size, and in the Robin Hood mode if the round sized the
    /// partitions in it, so that it does not make the summary mixed. Returns the bytes of the partition it created, 0 if `p`
    /// exists. Calls for different partitions may run at the same time, while no publish runs.
    size_t createMissingPartition(size_t p)
    {
        if (maps[p])
            return 0;
        maps[p] = createPartition(p);
        /// An empty map has no chain to order.
        if (roundRobinHood())
            maps[p]->getGrower().switchToRobinHood();
        return maps[p]->getBufferSizeInBytes();
    }

    /// Only the owner of partition `p` may call this during a build. Different partitions can be prepared concurrently
    /// before publication.
    Map & partitionForInsert(size_t p)
    {
        chassert(!published, "An insert after `publishPartitionDescriptors` would leave the descriptors stale");
        Map * map = active.data()[p];
        return map ? *map : *preparePartition(p);
    }

    [[nodiscard]] const JoinGrowthStop & growthStop(size_t p) const { return stops[p]; }

    [[nodiscard]] JoinRobinHoodSummary robinHoodSummary() const { return robin_hood_summary; }

    [[nodiscard]] ALWAYS_INLINE size_t hash(const key_type & key) const { return hasher(key); }

    /// The top 16 of the low 32 bits of the hash `hash_value`.
    [[nodiscard]] ALWAYS_INLINE static UInt16 routeOfHash(size_t hash_value)
    {
        return static_cast<UInt16>(static_cast<UInt32>(hash_value) >> 16);
    }
    /// The route of `key`. It needs no view, see `hasher_type`.
    [[nodiscard]] ALWAYS_INLINE static UInt16 routeOf(const key_type & key) { return routeOfHash(hasher_type{}(key)); }

    template <typename KeyHolder>
    ALWAYS_INLINE void emplace(KeyHolder && key_holder, LookupResult & it, bool & inserted)
    {
        const size_t hash_value = hash(keyHolderGetKey(key_holder));
        emplace(std::forward<KeyHolder>(key_holder), it, inserted, hash_value);
    }

    template <typename KeyHolder>
    ALWAYS_INLINE void emplace(KeyHolder && key_holder, LookupResult & it, bool & inserted, size_t hash_value)
    {
        chassert(!published, "An insert after `publishPartitionDescriptors` would leave the descriptors stale");
        const size_t p = partitionOfHash(hash_value);
        Map * map = active.data()[p];
        if (unlikely(!map))
            map = preparePartition(p);
        last_stop = stops.data() + p;
        map->emplace(std::forward<KeyHolder>(key_holder), it, inserted, hash_value);
    }

    /// Whether the last `emplace` found its partition at its fill limit in a round that refuses growth.
    [[nodiscard]] ALWAYS_INLINE bool growthRefused() const { return last_stop->growth_refused; }

    [[nodiscard]] ALWAYS_INLINE ConstLookupResult find(const key_type & key) const
    {
        if (robin_hood_summary == JoinRobinHoodSummary::None)
            return Finder<false>(*this).findWithOffset(key).first;
        return Finder<true>(*this).findWithOffset(key).first;
    }

    /// The fields that a lookup reads, copied out of the published view so that a probe loop keeps them in registers.
    /// `robin_hood` must be whether the summary is not `JoinRobinHoodSummary::None`.
    template <bool robin_hood>
    class Finder
    {
    public:
        explicit Finder(const JoinPartitionedView & view_)
            : view(view_)
            , hot(view_.hot.data())
            , prefix(view_.prefix.data())
            , shift(view_.shift)
            , mixed(view_.robin_hood_summary == JoinRobinHoodSummary::Mixed)
            , hasher(view_.hasher)
        {
            chassert(view.published && (view.robin_hood_summary != JoinRobinHoodSummary::None) == robin_hood);
        }

        template <typename KeyHolder>
        ALWAYS_INLINE void prefetch(KeyHolder && key_holder) const
        {
            const auto & key = keyHolderGetKey(key_holder);
            const size_t hash_value = hasher(key);
            const Desc & desc = hot[partitionOfHash(hash_value)];
            __builtin_prefetch(desc.cells + (hash_value & desc.mask));
            keyHolderDiscardKey(key_holder);
        }

        /// The cell of `key` and its offset, see `offsetInternal`; nullptr and 0 if there is no such key.
        [[nodiscard]] ALWAYS_INLINE std::pair<ConstLookupResult, size_t> findWithOffset(const key_type & key) const
        {
            const size_t hash_value = hasher(key);
            const size_t p = partitionOfHash(hash_value);
            /// The map keeps the zero key out of its cells.
            if (cell_type::isZero(key, no_state)) [[unlikely]]
            {
                const Map * map = view.maps[p].get();
                return {map ? map->find(key, hash_value) : nullptr, 0};
            }
            const Desc desc = hot[p];
            const cell_type * cell = nullptr;
            if constexpr (robin_hood)
            {
                /// A mixed view has every partition, and each partition knows its own mode.
                if (mixed) [[unlikely]]
                    cell = std::as_const(*view.maps[p]).find(key, hash_value);
                else
                    cell = findRobinHood(desc, key, hash_value);
            }
            else
                cell = findLinear(desc, key, hash_value);
            if (!cell)
                return {nullptr, 0};
            return {cell, prefix[p] + static_cast<size_t>(cell - desc.cells) + 1};
        }

    private:
        [[nodiscard]] ALWAYS_INLINE size_t partitionOfHash(size_t hash_value) const { return static_cast<UInt32>(hash_value) >> shift; }

        [[nodiscard]] ALWAYS_INLINE static const cell_type * findLinear(const Desc & desc, const key_type & key, size_t hash_value)
        {
            const cell_type * cell = desc.cells + (hash_value & desc.mask);
            while (!cell->isZero(no_state))
            {
                if (cell->keyEquals(key, hash_value, no_state))
                    return cell;
                cell = desc.cells + ((cell - desc.cells + 1) & desc.mask);
            }
            return nullptr;
        }

        /// The miss rule of `HashTable::findCellRobinHood`: the keys of a chain are in the order of their home cells, so the key
        /// is not in the map once a cell's key is closer to its home than the key would be there. The rule does not apply in the
        /// key's home cell.
        [[nodiscard]] ALWAYS_INLINE const cell_type * findRobinHood(const Desc & desc, const key_type & key, size_t hash_value) const
        {
            size_t place = hash_value & desc.mask;
            for (size_t distance = 0;; ++distance)
            {
                const cell_type * cell = desc.cells + place;
                if (cell->isZero(no_state))
                    return nullptr;
                if (cell->keyEquals(key, hash_value, no_state))
                    return cell;
                if (distance && (common::subIgnoreOverflow(place, cell->getHash(hasher)) & desc.mask) < distance)
                    return nullptr;
                place = (place + 1) & desc.mask;
            }
        }

        const JoinPartitionedView & view;
        const Desc * hot;
        const UInt64 * prefix;
        size_t shift;
        bool mixed;
        [[no_unique_address]] JoinMapHashOf<Map> hasher;
    };

    /// The prefetch of an insert, before `publishPartitionDescriptors`: through the map of the partition, if it exists.
    template <typename KeyHolder>
    ALWAYS_INLINE void prefetch(KeyHolder && key_holder) const
    {
        const auto & key = keyHolderGetKey(key_holder);
        prefetchByHash(hash(key));
        keyHolderDiscardKey(key_holder);
    }

    ALWAYS_INLINE void prefetchByHash(size_t hash_value) const
    {
        if (const Map * map = maps[partitionOfHash(hash_value)].get())
            map->prefetchByHash(hash_value);
    }

    /// 0 for the zero key; otherwise the one-based cell index across all partitions.
    size_t offsetInternal(ConstLookupResult cell) const
    {
        if (cell->isZero(no_state))
            return 0;
        return offsetOf(cell, partitionOfHash(cell->getHash(hasher)));
    }
    ALWAYS_INLINE size_t offsetOf(const cell_type * cell, size_t p) const
    {
        chassert(published && p < hot.size());
        return prefix[p] + static_cast<size_t>(cell - hot.data()[p].cells) + 1;
    }

    /// The published descriptor of partition `p`.
    [[nodiscard]] const Desc & desc(size_t p) const { return hot.data()[p]; }
    /// The published cells of the partitions before `p`.
    [[nodiscard]] UInt64 prefixOf(size_t p) const { return prefix[p]; }

    /// What the AMAC lookup copies out of the published view, see `AmacFindPolicy`: the descriptors and the prefixes of all
    /// partitions, the shift that gives the partition of a hash, and whether each partition is in the Robin Hood mode, 1 or 0.
    [[nodiscard]] bool isPublished() const { return published; }
    [[nodiscard]] const Desc * descs() const { return hot.data(); }
    [[nodiscard]] const UInt64 * prefixes() const { return prefix.data(); }
    [[nodiscard]] size_t partitionShift() const { return shift; }
    [[nodiscard]] const UInt8 * partitionIsRobinHood() const { return partition_is_robin_hood.data(); }

    /// The partition that holds `cell`, a published cell number across all partitions.
    [[nodiscard]] size_t partitionOfCell(UInt64 cell) const
    {
        return static_cast<size_t>(std::ranges::upper_bound(prefix, cell) - prefix.begin()) - 1;
    }

    /// Once published, the bytes and cells that `publishPartitionDescriptors` recorded; before, the sums over the partitions.
    [[nodiscard]] size_t getBufferSizeInBytes() const
    {
        if (published)
            return published_bytes;
        size_t res = 0;
        for (const auto & map : maps)
            if (map)
                res += map->getBufferSizeInBytes();
        return res;
    }
    [[nodiscard]] size_t getBufferSizeInCells() const
    {
        if (published)
            return published_cells;
        size_t res = 0;
        for (const auto & map : maps)
            if (map)
                res += map->getBufferSizeInCells();
        return res;
    }
    /// The bytes of the `count` largest partitions that have fewer than `cells` cells.
    [[nodiscard]] size_t largestBufferBytesBelow(size_t cells, size_t count) const
    {
        /// Power-of-two capacities let us count the largest buffers without sorting the partitions.
        std::array<size_t, 64> partitions_of_degree{};
        for (const auto & map : maps)
        {
            const size_t map_cells = map ? map->getBufferSizeInCells() : 0;
            if (!map_cells || map_cells >= cells)
                continue;
            ++partitions_of_degree[std::countr_zero(map_cells)];
        }
        size_t res = 0;
        for (size_t degree = partitions_of_degree.size(); degree-- > 0 && count;)
        {
            const size_t taken = std::min(count, partitions_of_degree[degree]);
            res += taken * (1uz << degree) * sizeof(cell_type);
            count -= taken;
        }
        return res;
    }
    [[nodiscard]] size_t size() const
    {
        size_t res = 0;
        for (const auto & map : maps)
            if (map)
                res += map->size();
        return res;
    }

    template <typename Func>
    void forEachMapped(Func && func)
    {
        for (auto & map : maps)
            if (map)
                map->forEachMapped(func);
    }

private:
    /// At most 16, so that a route holds the partition, see `routeOfHash`.
    static constexpr size_t max_partition_bits = 15;
    static_assert(max_partition_bits <= 16);
    static constexpr HashTableNoState no_state{};

    [[nodiscard]] ALWAYS_INLINE size_t partitionOfHash(size_t hash_value) const { return static_cast<UInt32>(hash_value) >> shift; }

    std::unique_ptr<Map> createPartition(size_t p, size_t cells = 0)
    {
        typename Map::grower_type grower;
        grower.setRobinHoodMode(robin_hood_mode, growth_budget);
        grower.growth_stop = &stops[p];
        if (cells)
            grower.setBufSize(cells);
        return std::make_unique<Map>(grower);
    }

    /// The mode that `resizeWithMaxFill` leaves a map sized by the round in, see
    /// `HashTableGrowerWithPrecalculationAndRobinHood::setBufSize`.
    [[nodiscard]] bool roundRobinHood() const
    {
        return round.cells
            && (round.robin_hood
                || (robin_hood_mode == RobinHoodMode::Always && round.cells >= Map::grower_type::robin_hood_min_buffer_size));
    }

    /// The first insert of the round into partition `p`: creates the partition if it is missing, and gives it the size of the round.
    NO_INLINE Map * preparePartition(size_t p)
    {
        if (!maps[p])
            maps[p] = createPartition(p, round.cells);
        Map & map = *maps[p];
        round.applyTo(map);
        counted_degree[p] = static_cast<UInt8>(std::countr_zero(map.getBufferSizeInCells()));
        active[p] = &map;
        return &map;
    }

    /// Counts in `HashJoinPartitionTableResizes` the doublings of the partitions that grew by their keys since the last count.
    void countGrowth()
    {
        size_t doublings = 0;
        for (size_t p = 0; p < numPartitions(); ++p)
        {
            if (const Map * map = active[p])
            {
                const auto degree = static_cast<UInt8>(std::countr_zero(map->getBufferSizeInCells()));
                doublings += degree - counted_degree[p];
                counted_degree[p] = degree;
            }
        }
        if (doublings)
            ProfileEvents::increment(ProfileEvents::HashJoinPartitionTableResizes, doublings);
    }

    /// The cells of every partition of a view that has none.
    static const cell_type * noCells()
    {
        alignas(cell_type) static const std::byte empty_cell[sizeof(cell_type)]{};
        return reinterpret_cast<const cell_type *>(empty_cell);
    }

    size_t shift;
    RobinHoodMode robin_hood_mode;
    HashTableGrowthBudget * growth_budget;
    [[no_unique_address]] JoinMapHashOf<Map> hasher;
    VectorWithMemoryTracking<std::unique_ptr<Map>> maps;
    /// The growth stop of each partition, which its grower points to.
    VectorWithMemoryTracking<JoinGrowthStop> stops;
    /// The partitions that the round has sized, see `preparePartition`. Read through `data()`: the hardened `operator[]` would
    /// check the bounds on every insert.
    VectorWithMemoryTracking<Map *> active;
    /// The size degree of each partition of `active` at the last count of `countGrowth`.
    VectorWithMemoryTracking<UInt8> counted_degree;
    JoinRoundSize round;
    /// The growth stop of the partition that took the last `emplace`.
    const JoinGrowthStop * last_stop = nullptr;
    /// Set by `publishPartitionDescriptors`. Read through `data()`.
    VectorWithMemoryTracking<Desc> hot;
    VectorWithMemoryTracking<UInt64> prefix;
    /// 1 for a partition in the Robin Hood mode. The Robin Hood AMAC ring reads it for every key, also in a
    /// `JoinRobinHoodSummary::All` view, where every byte is 1.
    VectorWithMemoryTracking<UInt8> partition_is_robin_hood;
    JoinRobinHoodSummary robin_hood_summary = JoinRobinHoodSummary::None;
    size_t published_cells = 0;
    size_t published_bytes = 0;
    bool published = false;
};

template <typename Single, typename Partitioned>
struct JoinMapForms
{
    using single_type = Single;
    using partitioned_type = Partitioned;

    std::unique_ptr<Single> single = std::make_unique<Single>();
    std::unique_ptr<Partitioned> partitioned;

    [[nodiscard]] bool isPartitioned() const { return partitioned != nullptr; }

    template <typename Self, typename F>
    ALWAYS_INLINE decltype(auto) visit(this Self && self, F && f)
    {
        if (self.partitioned)
            return std::forward<F>(f)(*self.partitioned);
        return std::forward<F>(f)(*self.single);
    }

    [[nodiscard]] size_t getBufferSizeInBytes() const
    {
        return visit([](const auto & form) { return form.getBufferSizeInBytes(); });
    }
    [[nodiscard]] size_t getBufferSizeInCells() const
    {
        return visit([](const auto & form) { return form.getBufferSizeInCells(); });
    }
    template <typename Func>
    void forEachMapped(Func && func)
    {
        visit([&](auto & form) { form.forEachMapped(func); });
    }
};

template <typename T>
constexpr bool is_join_partitioned_view = false;
template <typename Map>
constexpr bool is_join_partitioned_view<JoinPartitionedView<Map>> = true;

template <typename T>
constexpr bool is_join_single_view = false;
template <typename Map>
constexpr bool is_join_single_view<JoinSingleView<Map>> = true;

template <typename T>
constexpr bool is_join_map_forms = false;
template <typename Single, typename Partitioned>
constexpr bool is_join_map_forms<JoinMapForms<Single, Partitioned>> = true;

}
