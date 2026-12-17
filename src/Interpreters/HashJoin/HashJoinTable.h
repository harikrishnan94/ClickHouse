#pragma once

#include <Interpreters/HashJoin/AddedColumns.h>
#include <Interpreters/HashJoin/HashJoin.h>
#include <Interpreters/HashJoin/JoinUsedFlags.h>
#include <Interpreters/HashJoin/KeyGetter.h>
#include <Interpreters/JoinUtils.h>
#include <Columns/IColumn.h>
#include <Common/Arena.h>
#include <Common/HashTable/Prefetching.h>

#include <absl/functional/function_ref.h>

#include <any>
#include <array>
#include <functional>
#include <optional>
#include <span>
#include <unordered_set>

namespace DB
{

namespace ErrorCodes
{
extern const int LOGICAL_ERROR;
}

class JoinKeySketch;

/// Prefetching doesn't make sense for small hash tables, because they fit in caches entirely.
/// Returns the threshold (in bytes) above which prefetching is enabled in JOIN.
size_t getMinBytesForPrefetchInJoin();

/// Whether the inserts copy each new key into the arena: the unpacked `String` and `FixedString` keys, and the keys of the
/// `LowCardinality` maps.
constexpr bool copiesKeysToArena(HashJoin::Type type)
{
    using enum HashJoin::Type;
    switch (type)
    {
        case key_string:
        case key_fixed_string:
        case low_cardinality_key_string:
        case low_cardinality_key_fixed_string: return true;
        default: return false;
    }
}

/// `key_size` returns no value for a skipped row. Reserve cumulative growth since `arena_before`.
/// A single row may exceed `slice_limit` but still needs a reservation.
template <typename Maps, bool copies_keys, typename KeySize, typename Reserve>
size_t reserveJoinArenaRows(
    const Arena & arena, size_t arena_before, size_t rows, size_t slice_limit, bool filtered, KeySize && key_size, Reserve && reserve)
{
    constexpr bool stores_lists = std::is_same_v<Maps, HashJoin::MapsAll>;
    constexpr size_t node_bytes = stores_lists ? sizeof(RowRefList::Batch) + alignof(RowRefList::Batch) : 0;
    static_assert(stores_lists || copies_keys);

    while (rows)
    {
        size_t inserted = rows;
        size_t bytes = 0;
        if (copies_keys || filtered)
        {
            for (size_t i = 0; i < rows; ++i)
            {
                if (const auto size = key_size(i))
                    bytes = JoinSpillBudget::add(bytes, *size);
                else
                    --inserted;
            }
        }
        bytes = JoinSpillBudget::add(bytes, inserted * node_bytes);
        const size_t growth = arena.estimateGrowthMemory(inserted * (stores_lists && copies_keys ? 2 : 1), bytes);
        if ((growth <= slice_limit || rows == 1) && reserve(JoinSpillBudget::add(arena.allocatedBytes() - arena_before, growth)))
            return rows;
        rows /= 2;
    }
    return 0;
}

/// Check if the hash table type supports the prefetch interface.
template <typename Map, typename KeyHolder>
concept HasPrefetchMemberFunc = requires
{
    {std::declval<Map>().prefetch(std::declval<KeyHolder>())};
};

/// True when software prefetch in the JOIN probe loop is feasible for the given key
/// getter / map combination: the key getter must compute keys cheaply and the map
/// must expose a `prefetch` member that takes the key holder produced by the getter.
template <typename KeyGetter, typename Map>
constexpr bool join_prefetch_supported = KeyGetter::has_cheap_key_calculation
    && HasPrefetchMemberFunc<
        std::remove_const_t<Map>,
        decltype(std::declval<KeyGetter &>().getKeyHolder(std::declval<size_t>(), std::declval<Arena &>()))>;

/// Decide at runtime whether prefetching should actually fire for a given map: the user
/// must have it enabled and the map must be large enough that we expect non-trivial
/// cache misses to amortize the prefetch cost.
template <typename Map>
ALWAYS_INLINE bool shouldUseJoinPrefetch(bool enable_prefetch, const Map * map)
{
    return enable_prefetch && map != nullptr
        && map->getBufferSizeInBytes() > getMinBytesForPrefetchInJoin();
}

/// Drives the adaptive software prefetch logic in the hash join probe loop.
template <typename PrefetchAction>
struct JoinPrefetcher
{
    bool use_prefetch = false;
    size_t total = 0;
    PrefetchAction prefetch_action;
    PrefetchingHelper prefetching{};
    size_t prefetch_look_ahead = PrefetchingHelper::getInitialLookAheadValue();

    ALWAYS_INLINE void prefetchAt(size_t i)
    {
        if (!use_prefetch)
            return;

        /// Estimate optimal look-ahead distance once we have measured iteration latency.
        if (i == PrefetchingHelper::iterationsToMeasure())
            prefetch_look_ahead = prefetching.calcPrefetchLookAhead();

        const size_t prefetch_idx = i + prefetch_look_ahead;
        if (prefetch_idx < total)
            prefetch_action(prefetch_idx);
    }
};

template <typename PrefetchAction>
ALWAYS_INLINE auto makeJoinPrefetcher(bool use_prefetch, size_t total, PrefetchAction && prefetch_action)
{
    return JoinPrefetcher<std::decay_t<PrefetchAction>>{
        use_prefetch, total, std::forward<PrefetchAction>(prefetch_action)};
}

/// For a direct-addressed map: the minimum key and the range size from the minimum to the maximum key.
struct JoinKeyRange
{
    UInt64 min_key = 0;
    UInt64 size = 0;
};

template <typename KeyGetter, bool is_asof_join>
KeyGetter createJoinKeyGetter(const ColumnRawPtrs & key_columns, const Sizes & key_sizes, JoinKeyRange key_range = {})
{
    KeyGetter getter = [&]()
    {
        if constexpr (is_asof_join)
        {
            auto key_column_copy = key_columns;
            auto key_size_copy = key_sizes;
            key_column_copy.pop_back();
            key_size_copy.pop_back();
            return KeyGetter(key_column_copy, key_size_copy, nullptr);
        }
        else
            return KeyGetter(key_columns, key_sizes, nullptr);
    }();

    if constexpr (ColumnsHashing::IsHashMethodInRange<KeyGetter>::value)
    {
        getter.min_key = static_cast<decltype(getter.min_key)>(key_range.min_key);
        getter.range_size = static_cast<decltype(getter.range_size)>(key_range.size);
    }

    return getter;
}

/// The table object of the key type `TYPE`: a `JoinMapForms`, or a map that has only the single form.
template <HashJoin::Type TYPE, typename Maps>
using JoinTableOf = typename std::remove_cvref_t<decltype(std::declval<Maps &>().template mapOf<TYPE>())>::element_type;

namespace detail
{

template <typename Table>
struct JoinFormsOf
{
    using Single = Table;
    using Partitioned = void;
};
template <typename Single_, typename Partitioned_>
struct JoinFormsOf<JoinMapForms<Single_, Partitioned_>>
{
    using Single = Single_;
    using Partitioned = Partitioned_;
};

}

/// The single form of the key type `TYPE`: a `JoinSingleView` of a hash map, or a direct-addressed map.
template <HashJoin::Type TYPE, typename Maps>
using JoinMapOf = typename detail::JoinFormsOf<JoinTableOf<TYPE, Maps>>::Single;

/// The partitioned form of the key type `TYPE`, a `JoinPartitionedView`, or `void` for a key type that has only the single form.
template <HashJoin::Type TYPE, typename Maps>
using JoinPartitionedFormOf = typename detail::JoinFormsOf<JoinTableOf<TYPE, Maps>>::Partitioned;

namespace detail
{

/// The bytes of one key column inside a packed map key, and the output column they go to.
struct PackedKeyColumn
{
    size_t output_pos;
    size_t offset;
    size_t width;
};

/// How the key columns are recovered from a map key. A map of one key column gives the whole key. A map that packs all the
/// key columns into one fixed-width blob gives one byte range per column.
struct KeyLayout
{
    std::optional<size_t> whole_key_pos;
    std::vector<PackedKeyColumn> packed;
};

/// The order in which the key columns occupy bytes of a packed key. `packed_sizes` is what
/// `HashMethodKeysFixed::shuffleKeyColumns` reports: the widths in packed order, or nothing for the order of the clause.
/// `shuffleKeyColumns` keeps columns of one width in the order of the clause, so the mapping is unique.
std::vector<size_t> packedKeyOrder(const Sizes & clause_sizes, const std::optional<Sizes> & packed_sizes);

/// `HashMethodKeysFixed` is the only join key getter that packs key columns into one blob, and the only one that declares
/// `shuffleKeyColumns`, so this selects exactly the `keysN` maps.
template <typename KeyGetter>
concept PacksKeysIntoBlob = requires(std::vector<IColumn *> & columns, const Sizes & sizes) {
    { KeyGetter::shuffleKeyColumns(columns, sizes) } -> std::same_as<std::optional<Sizes>>;
};

template <typename Key>
std::string_view keyBytes(const Key & key)
{
    if constexpr (std::is_same_v<Key, std::string_view>)
    {
        /// An empty string must have a non-null pointer, because `ColumnNullable::insertData` treats nullptr as `NULL`. The empty
        /// `std::string_view` of the zero key of a hash table has `data() == nullptr`, but it is an empty string, not a `NULL`.
        return key.data() ? key : std::string_view("");
    }
    else
        return {reinterpret_cast<const char *>(&key), sizeof(Key)};
}

void insertKey(MutableColumns & columns, const KeyLayout & layout, std::string_view key, size_t times);

}

/// The hash table of one `ON` disjunct of a `HashJoin`. All the tables of a join have one key type. `visitForm` takes that type
/// as a template argument, so the probe switches on it once per block. The other methods switch on the stored type.
///
/// The table has the single form, one map, or the partitioned form, see `JoinPartitionedView`. A round gives each map the size
/// to start from, see `setRoundBucketSize`, and each map grows as its grower decides, unless the round refuses the growth, see
/// `insert`.
class HashJoinTable
{
public:
    using Type = HashJoin::Type;
    /// Where a walk over the cells resumes.
    using Cursor = std::any;

    /// The parallel layout partitions all keys except `LowCardinality`. In `RobinHoodMode::OnMemoryPressure`,
    /// `growth_budget` must outlive the table.
    HashJoinTable(
        Type key_type_,
        Sizes key_sizes_,
        JoinKind kind,
        JoinStrictness strictness,
        JoinMapsKind maps_kind,
        const HashJoinBuildLayout & layout,
        RobinHoodMode robin_hood_mode,
        HashTableGrowthBudget * growth_budget);

    /// The key type of the maps. Only `tryConvertToFixedHashMap` changes it.
    Type type() const { return key_type; }

    /// The key range of a direct-addressed map. Only `tryConvertToFixedHashMap` sets it.
    const JoinKeyRange & keyRange() const { return key_range; }

    /// The sizes of the key columns, the `ASOF` column last.
    const Sizes & keySizes() const { return key_sizes; }

    /// The number of keys inserted so far. Other threads may be inserting.
    size_t keys() const { return num_keys.load(std::memory_order_relaxed); }

    template <typename Maps>
    bool holds() const { return std::holds_alternative<Maps>(maps); }

    bool isPartitioned() const { return num_partitions > 1; }
    size_t numPartitions() const { return num_partitions; }
    /// Whether a lookup can read the table: false for the partitioned form while its partitions are not published, see
    /// `publishPartitionDescriptors`.
    bool lookupsReady() const;

    /// The arena of build stream `stream`. No other call may use it at the same time.
    Arena & arena(size_t stream) { return *arenas[stream]; }
    size_t arenaBytes() const;
    /// Sets the size up to which the arena chunks double, see `arena_chunk_bytes`. Call it before the first insert.
    void setArenaChunkBytes(size_t bytes);
    size_t arenaChunkBytes() const { return arena_chunk_bytes; }
    /// Moves out the arenas that hold memory. They are freed when the caller drops the result.
    std::vector<std::unique_ptr<Arena>> releaseArenas();

    /// The rows of a stored block to insert.
    struct InsertRows
    {
        const ColumnRawPtrs & key_columns;
        const ScatteredBlock::Selector & selector;
        UInt32 stored_block_no;
        std::optional<NullMapView> null_map;
        const JoinCommon::JoinMask & join_mask;
    };

    /// What `insert` reads from the join.
    struct InsertSettings
    {
        bool any_take_last_row;
        bool enable_software_prefetch;
        bool must_keep_right_blocks;
        bool check_spill_budget;
        std::optional<TypeIndex> asof_type;
        ASOFJoinInequality asof_inequality;
    };

    /// Inserts `rows` in order. No other insert into the table runs meanwhile. Keys and row lists go to the arena of build
    /// stream `stream`. Calls `add_bytes(bytes, true)` after the insert with the growth of the buffers of the maps, the size
    /// that a map takes at its first insert of the round included, also when it throws, and `add_bytes(bytes, false)` with
    /// the growth of the arena. In checked rounds, `reserve_arena` must cover cumulative arena growth, including the selected
    /// strings. On refusal, `insert` retries with fewer rows and stops before the first row that cannot fit. If a map cannot
    /// grow, it stops after the row that exceeds the fill limit. Both stops set `BuildResult::capacity_limit_reached`.
    /// Defined in `InsertKeys.h` and instantiated in `InsertKeysMaps*.cpp`, one file per map.
    template <typename Maps>
    BuildResult insert(
        const InsertSettings & settings,
        const InsertRows & rows,
        size_t stream,
        absl::FunctionRef<void(size_t, bool)> add_bytes,
        absl::FunctionRef<bool(size_t)> reserve_arena);

    /// Creates partition `p` of the partitioned form if it is missing, see `JoinPartitionedView::createMissingPartition`, and
    /// returns the bytes of the partition it created. Calls for different partitions may run at the same time, while no insert
    /// or publish runs.
    size_t createMissingPartition(size_t p);

    /// The maps that a round sizes, a bucket each: the partitions, one for the single form, and zero for a direct-addressed map,
    /// which has all its cells from the start.
    size_t roundBuckets() const;

    /// Set a power-of-two partition count from 2 through `2^15` once before the first round. `sketchKeys` may run concurrently.
    void setPartitionCount(size_t partitions);

    /// Each map that the next round inserts into gets at least `cells` cells at its first insert of the round, in the Robin Hood
    /// mode if `robin_hood` or `robinHoodBucket`, and fills up to `roundMaxFillPercent`. It grows past that only if `may_grow`.
    /// Call while no insert runs.
    void setRoundBucketSize(size_t cells, bool robin_hood, bool may_grow);

    /// Each map that the next round inserts into reserves `min_round_keys` keys at its first insert of the round, and grows as
    /// the keys come. Call while no insert runs.
    void leaveRoundUnsized();

    /// Publishes the partitions for the lookups of the partitioned form, see `JoinPartitionedView::publishPartitionDescriptors`.
    /// Call after a round, while no insert runs. Nothing to do for the single form.
    void publishPartitionDescriptors();

    /// Whether a round puts a bucket of `cells` cells in the Robin Hood mode for its size alone, see `enable_robin_hood_hash_for_joins`.
    bool robinHoodBucket(size_t cells) const
    {
        return robin_hood_buckets == RobinHoodMode::Always && cells >= JoinPartitionGrower::robin_hood_min_buffer_size;
    }

    /// Whether a round may size the buckets in the Robin Hood mode to fit in the spill budget or in the memory that the query
    /// has left, see `enable_robin_hood_hash_under_memory_pressure`.
    bool robinHoodOnMemoryPressure() const { return robin_hood_buckets == RobinHoodMode::OnMemoryPressure; }

    /// The fill above which a map that a round sized to `cells` cells grows, in the Robin Hood mode if `robin_hood`.
    size_t roundMaxFillPercent(size_t cells, bool robin_hood) const
    {
        return robin_hood || robinHoodBucket(cells) ? JoinPartitionGrower::robin_hood_max_fill_percent : round_max_fill_percent;
    }

    /// The cells that a partition that reserved `min_round_keys` keys grows to while `keys` keys come, 0 if it ends in the Robin
    /// Hood mode. For the single form, the cells that its map, with `JoinSingleMapGrower`, grows to. The plans of the rounds read
    /// it, see `HashJoin::planWithLargerBuckets`.
    size_t grownBucketCells(size_t keys) const;

    /// The keys that a map reserves in a round that does not size it, see `leaveRoundUnsized`.
    static constexpr size_t min_round_keys = 128;

    /// Adds to `sketch` the keys of the rows that `insert` takes, skipping those with a `NULL` key or filtered out by the
    /// `ON` mask. The sketch belongs to the caller's build stream.
    void sketchKeys(const InsertRows & rows, JoinKeySketch & sketch) const;

    /// Scans for the non-joined rows of a join with a used flag per cell. Share `share` of `num_shares` walks its slice of the
    /// partitions, or of the cells if there are fewer partitions than shares, from `cursor`. Appends to `words` the refs of
    /// the cells whose flag is unset, and stops once `max_rows` rows are appended. Skips a partition whose keys are all used.
    /// Returns the rows appended.
    template <typename Maps>
    size_t scanNotJoined(
        Cursor & cursor,
        size_t share,
        size_t num_shares,
        const JoinStuff::JoinUsedFlags & used_flags,
        size_t max_rows,
        PaddedPODArray<UInt64> & words) const;

    /// Calls `f(key, mapped)` for each cell from `cursor` on, until `f` has returned `max_rows` rows in total, and returns that total.
    template <typename Maps, typename F>
    size_t forEachCell(Cursor & cursor, size_t max_rows, F && f) const
    {
        return dispatchType([&]<Type TYPE>() { return forEachCellTyped<TYPE, Maps>(cursor, max_rows, std::forward<F>(f)); });
    }

    /// Like `forEachCell`, but the callback gets only the mapped value. `f(mapped)` returns a row count, and the table appends
    /// the key of the cell to `columns` that many times. `key_outputs[k]` is the position in `columns` of the `k`-th key column
    /// of the clause, if it is read. Throws `UNSUPPORTED_JOIN_KEYS` for a key type that cannot be recovered from the map, such
    /// as the hash of the keys.
    template <typename Maps, typename F>
    size_t readCells(
        Cursor & cursor, size_t max_rows, std::span<const std::optional<size_t>> key_outputs, MutableColumns & columns, F && f) const
    {
        switch (key_type)
        {
#define M(TYPE) \
    case Type::TYPE: \
        return readCellsTyped<Type::TYPE, Maps>(cursor, max_rows, key_outputs, columns, f);
            APPLY_FOR_JOIN_VARIANTS_LIMITED(M)
#undef M

            default:
                throwKeysNotRecoverable(key_type);
        }
    }

    template <typename Maps, typename F>
    void forEachMapped(F && f)
    {
        dispatchType([&]<Type TYPE>() { tableOf<TYPE, Maps>(*this).forEachMapped(std::forward<F>(f)); });
    }

    /// Moves the partitions of a `UInt8` or `UInt16` key into the direct-addressed map, publishes the cells of the other
    /// partitions, and computes the cell range of the single form, AMAC support and the Robin Hood summary. Call after the
    /// last `insert`.
    void freezeForProbing();

    bool shouldUseAmacLookup(HashJoinAmacMode mode) const
    {
        if (mode == HashJoinAmacMode::OFF)
            return false;
        if (mode == HashJoinAmacMode::ON)
            return amac_support != AmacSupport::Unsupported;
        return amac_support == AmacSupport::LargeTable;
    }

    /// Which partitions of the frozen table are in the Robin Hood mode. `None` for the single form, which has no such mode.
    JoinRobinHoodSummary robinHoodSummary() const { return robin_hood_summary; }
    /// Whether each bucket is in the Robin Hood mode, indexed by the bucket number.
    const bool * bucketIsRobinHood() const { return bucket_is_robin_hood.data(); }

    size_t bufferBytes() const;
    size_t bufferSizeInCells() const;
    size_t cellSize() const;
    /// Budget at least `cells` per partition, preserving larger buffers.
    size_t plannedCells(size_t cells) const;
    size_t largestBufferBytesBelow(size_t cells, size_t count) const;

    /// Both fields are zero unless probing replaces `UInt8` or `UInt16` partitions with a fixed map.
    struct FixedMapSize
    {
        size_t cells = 0;
        size_t bytes = 0;
    };
    FixedMapSize fixedMapSize() const;

    /// Replaces the map of a `key32` or `key64` table with a direct-addressed one if its keys span a small enough range. That
    /// map reads keys relative to the key range. Sets the key type and the key range of the table, and returns whether it did.
    bool tryConvertToFixedHashMap(bool is_signed);

    /// For a direct-addressed map, returns a function that tells which values of a column are keys of the map, for a
    /// `SharedFixedHashTableRuntimeFilter`. For any other map, returns an empty function.
    std::function<ColumnPtr(const ColumnWithTypeAndName &)> makeSharedRuntimeFilter(bool build_signed) const;

    /// The partitions and keys that `clearInParallel` splits. An `ASOF` cell owns a heap lookup, so a large `ASOF` map is worth
    /// clearing in parallel. Zero for any other map, and for the single form.
    struct ParallelClearWork
    {
        size_t partitions = 0;
        size_t keys = 0;
    };
    ParallelClearWork parallelClearWork() const;

    /// Clears the partitions of an `ASOF` map in `num_jobs` jobs and passes them to `schedule`.
    /// `schedule` must run them before the table is destroyed.
    void clearInParallel(size_t num_jobs, absl::FunctionRef<void(std::function<void()>)> schedule);

    /// Frees the maps. The table stays, so that a concurrent `keys` stays valid.
    void releaseMaps();

    /// The single form of the key type `TYPE`, which must be `type()`.
    template <Type TYPE, typename Maps>
    const JoinMapOf<TYPE, Maps> & mapOf() const
    {
        chassert(key_type == TYPE && !isPartitioned());
        const auto & table = tableOf<TYPE, Maps>(*this);
        if constexpr (is_join_map_forms<std::remove_cvref_t<decltype(table)>>)
            return *table.single;
        else
            return table;
    }

    /// Calls `f` with the form that the table has, single or partitioned. `TYPE` must be `type()`.
    template <Type TYPE, typename Maps, typename Self, typename F>
    ALWAYS_INLINE static decltype(auto) visitFormOf(Self & self, F && f)
    {
        chassert(self.key_type == TYPE);
        auto & table = tableOf<TYPE, Maps>(self);
        if constexpr (is_join_map_forms<std::remove_cvref_t<decltype(table)>>)
            return table.visit(std::forward<F>(f));
        else
            return std::forward<F>(f)(table);
    }
    template <Type TYPE, typename Maps, typename F>
    ALWAYS_INLINE decltype(auto) visitForm(F && f) const
    {
        return visitFormOf<TYPE, Maps>(*this, std::forward<F>(f));
    }

    /// Calls `f.template operator()<Maps>()` with the maps kind of the table.
    template <typename F>
    decltype(auto) dispatchMaps(F && f) const
    {
        return std::visit([&]<typename Maps>(const Maps &) -> decltype(auto) { return f.template operator()<Maps>(); }, maps);
    }

    /// Calls `f.template operator()<TYPE>()` with the key type of the table.
    template <typename F>
    decltype(auto) dispatchType(F && f) const
    {
        switch (key_type)
        {
#define M(TYPE) \
    case Type::TYPE: \
        return f.template operator()<Type::TYPE>();
            APPLY_FOR_JOIN_VARIANTS(M)
#undef M
        }
        UNREACHABLE();
    }

private:
    friend struct JoinPartitionedBuild::BuildTask;

    template <Type TYPE, typename Maps, typename Self>
    static auto & tableOf(Self & self)
    {
        return *std::get<Maps>(self.maps).template mapOf<TYPE>();
    }

    /// Gives `size` and `may_grow` to the form of the table, for `setRoundBucketSize` and `leaveRoundUnsized`.
    void setFormsRoundSize(const JoinRoundSize & size, bool may_grow);

    /// Switches the empty table to `2^partition_bits` partitions, which take `robin_hood_mode` and `growth_budget`. A
    /// `LowCardinality` key stays in the single form.
    void usePartitions(size_t partition_bits, RobinHoodMode robin_hood_mode, HashTableGrowthBudget * growth_budget);

    /// Moves the partitions of a `key8` or `key16` table into its direct-addressed single form.
    template <Type TYPE, typename Maps>
    void collapsePartitions(Maps & maps_);

    /// Calls `f(form)` with the form that the table has, single or partitioned, if its map was created.
    template <typename F>
    void visitStoredForm(F && f) const;

    [[noreturn]] static void throwKeysNotRecoverable(Type type);

    /// Does `insert` for the key type `TYPE`, which must be `type()`. Keys and row lists go to `arena`.
    template <Type TYPE, typename Maps>
    BuildResult insertTyped(
        const InsertSettings & settings,
        const InsertRows & rows,
        Arena & arena,
        absl::FunctionRef<void(size_t, bool)> add_bytes,
        absl::FunctionRef<bool(size_t)> reserve_arena);

    template <Type TYPE, typename Maps>
    size_t scanNotJoinedTyped(
        Cursor & cursor,
        size_t share,
        size_t num_shares,
        const JoinStuff::JoinUsedFlags & used_flags,
        size_t max_rows,
        PaddedPODArray<UInt64> & words) const;

    template <typename Iterator>
    struct PartitionCursor
    {
        size_t partition = 0;
        /// A default-constructed iterator marks a partition that the walk has not entered yet.
        Iterator it;
    };

    template <Type TYPE, typename Maps, typename F>
    size_t forEachCellTyped(Cursor & cursor, size_t max_rows, F && f) const
    {
        if (!std::get<Maps>(maps).template mapOf<TYPE>())
            return 0;
        return visitForm<TYPE, Maps>(
            [&]<typename Form>(const Form & form) -> size_t
            {
                size_t rows = 0;
                if constexpr (is_join_partitioned_view<Form>)
                {
                    using Iterator = typename Form::map_type::const_iterator;
                    if (!cursor.has_value())
                        cursor = std::make_any<PartitionCursor<Iterator>>();
                    auto & pc = std::any_cast<PartitionCursor<Iterator> &>(cursor);
                    for (; pc.partition < form.numPartitions(); ++pc.partition)
                    {
                        const auto * map = form.partitionOrNull(pc.partition);
                        if (!map)
                            continue;
                        if (pc.it == Iterator())
                            pc.it = map->begin();
                        for (auto end = map->end(); pc.it != end;)
                        {
                            rows += f(pc.it->getKey(), pc.it->getMapped());
                            ++pc.it;
                            if (rows >= max_rows)
                                return rows;
                        }
                        pc.it = Iterator();
                    }
                }
                else
                {
                    using Iterator = typename Form::const_iterator;
                    if (!cursor.has_value())
                        cursor = std::make_any<Iterator>(form.begin());
                    Iterator & it = std::any_cast<Iterator &>(cursor);
                    for (auto end = form.end(); it != end;)
                    {
                        rows += f(it->getKey(), it->getMapped());
                        ++it;
                        if (rows >= max_rows)
                            break;
                    }
                }
                return rows;
            });
    }

    template <Type TYPE, typename Maps>
    detail::KeyLayout makeKeyLayout(std::span<const std::optional<size_t>> key_outputs) const
    {
        using Map = JoinMapOf<TYPE, Maps>;
        using KeyGetter = typename KeyGetterForType<TYPE, std::remove_cvref_t<Map>>::Type;

        if (key_outputs.size() != key_sizes.size())
            throw Exception(
                ErrorCodes::LOGICAL_ERROR, "StorageJoin has {} key names but {} key sizes", key_outputs.size(), key_sizes.size());

        detail::KeyLayout layout;
        /// `key32` and `keys32` (likewise `key64` and `keys64`) share one map type, so `TYPE` chooses the key getter: only the
        /// `keysN` ones pack several key columns into the map key.
        if constexpr (detail::PacksKeysIntoBlob<KeyGetter>)
        {
            /// Aggregation reports the packed order the same way (`Aggregator.cpp`: `shuffleKeyColumns` feeding the sizes to
            /// `insertKeyIntoColumns`), so the two cannot disagree about the layout.
            std::vector<IColumn *> unused_columns(key_sizes.size(), nullptr);
            const auto order = detail::packedKeyOrder(key_sizes, KeyGetter::shuffleKeyColumns(unused_columns, key_sizes));

            size_t offset = 0;
            std::unordered_set<size_t> emitted;
            for (size_t slot : order)
            {
                /// A key name repeated in the engine arguments (`Join(ALL, INNER, a, a, b)`) occupies one slot per argument,
                /// all holding the same value, but has one output column.
                if (key_outputs[slot] && emitted.insert(*key_outputs[slot]).second)
                    layout.packed.push_back({*key_outputs[slot], offset, key_sizes[slot]});
                offset += key_sizes[slot];
            }

            if (offset > sizeof(typename Map::key_type))
                throw Exception(
                    ErrorCodes::LOGICAL_ERROR,
                    "StorageJoin keys occupy {} bytes but the map key holds {}",
                    offset,
                    sizeof(typename Map::key_type));
        }
        else
            layout.whole_key_pos = key_outputs[0];
        return layout;
    }

    template <Type TYPE, typename Maps, typename F>
    size_t readCellsTyped(
        Cursor & cursor, size_t max_rows, std::span<const std::optional<size_t>> key_outputs, MutableColumns & columns, F && f) const
    {
        const detail::KeyLayout layout = makeKeyLayout<TYPE, Maps>(key_outputs);
        return forEachCellTyped<TYPE, Maps>(
            cursor,
            max_rows,
            [&](const auto & key, const auto & mapped) -> size_t
            {
                const size_t rows = f(mapped);
                detail::insertKey(columns, layout, detail::keyBytes(key), rows);
                return rows;
            });
    }

    template <bool is_signed, typename Key, typename Maps>
    bool tryConvertToFixedHashMapImpl(Maps & maps_);

    template <Type TYPE, typename Maps>
    void sketchKeysTyped(const InsertRows & rows, JoinKeySketch & sketch) const;

    Type key_type;
    JoinKeyRange key_range;
    Sizes key_sizes;
    HashJoin::MapsVariant maps;
    /// One arena per build stream, for the strings of string keys and the nodes of the row ref lists. `Arena` is unsynchronized,
    /// and calls of one stream never overlap. Neither kind of allocation needs contiguity or rollback, so a key and its list can
    /// be in different arenas. The arenas are behind pointers so that `releaseArenas` can move them out and free them alone.
    std::vector<std::unique_ptr<Arena>> arenas;
    /// `Arena` frees chunks recursively. The minimum chunk size limits recursion depth in unchecked rounds.
    static constexpr size_t initial_arena_chunk_bytes = 4096;
    static constexpr size_t min_arena_chunk_bytes = 64 * 1024;
    static constexpr size_t max_arena_chunk_bytes = 4 * 1024 * 1024;
    size_t arena_chunk_bytes = 0;
    /// The fill above which a map that a round sized grows, unless it is in the Robin Hood mode.
    static constexpr size_t round_max_fill_percent = 75;
    /// 1 for the single form.
    size_t num_partitions = 1;
    /// When the maps switch to the Robin Hood mode.
    RobinHoodMode robin_hood_buckets = RobinHoodMode::Never;
    /// Set by `setRoundBucketSize` and `leaveRoundUnsized` while no insert runs.
    bool round_refuses_growth = false;
    std::atomic<size_t> num_keys = 0;
    enum class AmacSupport : uint8_t
    {
        Unsupported,
        SmallTable,
        LargeTable,
    };
    AmacSupport amac_support = AmacSupport::Unsupported;
    JoinRobinHoodSummary robin_hood_summary = JoinRobinHoodSummary::None;
    std::array<bool, NUM_HASH_TABLE_BUCKETS> bucket_is_robin_hood{};
};

}
