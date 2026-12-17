#pragma once

#include <DataTypes/NullableUtils.h>
#include <Interpreters/HashJoin/HashJoinPartitionedBuild.h>
#include <Interpreters/HashJoin/PartitionInsertRing.h>
#include <base/scope_guard.h>
#include <Common/ProfileEvents.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <ranges>

namespace ProfileEvents
{
extern const Event JoinPackedStringKeysInline;
extern const Event JoinPackedStringKeysHashed;
}

namespace DB::ErrorCodes
{
extern const int LOGICAL_ERROR;
}

namespace DB::JoinPartitionedBuild
{
namespace detail
{

/// `packFixedBatchRange` resizes its output. This batch already owns storage for all its blocks.
template <typename Key>
void packRange(const ColumnRawPtrs & columns, const Sizes & sizes, size_t begin, size_t end, Key * destination)
{
    size_t offset = 0;
    const auto pack = [&]<typename Value>()
    {
        for (size_t i = 0; i < sizes.size(); ++i)
        {
            if (sizes[i] != sizeof(Value))
                continue;
            const char * source = static_cast<const ColumnFixedSizeHelper *>(columns[i])->getRawDataBegin<sizeof(Value)>();
            auto * out = reinterpret_cast<Value *>(reinterpret_cast<char *>(destination) + offset);
            fillFixedBatch<Value, sizeof(Key) / sizeof(Value)>(end - begin, reinterpret_cast<const Value *>(source) + begin, out);
            offset += sizeof(Value);
        }
    };
    pack.template operator()<UInt128>();
    pack.template operator()<UInt64>();
    pack.template operator()<UInt32>();
    pack.template operator()<UInt16>();
    pack.template operator()<UInt8>();
}

constexpr UInt16 skip_partition = std::numeric_limits<UInt16>::max();

template <typename Partitioned, bool asof, typename KeyGetter, typename Key>
void prepareAndCount(const BuildTask & task, InputBlock & block, BlockKeys<KeyGetter, Key> & source, UInt32 * counts)
{
    const auto & selector = block.selector;
    const size_t rows = selector.size();
    if (!rows)
        return;
    ColumnRawPtrs columns;
    columns.reserve(task.key_names.size());
    for (const auto & name : task.key_names)
        columns.push_back(block.key_columns.at(name).get());

    std::optional<NullMapView> null_map;
    const ColumnPtr null_map_holder = extractNestedColumnsAndNullMap(columns, null_map);
    if constexpr (asof)
        source.asof_column = columns.back();
    const auto & mask = block.join_masks[task.clause];
    const auto & sizes = task.table.keySizes();
    Arena & arena = task.table.arena(task.worker);
    const unsigned shift = 32 - std::countr_zero(task.build.partition_count);
    source.all_rows = selector.isContinuousRange() && !null_map && mask.getKind() == JoinCommon::JoinMask::Kind::AllTrue;

    const auto count = [&](size_t position, size_t row) ALWAYS_INLINE
    {
        const size_t hash = typename Partitioned::hasher_type{}(source.keyAt(row, arena));
        if constexpr (std::is_same_v<Key, std::string_view>)
            source.hashes[position] = hash;
        const auto partition = static_cast<UInt16>(static_cast<UInt32>(hash) >> shift);
        source.partitions[position] = partition;
        ++counts[partition];
    };

    const auto count_range = [&](size_t first, size_t last)
    {
        if (source.all_rows)
        {
            const size_t begin = selector.getRange().first;
            for (size_t i = first; i < last; ++i)
                count(i, begin + i);
            return;
        }
        for (size_t i = first; i < last; ++i)
        {
            const size_t row = selector[i];
            const bool null_key = null_map && (*null_map)[row];
            if (null_key || mask.isRowFiltered(row))
            {
                block.skipped_null_key |= null_key;
                source.partitions[i] = skip_partition;
            }
            else
                count(i, row);
        }
    };

    if constexpr (BlockKeys<KeyGetter, Key>::prepared)
    {
        constexpr size_t chunk_rows = ColumnsHashing::Hash128InOrder::chunk_rows;
        Key * keys = source.keys;

        /// Limit the chunk by source rows. Selected rows can be far apart.
        const auto count_chunks = [&](auto && prepare)
        {
            for (size_t first = 0, last = 0; first < rows; first = last)
            {
                const size_t begin = selector[first];
                last = std::min(first + chunk_rows, rows);
                if (!selector.isContinuousRange() && selector[last - 1] >= begin + chunk_rows)
                {
                    last = first + 1;
                    while (last < rows && selector[last] < begin + chunk_rows)
                        ++last;
                }
                prepare(begin, selector[last - 1] + 1);
                count_range(first, last);
            }
        };

        if constexpr (PreparedKeyGetter<KeyGetter>)
        {
            auto getter = createJoinKeyGetter<KeyGetter, asof>(columns, sizes);
            const auto * skip = getter.skipOrAllSelected(nullptr);
            if (!selector.isContinuousRange())
                skip = getter.skipUnlisted(selector.getIndexes().getData(), 0, mask.getSize(), skip);
            count_chunks([&](size_t begin, size_t end) { getter.buildKeys(begin, end, keys + begin, skip); });
        }
        else
        {
            auto packed_sizes = sizes;
            if constexpr (asof)
                packed_sizes.pop_back();
            if (KeyGetter::usePreparedKeys(packed_sizes))
            {
                count_chunks(
                    [&](size_t begin, size_t end)
                    {
                        std::fill(keys + begin, keys + end, Key{});
                        packRange(columns, packed_sizes, begin, end, keys + begin);
                    });
            }
            else
            {
                auto getter = createJoinKeyGetter<KeyGetter, asof>(columns, sizes);
                count_chunks(
                    [&](size_t begin, size_t end)
                    {
                        for (size_t row = begin; row < end; ++row)
                            keys[row] = getter.getKeyHolder(row, arena);
                    });
            }
        }
    }
    else
    {
        source.getter.emplace(createJoinKeyGetter<KeyGetter, asof>(columns, sizes));
        count_range(0, rows);
    }
}

template <HashJoin::Type type, typename Maps, Locator locator>
void scatterBlocks(BuildWorker & worker, const BuildTask & task, InputBatch & batch)
{
    using Partitioned = JoinPartitionedFormOf<type, Maps>;
    using Key = typename Partitioned::key_type;
    using KeyGetter = typename KeyGetterForType<type, JoinMapOf<type, Maps>>::Type;
    constexpr bool asof = std::is_same_v<Maps, HashJoin::MapsAsof>;
    constexpr bool string_key = std::is_same_v<Key, std::string_view>;
    using Record = KeyAndRowRef<Key, asof, locator>;

    using Source = BlockKeys<KeyGetter, Key>;
    VectorWithMemoryTracking<Source> sources(batch.blocks.size());
    PODArray<UInt16> partition_ids(batch.rows);
    PODArray<size_t> saved_hashes;
    PaddedPODArray<Key> prepared_keys;
    if constexpr (string_key)
        saved_hashes.resize_exact(batch.rows);
    if constexpr (Source::prepared)
        prepared_keys.resize_exact(batch.source_rows);

    /// When `ASOF` skips null timestamps, keys use source rows and partition IDs use selector positions.
    auto * counts = worker.rows_per_partition.data();
    std::fill_n(counts, worker.build.partition_count, 0);
    size_t selected = 0;
    [[maybe_unused]] size_t source_rows = 0;
    auto blocks_and_keys = std::views::zip(batch.blocks, sources);
    for (auto && [block, source] : blocks_and_keys)
    {
        task.checkTimeLimit();
        source.partitions = partition_ids.data() + selected;
        if constexpr (string_key)
            source.hashes = saved_hashes.data() + selected;
        if constexpr (Source::prepared)
            source.keys = prepared_keys.data() + source_rows;
        prepareAndCount<Partitioned, asof>(task, block, source, counts);
        selected += block.selector.size();
        source_rows += block.join_masks.front().getSize();
    }

    worker.allocateDestinations(batch);

    Arena & arena = task.table.arena(task.worker);
    auto * cursors = worker.cursors.data();
    for (auto && [block, source] : blocks_and_keys)
    {
        const auto & selector = block.selector;
        const size_t rows = selector.size();
        const auto & partitions = source.partitions;
        [[maybe_unused]] const auto * hashes = source.hashes;

        const UInt32 block_no = block.block_no;
        const auto write_row = [&](size_t position, size_t row) ALWAYS_INLINE
        {
            auto & cursor = cursors[partitions[position]];
            Record record{.key = source.keyAt(row, arena), .row = RowRef(block_no, row)};
            if constexpr (string_key)
                record.hash = hashes[position];
            if constexpr (asof)
                record.asof_column = source.asof_column;
            record.write(cursor);
            cursor += Record::bytes;
        };
        if (source.all_rows)
        {
            const size_t first = selector.getRange().first;
            for (size_t i = 0; i < rows; ++i)
                write_row(i, first + i);
        }
        else
        {
            for (size_t i = 0; i < rows; ++i)
                if (partitions[i] != skip_partition)
                    write_row(i, selector[i]);
        }
    }

    worker.publishDestinations();
}

/// Different partitions can mark the same block concurrently. They all store 1.
ALWAYS_INLINE inline void markBlockReferenced(UInt8 * flags, UInt32 index)
{
    std::atomic_ref<UInt8> flag(flags[index]);
    if (!flag.load(std::memory_order_relaxed))
        flag.store(1, std::memory_order_relaxed);
}

struct InsertCounts
{
    bool all_values_unique = true;
    size_t emplaced_keys = 0;
    size_t hashed_keys = 0;
};

template <HashJoin::Type type, typename Maps, Locator locator>
bool insertRows(
    typename JoinPartitionedFormOf<type, Maps>::map_type & map,
    const JoinGrowthStop & stop,
    const BuildTask & task,
    Arena & arena,
    const char * data,
    size_t rows,
    bool use_prefetch,
    bool use_ring,
    InsertCounts & counts)
{
    using Partitioned = JoinPartitionedFormOf<type, Maps>;
    using Map = typename Partitioned::map_type;
    using Key = typename Partitioned::key_type;
    using Mapped = typename Maps::MappedType;
    constexpr bool asof = std::is_same_v<Maps, HashJoin::MapsAsof>;
    constexpr bool string_key = std::is_same_v<Key, std::string_view>;
    using Record = KeyAndRowRef<Key, asof, locator>;
    const auto record_at = [data](size_t i) ALWAYS_INLINE { return Record::read(data + i * Record::bytes); };
    const auto key_at = [record_at](size_t i) ALWAYS_INLINE { return record_at(i).key; };
    [[maybe_unused]] const bool take_last = task.settings.any_take_last_row;
    [[maybe_unused]] const UInt32 first_block_no = task.build.first_block_no;
    [[maybe_unused]] UInt8 * const referenced_blocks = task.build.referenced_blocks.data();
    [[maybe_unused]] Arena * const pool = &arena;
    [[maybe_unused]] InsertCounts * const counted = &counts;
    [[maybe_unused]] const auto * asof_settings = &task.settings;
    const auto store = [=](size_t i, typename Map::LookupResult cell, bool inserted) ALWAYS_INLINE
    {
        if constexpr (type == HashJoin::Type::key_packed_string)
        {
            ++counted->emplaced_keys;
            counted->hashed_keys += (key_at(i).items[1] & PackedStringJoinKey::hashed_flag) != 0;
        }

        if constexpr (asof)
        {
            const auto record = record_at(i);
            Mapped * time_series = &cell->getMapped();
            if (inserted)
            {
                time_series = new (time_series) Mapped();
                *time_series = createAsofRowRef(*asof_settings->asof_type, asof_settings->asof_inequality);
            }
            (*time_series)->insert(*record.asof_column, record.row.blockNo(), record.row.rowNo());
        }
        else if constexpr (std::is_same_v<Maps, HashJoin::MapsOne>)
        {
            if (inserted || take_last)
            {
                const RowRef row = record_at(i).row;
                new (&cell->getMapped()) Mapped(row);
                markBlockReferenced(referenced_blocks, row.blockNo() - first_block_no);
            }
        }
        else if constexpr (std::is_same_v<Maps, HashJoin::MapsAll>)
        {
            const RowRef row = record_at(i).row;
            if (inserted)
                new (&cell->getMapped()) Mapped(row.blockNo(), row.rowNo());
            else
            {
                cell->getMapped().insert(row.encode(), *pool);
                counted->all_values_unique = false;
            }
        }
        else
        {
            static_assert(std::is_same_v<Maps, HashJoin::MapsSet>);
            if constexpr (locator == Locator::Block)
                if (inserted)
                    markBlockReferenced(referenced_blocks, record_at(i).row.blockNo() - first_block_no);
        }
    };

    auto prefetcher = makeJoinPrefetcher(
        use_prefetch,
        rows,
        [&](size_t i) ALWAYS_INLINE
        {
            if constexpr (string_key)
                map.prefetchByHash(record_at(i).hash);
            else
                map.prefetchByHash(map.hash(key_at(i)));
        });
    const bool refuses = stop.growth_disabled;
    const auto emplace_row = [&](size_t i) ALWAYS_INLINE
    {
        prefetcher.prefetchAt(i);
        typename Map::LookupResult cell;
        bool inserted = false;
        if constexpr (string_key)
        {
            const Record record = record_at(i);
            ArenaKeyHolder holder(record.key, arena);
            map.emplace(holder, cell, inserted, record.hash);
        }
        else
        {
            const Key key = key_at(i);
            map.emplace(key, cell, inserted, map.hash(key));
        }
        store(i, cell, inserted);
        return !(inserted && refuses && stop.growth_refused);
    };

    size_t position = 0;
    if constexpr (!asof && !string_key)
        if (use_ring && !insertWithRing(map, position, rows, key_at, store, emplace_row))
            return false;
    for (; position < rows; ++position)
        if (!emplace_row(position))
            return false;
    return true;
}

template <HashJoin::Type type, typename Maps, Locator locator>
struct BatchOperations final : BuildWorker::Operations
{
    using Partitioned = JoinPartitionedFormOf<type, Maps>;
    using Map = typename Partitioned::map_type;
    using Record = KeyAndRowRef<typename Partitioned::key_type, std::is_same_v<Maps, HashJoin::MapsAsof>, locator>;

    BuildTask & task;
    Partitioned & view;
    const size_t prefetch_threshold;
    Arena & arena = task.table.arena(task.worker);
    const size_t arena_before = arena.allocatedBytes();
    size_t inserted_keys = 0;
    InsertCounts counts{};

    BatchOperations(BuildTask & task_, Partitioned & view_, size_t prefetch_threshold_)
        : task(task_), view(view_), prefetch_threshold(prefetch_threshold_)
    {
    }

    void scatter(BuildWorker & worker, InputBatch & batch) override
    {
        scatterBlocks<type, Maps, locator>(worker, task, batch);
    }

    /// Return the prefix that fits the worker's arena reservation, or zero on refusal.
    size_t reserveRows(const char * data, size_t rows) const
    {
        if constexpr (Record::string_key || std::is_same_v<Maps, HashJoin::MapsAll>)
        {
            if (task.settings.check_spill_budget)
            {
                const auto key_size = [&](size_t i) -> std::optional<size_t>
                {
                    if constexpr (Record::string_key)
                        return Record::read(data + i * Record::bytes).key.size();
                    return 0;
                };
                return reserveJoinArenaRows<Maps, Record::string_key>(
                    arena,
                    arena_before,
                    rows,
                    task.arena_slice_limit,
                    /*filtered=*/false,
                    key_size,
                    [&](size_t bytes) { return task.reserveArena(bytes); });
            }
        }
        return rows;
    }

    bool insert(const InsertBatch & batch) override
    {
        task.checkTimeLimit();
        const size_t partition = batch.partition;
        const JoinGrowthStop & stop = view.growthStop(partition);
        if (stop.growth_refused)
            return false;

        /// Charge the first allocation and any growth before a refusal or exception.
        const Map * previous = view.partitionOrNull(partition);
        const size_t old_bytes = previous ? previous->getBufferSizeInBytes() : 0;
        SCOPE_EXIT({
            const Map * current = view.partitionOrNull(partition);
            if (current)
                task.addBytes(current->getBufferSizeInBytes() - old_bytes, /*buffers=*/true);
        });
        auto & map = view.partitionForInsert(partition);
        const size_t keys_before = map.size();
        SCOPE_EXIT({ inserted_keys += map.size() - keys_before; });

        const bool prefetch = task.settings.enable_software_prefetch && map.getBufferSizeInBytes() > prefetch_threshold;
        const bool use_ring = prefetch && batch.rows >= insert_ring_min_rows;
        for (Buffer * buffer = batch.first; buffer != batch.past_last; buffer = buffer->next)
        {
            size_t limit = max_insert_rows;
            for (size_t begin = 0; begin < buffer->row_count;)
            {
                const char * data = buffer->data() + begin * Record::bytes;
                const size_t rows = reserveRows(data, std::min<size_t>(buffer->row_count - begin, limit));
                if (!rows || !insertRows<type, Maps, locator>(map, stop, task, arena, data, rows, prefetch, use_ring, counts))
                    return false;
                if (task.build.stopped())
                    return true;

                begin += rows;
                /// Bound rescans of string lengths when only a short prefix fits.
                limit = std::min(max_insert_rows, 2 * rows);
            }
        }
        return true;
    }
};

}

template <typename Maps>
BuildResult BuildTask::run()
{
    return table.dispatchType(
        [&]<HashJoin::Type type>() -> BuildResult
        {
            if constexpr (std::is_void_v<JoinPartitionedFormOf<type, Maps>>)
                throw Exception(ErrorCodes::LOGICAL_ERROR, "Cannot build partitions for a single join map");
            else
                return withLocator<Maps>(
                    settings.must_keep_right_blocks,
                    [&]<Locator locator>() { return runTyped<type, Maps, locator>(); });
        });
}

template <HashJoin::Type type, typename Maps, Locator locator>
BuildResult BuildTask::runTyped()
{
    using Operations = detail::BatchOperations<type, Maps, locator>;
    chassert(Operations::Record::bytes == build.layout.record_bytes);
    auto & view = *HashJoinTable::tableOf<type, Maps>(table).partitioned;
    BuildWorker build_worker(build, worker);

    /// Apply the L2 fraction from `choosePartitionCount` to the worker's share of partitions.
    const size_t partitions_per_worker = (build.partition_count + build.worker_count - 1) / build.worker_count;
    const size_t prefetch_threshold = getMinBytesForPrefetchInJoin() * 4 / 5 / partitions_per_worker;
    Operations operations(*this, view, prefetch_threshold);

    /// A worker reuses its arena reservation across all batches of this clause.
    SCOPE_EXIT({
        if (operations.inserted_keys)
            table.num_keys.fetch_add(operations.inserted_keys, std::memory_order_relaxed);
        addBytes(operations.arena.allocatedBytes() - operations.arena_before, /*buffers=*/false);
    });

    auto result = build_worker.run(*this, operations);
    const auto & counts = operations.counts;
    if constexpr (type == HashJoin::Type::key_packed_string)
    {
        ProfileEvents::increment(ProfileEvents::JoinPackedStringKeysInline, counts.emplaced_keys - counts.hashed_keys);
        ProfileEvents::increment(ProfileEvents::JoinPackedStringKeysHashed, counts.hashed_keys);
    }
    result.all_values_unique = counts.all_values_unique;
    return result;
}

}
