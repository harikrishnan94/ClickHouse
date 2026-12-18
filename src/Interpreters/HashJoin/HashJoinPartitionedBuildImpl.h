#pragma once

#include <DataTypes/NullableUtils.h>
#include <Interpreters/HashJoin/HashJoinPartitionedBuild.h>
#include <Interpreters/HashJoin/PartitionInsertRing.h>
#include <base/scope_guard.h>
#include <Common/HashTable/BucketPartitionedTable.h>
#include <Common/ProfileEvents.h>

#include <algorithm>
#include <limits>
#include <ranges>
#include <type_traits>

namespace ProfileEvents
{
extern const Event JoinPackedStringKeysInline;
extern const Event JoinPackedStringKeysHashed;
}

namespace DB::JoinPartitionedBuild
{
namespace detail
{

/// The caller zeroes this slice of the batch buffer. `packFixedBatchRange` would resize the whole buffer.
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

template <bool asof, typename Table, typename KeyGetter, typename Key>
void prepareAndCount(
    const BuildTask & task, const Table & map, InputBlock & block, BlockKeys<KeyGetter, Key> & source, UInt32 * counts)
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
    source.all_rows = selector.isContinuousRange() && !null_map && mask.getKind() == JoinCommon::JoinMask::Kind::AllTrue;

    const auto count = [&](size_t position, size_t row) ALWAYS_INLINE
    {
        const Key key = source.keyAt(row, arena);
        const size_t hash = map.hash(key);
        if constexpr (std::is_same_v<Key, std::string_view>)
            source.hashes[position] = hash;
        const auto partition = static_cast<UInt16>(getBucketOfKey<Table>(key, hash));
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
            const auto * skip = getter.skipOrAllSelected(buildRowSkipData(null_map, mask, getter.skip_buffer));
            if (!selector.isContinuousRange())
                skip = getter.skipUnlisted(selector.getIndexes().getData(), 0, mask.getSize(), skip);
            count_chunks([&](size_t begin, size_t end) { getter.buildKeys(begin, end, keys + begin, skip); });
        }
        else
        {
            std::conditional_t<asof, Sizes, const Sizes &> packed_sizes = sizes;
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
        if constexpr (requires { KeyGetter::forBuild(columns, sizes); })
            source.getter.emplace(KeyGetter::forBuild(columns, sizes));
        else
            source.getter.emplace(createJoinKeyGetter<KeyGetter, asof>(columns, sizes, task.table.keyRange()));
        count_range(0, rows);
    }
}

/// Different partitions can mark the same block concurrently.
ALWAYS_INLINE inline void markBlockReferenced(UInt8 * flags, UInt32 index)
{
    std::atomic_ref<UInt8> flag(flags[index]);
    if (!flag.load(std::memory_order_relaxed))
        flag.store(1, std::memory_order_relaxed);
}

struct InsertCounts
{
    bool all_values_unique = true;
    size_t inserted_keys = 0;
    size_t emplaced_keys = 0;
    size_t hashed_keys = 0;
};

template <HashJoin::Type type, typename Maps, Locator locator, typename Map>
bool insertRows(
    Map & map,
    const JoinGrowthStop & stop,
    const BuildTask & task,
    Arena & arena,
    const char * data,
    size_t rows,
    bool use_prefetch,
    bool use_ring,
    InsertCounts & counts)
{
    using Table = JoinMapOf<type, Maps>;
    using Key = typename Table::key_type;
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
        /// Fixed maps have no size counter. Walking their cells would race with other writers.
        if constexpr (is_partitioned_fixed_table<Map>)
            counted->inserted_keys += inserted;
        if constexpr (type == HashJoin::Type::two_level_key_packed_string || type == HashJoin::Type::key_packed_string)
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
            else if constexpr (!is_partitioned_fixed_table<Map>)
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
    if constexpr (!asof && !string_key && !is_partitioned_fixed_table<Map> && Table::NUM_BUCKETS > 1)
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
    using Table = JoinMapOf<type, Maps>;
    using Key = typename Table::key_type;
    static constexpr bool asof = std::is_same_v<Maps, HashJoin::MapsAsof>;
    using Record = KeyAndRowRef<Key, asof, locator>;

    BuildTask & task;
    Table & table;
    const size_t prefetch_threshold;
    Arena & arena = task.table.arena(task.worker);
    const size_t arena_before = arena.allocatedBytes();
    InsertCounts counts{};

    BatchOperations(BuildTask & task_, Table & table_, size_t prefetch_threshold_)
        : task(task_), table(table_), prefetch_threshold(prefetch_threshold_)
    {
    }

    void scatter(BuildWorker & worker, InputBatch & batch) override
    {
        using KeyGetter = typename KeyGetterForType<type, Table>::Type;
        using Source = BlockKeys<KeyGetter, Key>;
        VectorWithMemoryTracking<Source> sources(batch.blocks.size());
        PODArray<UInt16> partition_ids(batch.rows);
        PODArray<size_t> saved_hashes;
        PaddedPODArray<Key> prepared_keys;
        if constexpr (Record::string_key)
            saved_hashes.resize_exact(batch.rows);
        if constexpr (Source::prepared)
            prepared_keys.resize_exact(batch.source_rows);

        auto * partition_counts = worker.rows_per_partition.data();
        std::fill_n(partition_counts, Table::NUM_BUCKETS, 0);

        /// When `ASOF` skips null timestamps, keys use source rows and partition IDs use selector positions.
        size_t selected = 0;
        [[maybe_unused]] size_t source_rows = 0;
        auto blocks_and_keys = std::views::zip(batch.blocks, sources);
        for (auto && [block, source] : blocks_and_keys)
        {
            task.checkBeforeInsert();
            source.partitions = partition_ids.data() + selected;
            if constexpr (Record::string_key)
                source.hashes = saved_hashes.data() + selected;
            if constexpr (Source::prepared)
                source.keys = prepared_keys.data() + source_rows;
            prepareAndCount<asof>(task, table, block, source, partition_counts);
            selected += block.selector.size();
            source_rows += block.join_masks.front().getSize();
        }

        worker.allocateDestinations(batch);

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
                if constexpr (Record::string_key)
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

    /// Reserve arena growth for a prefix of the buffer. A single row may exceed the slice
    /// limit, but still needs a reservation. Zero tells the caller to spill the whole round.
    size_t reserveRows(const char * data, size_t rows) const
    {
        constexpr bool stores_lists = std::is_same_v<Maps, HashJoin::MapsAll>;
        if constexpr (!Record::string_key && !stores_lists)
            return rows;
        if (!task.settings.check_spill_budget)
            return rows;

        constexpr size_t node_bytes = stores_lists ? sizeof(RowRefList::Batch) + alignof(RowRefList::Batch) : 0;
        constexpr size_t allocations_per_row = stores_lists && Record::string_key ? 2 : 1;
        while (rows)
        {
            size_t bytes = rows * node_bytes;
            if constexpr (Record::string_key)
                for (size_t i = 0; i < rows; ++i)
                    bytes = JoinSpillBudget::add(bytes, Record::read(data + i * Record::bytes).key.size());
            const size_t growth = arena.estimateGrowthMemory(rows * allocations_per_row, bytes);
            if ((growth <= task.arena_slice_limit || rows == 1)
                && task.reserveArena(JoinSpillBudget::add(arena.allocatedBytes() - arena_before, growth)))
                return rows;
            rows /= 2;
        }
        return 0;
    }

    bool insert(const InsertBatch & batch) override
    {
        task.checkBeforeInsert();
        const size_t partition = batch.partition;
        auto & map = [&]() -> auto &
        {
            if constexpr (is_partitioned_fixed_table<Table>)
                return table;
            else
                return table.impls[partition];
        }();
        /// Charge the initial resize and later growth, even on a refusal or exception.
        const size_t old_bytes = map.getBufferSizeInBytes();
        SCOPE_EXIT({ task.addBytes(map.getBufferSizeInBytes() - old_bytes, /*buffers=*/true); });
        const JoinGrowthStop & stop = task.table.prepareBucket(map, partition);
        if (stop.growth_refused)
            return false;
        size_t keys_before = 0;
        if constexpr (!is_partitioned_fixed_table<Table>)
            keys_before = map.size();
        SCOPE_EXIT({
            if constexpr (!is_partitioned_fixed_table<Table>)
                counts.inserted_keys += map.size() - keys_before;
        });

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
    auto & map = HashJoinTable::typedMap<type, Maps>(table);
    BuildWorker build_worker(build, worker);

    /// Estimate a worker's cache footprint from this bucket's size and its share of the buckets.
    const size_t partitions_per_worker = (build.layout.partition_count + build.worker_count - 1) / build.worker_count;
    const size_t prefetch_threshold = getMinBytesForPrefetchInJoin() * 4 / 5 / partitions_per_worker;
    Operations operations(*this, map, prefetch_threshold);

    /// A worker reuses its arena reservation across all batches of this clause.
    SCOPE_EXIT({
        if (operations.counts.inserted_keys)
            table.num_keys.fetch_add(operations.counts.inserted_keys, std::memory_order_relaxed);
        addBytes(operations.arena.allocatedBytes() - operations.arena_before, /*buffers=*/false);
    });

    auto result = build_worker.run(*this, operations);
    const auto & counts = operations.counts;
    if constexpr (type == HashJoin::Type::two_level_key_packed_string || type == HashJoin::Type::key_packed_string)
    {
        ProfileEvents::increment(ProfileEvents::JoinPackedStringKeysInline, counts.emplaced_keys - counts.hashed_keys);
        ProfileEvents::increment(ProfileEvents::JoinPackedStringKeysHashed, counts.hashed_keys);
    }
    result.all_values_unique = counts.all_values_unique;
    return result;
}

}
