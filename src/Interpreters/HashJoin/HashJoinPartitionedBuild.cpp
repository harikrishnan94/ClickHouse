#include <Interpreters/HashJoin/HashJoinPartitionedBuild.h>

#include <base/scope_guard.h>
#include <Common/AllocatorWithMemoryTracking.h>
#include <Common/Exception.h>

#include <algorithm>
#include <bit>
#include <new>
#include <utility>

namespace DB::ErrorCodes
{
extern const int LOGICAL_ERROR;
}

namespace DB::JoinPartitionedBuild
{
namespace
{
constexpr size_t scatter_bytes_per_partition = 2 * 4096;
constexpr size_t preferred_insert_bytes = 64 * 1024;
}

/// Only this worker may write the partition until it releases all the buffers or unwinds.
struct PartitionToInsert
{
    SharedBuild & build;
    size_t index;
    Buffer * first;

    PartitionToInsert(SharedBuild & build_, size_t index_, Buffer * first_) noexcept
        : build(build_)
        , index(index_)
        , first(first_)
    {
    }
    PartitionToInsert(const PartitionToInsert &) = delete;
    ~PartitionToInsert();

    [[nodiscard]] InsertBatch frontBatch() const noexcept;
};

BuildResult BuildWorker::run(const BuildTask & task, Operations & operations)
{
    for (;;)
    {
        auto input = claimInputBatch();

        /// Insert while waiting for space, then drain what other workers publish after we run out of blocks.
        while (!input || !build.tryReserveOutput(input->reserved_output_bytes))
        {
            if (build.stopped())
                return {};

            if (auto partition = takeReadyPartition())
            {
                while (partition->first && !build.stopped())
                {
                    const auto batch = partition->frontBatch();
                    if (!operations.insert(batch) || (task.settings.check_spill_budget && task.exhausted()))
                        return {.capacity_limit_reached = true};
                    build.freeBefore(partition->first, batch.past_last);
                }
            }
            else if (input)
                waitForSpaceOrPartition(input->reserved_output_bytes);
            else if (!build.waitForMorePartitions())
                return {};
        }

        /// Skipped rows and empty partitions need less than the pre-histogram bound.
        SCOPE_EXIT({ build.releaseOutput(input->reserved_output_bytes); });
        if (build.stopped())
            return {};
        operations.scatter(*this, *input);
        build.finishScattering(input->blocks.size());
    }
}

std::optional<InputBatch> BuildWorker::claimInputBatch()
{
    const auto & layout = build.layout;
    const size_t per_worker_bytes = build.output_capacity / build.worker_count;
    size_t first = build.next_block.load(std::memory_order_relaxed);
    while (first < build.blocks.size() && !build.stopped())
    {
        InputBatch batch;
        size_t retained_bytes = 0;
        size_t end = first;
        while (end < build.blocks.size() && end - first < build.max_blocks_per_batch)
        {
            const auto & block = build.blocks[end];
            const size_t rows = block.selector.size();
            const size_t source_rows = block.join_masks.front().getSize();
            const size_t retained = retained_bytes + layout.retainedBytes(rows, source_rows);
            const size_t output = layout.maxOutputBytes(batch.rows + rows);

            /// Only the first block can borrow another worker's share. The plan checked that
            /// even the largest block fits. Counts in the histogram must fit in `UInt32`.
            if (end != first
                && (output > per_worker_bytes || retained > build.retained_bytes_per_worker
                    || batch.rows + rows > std::numeric_limits<UInt32>::max()))
                break;
            batch.rows += rows;
            batch.source_rows += source_rows;
            retained_bytes = retained;
            batch.reserved_output_bytes = output;
            ++end;
        }
        if (build.next_block.compare_exchange_weak(first, end, std::memory_order_relaxed))
        {
            batch.blocks = std::span(build.blocks).subspan(first, end - first);
            return batch;
        }
    }
    return std::nullopt;
}

void BuildWorker::allocateDestinations(InputBatch & batch)
{
    for (size_t partition = 0; partition < build.layout.partition_count; ++partition)
    {
        const UInt32 rows = rows_per_partition[partition];
        if (!rows)
            continue;

        const size_t bytes = build.layout.bufferBytes(rows);
        if (bytes > batch.reserved_output_bytes)
            throw Exception(ErrorCodes::LOGICAL_ERROR, "Scatter buffer requires {} bytes, reserved {}", bytes, batch.reserved_output_bytes);
        auto * buffer = new (allocateWithMemoryTracking(bytes, 0)) Buffer{nullptr, rows};
        batch.reserved_output_bytes -= bytes;
        destinations[partition] = buffer;
        cursors[partition] = buffer->data();
        destination_masks[build.lockFor(partition)] |= build.bitFor(partition);
    }
}

constexpr unsigned HAS_READY_PARTITION = 1;
constexpr unsigned HAS_FULL_BATCH = 2;

size_t SharedBuild::firstPartition(size_t lock_index, PartitionMask mask) const noexcept
{
    return lock_index + queue_lock_count * static_cast<size_t>(std::countr_zero(mask));
}

void SharedBuild::updateReadyBits(size_t partition) noexcept
{
    const auto & queue = queues[partition];
    auto & queues_under_lock = queue_locks[lockFor(partition)];
    const PartitionMask bit = bitFor(partition);

    queues_under_lock.ready &= ~bit;
    queues_under_lock.ready_for_full_batch &= ~bit;
    if (queue.has_writer || !queue.first)
        return;

    queues_under_lock.ready |= bit;
    if (queue.rows >= preferred_insert_rows)
        queues_under_lock.ready_for_full_batch |= bit;
}

void SharedBuild::publishStatusAndUnlock(size_t lock_index, std::unique_lock<std::mutex> & lock)
{
    auto & queues_under_lock = queue_locks[lock_index];
    unsigned status = 0;
    if (queues_under_lock.ready)
        status |= HAS_READY_PARTITION;
    if (queues_under_lock.ready_for_full_batch)
        status |= HAS_FULL_BATCH;

    const unsigned previous = queues_under_lock.previous_status;
    if (previous != status)
    {
        queues_under_lock.previous_status = status;
        queue_status[lock_index].store(status);
    }

    lock.unlock();
    if (!previous && status)
        wakeup.notify();
}

void BuildWorker::publishDestinations()
{
    for (size_t offset = 0; offset < build.queue_lock_count; ++offset)
    {
        const size_t lock_index = (worker_index + offset) % build.queue_lock_count;
        PartitionMask partitions = destination_masks[lock_index];
        if (!partitions)
            continue;

        std::unique_lock lock(build.queue_locks[lock_index].mutex);
        while (partitions)
        {
            const size_t partition = build.firstPartition(lock_index, partitions);
            build.queues[partition].append(std::exchange(destinations[partition], nullptr));
            build.updateReadyBits(partition);
            partitions &= partitions - 1;
        }
        destination_masks[lock_index] = 0;
        build.publishStatusAndUnlock(lock_index, lock);
    }
}

std::optional<size_t> BuildWorker::chooseQueueLock() const
{
    std::optional<size_t> first_full_batch;
    std::optional<size_t> first_preferred;
    std::optional<size_t> first_available;

    /// Prefer full batches. Break ties by worker index so workers try different locks.
    for (size_t offset = 0; offset < build.queue_lock_count; ++offset)
    {
        const size_t lock_index = (start_search_at + offset) % build.queue_lock_count;
        const unsigned status = build.queue_status[lock_index].load();
        if (!(status & HAS_READY_PARTITION))
            continue;

        const bool preferred = lock_index % build.worker_count == worker_index;
        const bool full_batch = status & HAS_FULL_BATCH;
        if (preferred && full_batch)
            return lock_index;
        if (full_batch && !first_full_batch)
            first_full_batch = lock_index;
        if (preferred && !first_preferred)
            first_preferred = lock_index;
        if (!first_available)
            first_available = lock_index;
    }

    if (first_full_batch)
        return first_full_batch;
    if (first_preferred)
        return first_preferred;
    return first_available;
}

std::optional<PartitionToInsert> BuildWorker::takeReadyPartition()
{
    if (build.stopped())
        return std::nullopt;

    const auto chosen = chooseQueueLock();
    if (!chosen)
        return std::nullopt;

    auto & queues_under_lock = build.queue_locks[*chosen];
    std::unique_lock lock(queues_under_lock.mutex);
    const auto ready = queues_under_lock.ready_for_full_batch ? queues_under_lock.ready_for_full_batch : queues_under_lock.ready;
    if (!ready)
        return std::nullopt; /// Another thread got there first. Both wait paths recheck.

    const size_t partition = build.firstPartition(*chosen, ready);
    auto & queue = build.queues[partition];
    Buffer * first = queue.first;
    queue = {.has_writer = true};
    build.updateReadyBits(partition);
    start_search_at = (*chosen + 1) % build.queue_lock_count;
    build.publishStatusAndUnlock(*chosen, lock);

    return std::optional<PartitionToInsert>(std::in_place, build, partition, first);
}

PartitionToInsert::~PartitionToInsert()
{
    if (first)
    {
        build.stop();
        build.freeBefore(first, nullptr);
        return;
    }
    if (build.stopped())
        return;

    const size_t lock_index = build.lockFor(index);
    std::unique_lock lock(build.queue_locks[lock_index].mutex);
    build.queues[index].has_writer = false;
    build.updateReadyBits(index);
    build.publishStatusAndUnlock(lock_index, lock);
}

namespace
{
/// Register under the notifier's mutex and recheck the predicate before sleeping to avoid a lost wakeup.
struct WaitingWorker
{
    Wakeup & wakeup;
    std::unique_lock<std::mutex> lock;

    explicit WaitingWorker(Wakeup & wakeup_)
        : wakeup(wakeup_)
        , lock(wakeup.mutex)
    {
        wakeup.waiting_workers.fetch_add(1);
    }

    ~WaitingWorker() { wakeup.waiting_workers.fetch_sub(1); }
};
}

bool SharedBuild::hasReadyPartition() const
{
    for (size_t lock_index = 0; lock_index < queue_lock_count; ++lock_index)
        if (queue_status[lock_index].load() & HAS_READY_PARTITION)
            return true;
    return false;
}

void BuildWorker::waitForSpaceOrPartition(size_t bytes_needed)
{
    const auto can_continue
        = [&] { return build.stopped() || build.available_output_bytes.load() >= bytes_needed || build.hasReadyPartition(); };

    WaitingWorker waiting(build.wakeup);
    build.wakeup.work_or_space_available.wait(waiting.lock, can_continue);
}

void SharedBuild::finishScattering(size_t blocks_scattered)
{
    if (blocks_scattered && unpublished_blocks.fetch_sub(blocks_scattered) == blocks_scattered)
        wakeup.notify();
}

bool SharedBuild::waitForMorePartitions()
{
    WaitingWorker waiting(wakeup);
    while (!stopped())
    {
        /// Read the count first. The final worker publishes its buffers before reaching zero.
        const bool all_blocks_published = unpublished_blocks.load() == 0;
        if (hasReadyPartition())
            return true;
        if (all_blocks_published)
            return false;
        wakeup.work_or_space_available.wait(waiting.lock);
    }
    return false;
}

void Wakeup::notify()
{
    if (waiting_workers.load() != 0)
    {
        std::lock_guard lock(mutex);
        work_or_space_available.notify_all();
    }
}

void SharedBuild::stop() noexcept
{
    stop_requested.store(true);
    wakeup.notify();
}

void PartitionQueue::append(Buffer * buffer) noexcept
{
    if (last)
        last->next = buffer;
    else
        first = buffer;
    last = buffer;
    rows += buffer->row_count;
}

void SharedBuild::freeBefore(Buffer *& first, Buffer * past_last) noexcept
{
    size_t freed_bytes = 0;
    while (first != past_last)
    {
        Buffer * buffer = first;
        first = buffer->next;
        freed_bytes += freeBuffer(buffer);
    }
    releaseOutput(freed_bytes);
}

InsertBatch PartitionToInsert::frontBatch() const noexcept
{
    chassert(first);
    size_t batch_rows = 0;
    Buffer * past_last = first;
    do
    {
        batch_rows += past_last->row_count;
        past_last = past_last->next;
    } while (past_last && batch_rows < build.preferred_insert_rows);

    return {index, first, past_last, batch_rows};
}

size_t SharedBuild::freeBuffer(Buffer * buffer) const noexcept
{
    const size_t bytes = layout.bufferBytes(buffer->row_count);
    deallocateWithMemoryTracking(buffer, bytes);
    return bytes;
}

bool SharedBuild::tryReserveOutput(size_t bytes) noexcept
{
    size_t available = available_output_bytes.load();
    while (available >= bytes)
    {
        if (available_output_bytes.compare_exchange_weak(available, available - bytes))
            return true;
    }
    return false;
}

void SharedBuild::releaseOutput(size_t bytes) noexcept
{
    if (bytes)
    {
        available_output_bytes.fetch_add(bytes);
        wakeup.notify();
    }
}

namespace
{
Layout layoutOf(const HashJoinTable & table, size_t key_columns, bool keep_blocks)
{
    return table.dispatchMaps(
        [&]<typename Maps>
        {
            return table.dispatchType(
                [&]<HashJoin::Type type>() -> Layout
                {
                    using Map = JoinMapOf<type, Maps>;
                    using Key = typename Map::key_type;
                    const size_t record_bytes = withLocator<Maps>(
                        keep_blocks,
                        []<Locator locator>()
                        {
                            using Record = KeyAndRowRef<Key, std::is_same_v<Maps, HashJoin::MapsAsof>, locator>;
                            return Record::bytes;
                        });
                    using KeyGetter = typename KeyGetterForType<type, Map>::Type;
                    using Source = BlockKeys<KeyGetter, Key>;
                    return {
                        .partition_count = Map::NUM_BUCKETS,
                        .record_bytes = record_bytes,
                        .saved_hash_bytes = std::is_same_v<Key, std::string_view> ? sizeof(size_t) : 0,
                        .prepared_key_bytes = Source::prepared ? sizeof(Key) : 0,
                        .key_columns = key_columns,
                        .block_bytes = sizeof(Source),
                        .needs_skip_map = PreparedKeyGetter<KeyGetter>};
                });
        });
}
}

size_t Layout::retainedBytes(size_t rows, size_t source_rows) const
{
    const size_t routes = rows * (sizeof(UInt16) + saved_hash_bytes);
    const size_t keys = prepared_key_bytes ? source_rows * prepared_key_bytes + 128 : 0;
    return block_bytes + routes + keys;
}

size_t Layout::temporaryBytes(size_t source_rows) const
{
    /// Sparse selections can need two skip maps alongside the merged null map.
    const size_t mask_bytes = std::bit_ceil(source_rows + 128);
    return key_columns * 128 + (needs_skip_map ? 3 : 1) * mask_bytes + hash_scratch_bytes;
}

size_t Layout::bufferBytes(size_t rows) const
{
    return sizeof(Buffer) + rows * record_bytes;
}

size_t Layout::maxOutputBytes(size_t rows) const
{
    return rows * record_bytes + std::min(rows, partition_count) * sizeof(Buffer);
}

Plan::Plan(const HashJoinTable & table, size_t workers, size_t block_count_, size_t key_columns, bool keep_blocks)
    : layout(layoutOf(table, key_columns, keep_blocks))
    , worker_count(std::min(workers, layout.partition_count))
    , block_count(block_count_)
    , track_referenced_blocks(table.holds<HashJoin::MapsOne>() || table.holds<HashJoin::MapsSet>())
{
}

void Plan::addBlock(UInt32 block_no, size_t rows, size_t source_rows)
{
    first_block_no = std::min(first_block_no, block_no);
    last_block_no = std::max(last_block_no, block_no);
    const size_t output = layout.maxOutputBytes(rows);
    largest_output_bytes = std::max(largest_output_bytes, output);
    total_output_bytes = JoinSpillBudget::add(total_output_bytes, output);

    const size_t retained = layout.retainedBytes(rows, source_rows);
    largest_retained_bytes = std::max(largest_retained_bytes, retained);
    total_retained_bytes = JoinSpillBudget::add(total_retained_bytes, retained);
    temporary_bytes_per_worker = std::max(temporary_bytes_per_worker, layout.temporaryBytes(source_rows));
}

size_t Plan::queueLockCount(size_t workers) const
{
    return std::max(workers, (layout.partition_count + 63) / 64);
}

size_t Plan::fixedBytes(size_t workers, size_t retained_per_worker) const
{
    const size_t locks = queueLockCount(workers);
    const size_t per_partition = sizeof(UInt32) + sizeof(char *) + sizeof(Buffer *);
    const size_t per_worker = layout.partition_count * per_partition + locks * sizeof(PartitionMask);
    const size_t queues = layout.partition_count * sizeof(PartitionQueue) + locks * (sizeof(QueueLock) + sizeof(std::atomic<unsigned>));
    const size_t marks = referencedBlockCount() * sizeof(UInt8);
    const size_t metadata = sizeof(SharedBuild) + block_count * sizeof(InputBlock) + marks + queues + workers * per_worker;
    const size_t retained = std::min(total_retained_bytes, JoinSpillBudget::mul(workers, retained_per_worker));
    const size_t scratch = JoinSpillBudget::add(retained, JoinSpillBudget::mul(workers, temporary_bytes_per_worker));
    return JoinSpillBudget::add(metadata, scratch);
}

size_t Plan::minimumBytes() const
{
    return JoinSpillBudget::add(fixedBytes(1, largest_retained_bytes), largest_output_bytes);
}

size_t Plan::bytes() const
{
    return JoinSpillBudget::add(fixedBytes(worker_count, retained_bytes_per_worker), output_capacity);
}

void Plan::useSingleBlocks(size_t query_room)
{
    max_blocks_per_batch = 1;
    retained_bytes_per_worker = largest_retained_bytes;
    /// The query pays for the same one-block working set with or without a spill threshold.
    /// Share output space before reducing the number of workers. A worker must fit a whole block.
    size_t fixed = fixedBytes(worker_count, largest_retained_bytes);
    while (worker_count > 1 && JoinSpillBudget::add(fixed, largest_output_bytes) > query_room)
        fixed = fixedBytes(--worker_count, largest_retained_bytes);
    const size_t available = query_room > fixed ? query_room - fixed : 0;
    const size_t single_blocks = JoinSpillBudget::mul(worker_count, largest_output_bytes);
    output_capacity = std::min({total_output_bytes, single_blocks, std::max(available, largest_output_bytes)});
}

size_t Plan::extendForBatching(size_t available, size_t cell_bytes)
{
    const size_t target = std::max(worker_count * layout.partition_count * scatter_bytes_per_partition, cell_bytes / 5);
    const size_t minimum = bytes();
    const size_t limit = JoinSpillBudget::add(minimum, available);
    size_t upper = std::min({total_output_bytes, target, limit});
    if (!available || upper <= output_capacity || block_count / worker_count < 2)
        return 0;

    /// Keys and routing information stay live for a whole batch. Charge their growth along with the extra output.
    const auto retained = [&](size_t output)
    {
        const size_t rows = output / worker_count / layout.record_bytes;
        return std::max(largest_retained_bytes, layout.retainedBytes(rows, rows));
    };
    const auto fits = [&](size_t output) { return fixedBytes(worker_count, retained(output)) <= limit - output; };
    if (!fits(upper))
    {
        size_t lower = output_capacity;
        while (lower < upper)
        {
            const size_t mid = lower + (upper - lower) / 2 + 1;
            if (fits(mid))
                lower = mid;
            else
                upper = mid - 1;
        }
    }
    if (upper <= output_capacity)
        return 0;

    output_capacity = upper;
    retained_bytes_per_worker = retained(upper);
    max_blocks_per_batch = block_count / worker_count;
    return bytes() - minimum;
}

SharedBuild::SharedBuild(const Plan & plan, const std::atomic<bool> & cancelled_, Wakeup & wakeup_)
    : layout(plan.layout)
    , queue_lock_count(plan.queueLockCount(plan.worker_count))
    , worker_count(plan.worker_count)
    , max_blocks_per_batch(plan.max_blocks_per_batch)
    , preferred_insert_rows((preferred_insert_bytes + layout.record_bytes - 1) / layout.record_bytes)
    , retained_bytes_per_worker(plan.retained_bytes_per_worker)
    , output_capacity(plan.output_capacity)
    , queues(layout.partition_count)
    , queue_locks(queue_lock_count)
    , queue_status(queue_lock_count)
    , first_block_no(plan.first_block_no)
    , referenced_blocks(plan.referencedBlockCount())
    , unpublished_blocks(plan.block_count)
    , available_output_bytes(output_capacity)
    , cancelled(cancelled_)
    , wakeup(wakeup_)
{
    blocks.reserve(plan.block_count);
}

SharedBuild::~SharedBuild()
{
    for (auto & queue : queues)
        freeBefore(queue.first, nullptr);
    chassert(available_output_bytes.load() == output_capacity);
}

BuildWorker::BuildWorker(SharedBuild & build_, size_t worker_index_)
    : build(build_)
    , worker_index(worker_index_)
    , start_search_at(worker_index)
    , rows_per_partition(build.layout.partition_count)
    , cursors(build.layout.partition_count)
    , destinations(build.layout.partition_count)
    , destination_masks(build.queue_lock_count)
{
}

BuildWorker::~BuildWorker()
{
    for (auto * buffer : destinations)
        if (buffer)
            build.releaseOutput(build.freeBuffer(buffer));
}

}
