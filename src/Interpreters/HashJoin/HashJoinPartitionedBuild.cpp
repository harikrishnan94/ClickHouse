#include <Interpreters/HashJoin/HashJoinPartitionedBuild.h>

#include <base/scope_guard.h>
#include <Common/AllocatorWithMemoryTracking.h>
#include <Common/Exception.h>
#include <Common/PODArray_fwd.h>

#include <algorithm>
#include <bit>
#include <coroutine>
#include <iterator>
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
constexpr size_t frame_allowance = 4096;
constexpr size_t scatter_bytes_per_partition = 2 * 4096;
constexpr size_t preferred_insert_bytes = 64 * 1024;
}

/// The same query thread resumes and destroys the coroutine.
struct InsertBatches
{
    struct promise_type
    {
        const InsertBatch * current{};

        static void * operator new(size_t bytes)
        {
            if (bytes > frame_allowance)
                throw std::bad_alloc();
            return allocateWithMemoryTracking(bytes, 0);
        }

        static void operator delete(void * frame, size_t bytes) noexcept { deallocateWithMemoryTracking(frame, bytes); }

        InsertBatches get_return_object() { return InsertBatches(Handle::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() noexcept { }
        void unhandled_exception() { throw; }

        std::suspend_always yield_value(const InsertBatch & batch) noexcept
        {
            current = &batch;
            return {};
        }
    };

private:
    using Handle = std::coroutine_handle<promise_type>;

    struct Iterator
    {
        Handle coroutine;

        Iterator & operator++()
        {
            coroutine.resume();
            return *this;
        }

        const InsertBatch & operator*() const noexcept { return *coroutine.promise().current; }
        bool operator==(std::default_sentinel_t) const noexcept { return coroutine.done(); }
    };

    Handle coroutine;

    explicit InsertBatches(Handle handle)
        : coroutine(handle)
    {
    }

public:
    InsertBatches(const InsertBatches &) = delete;
    InsertBatches & operator=(const InsertBatches &) = delete;
    ~InsertBatches() { coroutine.destroy(); }

    Iterator begin()
    {
        Iterator position{coroutine};
        ++position;
        return position;
    }

    [[nodiscard]] std::default_sentinel_t end() const noexcept { return {}; }
};

/// Only this worker may write the partition until it releases all the buffers or unwinds.
struct PartitionToInsert
{
    SharedBuild & build;
    size_t index;
    BufferList buffers;

    PartitionToInsert(SharedBuild & build_, size_t index_, BufferList buffers_) noexcept
        : build(build_)
        , index(index_)
        , buffers(buffers_)
    {
    }
    PartitionToInsert(const PartitionToInsert &) = delete;
    ~PartitionToInsert();

    [[nodiscard]] InsertBatch frontBatch() const noexcept;
};

BuildResult BuildWorker::run(const BuildTask & task, Scatter scatter, absl::FunctionRef<bool(const InsertBatch &)> insert)
{
    for (const auto & batch : batchesToInsert(task, scatter))
        if (!insert(batch) || (task.settings.check_spill_budget && task.exhausted()))
            return {.capacity_limit_reached = true};
    return {};
}

InsertBatches BuildWorker::batchesToInsert(const BuildTask & task, Scatter scatter)
{
    size_t blocks_scattered = 0;
    for (;;)
    {
        auto input = claimInputBatch();
        if (!input)
        {
            if (build.stopped())
                co_return;
            build.finishScattering(blocks_scattered);
        }

        /// Insert while waiting for space, then drain what other workers publish after we run out of blocks.
        while (!input || !build.tryReserveOutput(input->reserved_output_bytes))
        {
            if (build.stopped())
                co_return;

            if (auto partition = takeReadyPartition())
            {
                while (!partition->buffers.empty() && !build.stopped())
                {
                    const auto batch = partition->frontBatch();
                    co_yield batch;
                    partition->buffers.freeBefore(build, batch.past_last);
                }
            }
            else if (input)
                waitForSpaceOrPartition(input->reserved_output_bytes);
            else if (!build.waitForMorePartitions())
                co_return;
        }

        /// Skipped rows and empty partitions need less than the pre-histogram bound.
        SCOPE_EXIT({ build.releaseOutput(input->reserved_output_bytes); });
        if (build.stopped())
            co_return;
        scatter(*this, task, *input);
        blocks_scattered += input->blocks.size();
    }
}

std::optional<InputBatch> BuildWorker::claimInputBatch()
{
    const auto & layout = build.layout;
    const size_t per_worker_bytes = build.output_capacity / build.worker_count;
    const size_t max_blocks = std::max<size_t>(1, build.blocks.size() / build.worker_count);
    size_t first = build.next_block.load(std::memory_order_relaxed);
    while (first < build.blocks.size() && !build.stopped())
    {
        InputBatch batch;
        size_t retained_bytes = 0;
        size_t end = first;
        while (end < build.blocks.size() && end - first < max_blocks)
        {
            const auto & block = build.blocks[end];
            const size_t rows = block.selector.size();
            const size_t source_rows = block.join_masks.front().getSize();
            const size_t retained = retained_bytes + layout.retainedBytes(rows, source_rows);
            const size_t output = layout.maxOutputBytes(batch.rows + rows, build.partition_count);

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
    for (size_t partition = 0; partition < build.partition_count; ++partition)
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
        completed_partitions[build.lockFor(partition)] |= build.bitFor(partition);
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
    if (queue.has_writer || queue.waiting.empty())
        return;

    queues_under_lock.ready |= bit;
    if (queue.waiting.rows >= preferred_insert_rows)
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
        PartitionMask partitions = completed_partitions[lock_index];
        if (!partitions)
            continue;

        std::unique_lock lock(build.queue_locks[lock_index].mutex);
        while (partitions)
        {
            const size_t partition = build.firstPartition(lock_index, partitions);
            build.queues[partition].waiting.append(std::exchange(destinations[partition], nullptr));
            build.updateReadyBits(partition);
            partitions &= partitions - 1;
        }
        completed_partitions[lock_index] = 0;
        build.publishStatusAndUnlock(lock_index, lock);
    }
}

std::optional<size_t> BuildWorker::chooseQueueLock() const
{
    std::optional<size_t> first_full_batch;
    std::optional<size_t> first_preferred;
    std::optional<size_t> first_available;

    /// Prefer a full batch. Among equal batches, prefer this worker's partitions.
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
    queue.has_writer = true;
    BufferList buffers = std::exchange(queue.waiting, {});
    build.updateReadyBits(partition);
    start_search_at = (*chosen + 1) % build.queue_lock_count;
    build.publishStatusAndUnlock(*chosen, lock);

    return std::optional<PartitionToInsert>(std::in_place, build, partition, buffers);
}

/// On refusal or exception the suspended coroutine still owns the unfinished buffers.
PartitionToInsert::~PartitionToInsert()
{
    if (!buffers.empty())
    {
        build.stop();
        buffers.freeBefore(build, nullptr);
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

void BufferList::append(Buffer * buffer) noexcept
{
    buffer->next = nullptr;
    if (last)
        last->next = buffer;
    else
        first = buffer;
    last = buffer;
    rows += buffer->row_count;
}

void BufferList::freeBefore(SharedBuild & build, Buffer * past_last) noexcept
{
    size_t freed_bytes = 0;
    while (first != past_last)
    {
        Buffer * buffer = first;
        first = buffer->next;
        rows -= buffer->row_count;
        freed_bytes += build.freeBuffer(buffer);
    }
    if (!first)
        last = nullptr;
    build.releaseOutput(freed_bytes);
}

InsertBatch PartitionToInsert::frontBatch() const noexcept
{
    chassert(!buffers.empty());
    size_t batch_rows = 0;
    Buffer * past_last = buffers.first;
    do
    {
        batch_rows += past_last->row_count;
        past_last = past_last->next;
    } while (past_last && batch_rows < build.preferred_insert_rows);

    return {index, buffers.first, past_last, batch_rows};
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
                    using Partitioned = JoinPartitionedFormOf<type, Maps>;
                    if constexpr (std::is_void_v<Partitioned>)
                        throw Exception(ErrorCodes::LOGICAL_ERROR, "Cannot scatter a join key without partitions");
                    else
                    {
                        using Key = typename Partitioned::key_type;
                        const size_t record_bytes = withLocator<Maps>(
                            keep_blocks,
                            []<Locator locator>()
                            {
                                using Record = KeyAndRowRef<Key, std::is_same_v<Maps, HashJoin::MapsAsof>, locator>;
                                return Record::bytes;
                            });
                        using KeyGetter = typename KeyGetterForType<type, JoinMapOf<type, Maps>>::Type;
                        using Source = BlockKeys<KeyGetter, Key>;
                        return {
                            .record_bytes = record_bytes,
                            .saved_hash_bytes = std::is_same_v<Key, std::string_view> ? sizeof(size_t) : 0,
                            .prepared_key_bytes = Source::prepared ? sizeof(Key) : 0,
                            .key_columns = key_columns,
                            .block_bytes = sizeof(Source),
                            .needs_skip_map = PreparedKeyGetter<KeyGetter>};
                    }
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

size_t Layout::maxOutputBytes(size_t rows, size_t partitions) const
{
    return rows * record_bytes + std::min(rows, partitions) * sizeof(Buffer);
}

Plan::Plan(const HashJoinTable & table, size_t workers, size_t block_count_, size_t key_columns, bool keep_blocks)
    : layout(layoutOf(table, key_columns, keep_blocks))
    , partition_count(table.numPartitions())
    , worker_count(workers)
    , queue_lock_count(std::max(workers, (partition_count + 63) / 64))
    , block_count(block_count_)
    , track_referenced_blocks(table.holds<HashJoin::MapsOne>() || table.holds<HashJoin::MapsSet>())
{
}

void Plan::addBlock(UInt32 block_no, size_t rows, size_t source_rows)
{
    first_block_no = std::min(first_block_no, block_no);
    last_block_no = std::max(last_block_no, block_no);
    const size_t output = layout.maxOutputBytes(rows, partition_count);
    largest_output_bytes = std::max(largest_output_bytes, output);
    total_output_bytes = JoinSpillBudget::add(total_output_bytes, output);

    const size_t retained = layout.retainedBytes(rows, source_rows);
    largest_retained_bytes = std::max(largest_retained_bytes, retained);
    total_retained_bytes = JoinSpillBudget::add(total_retained_bytes, retained);
    temporary_bytes_per_worker = std::max(temporary_bytes_per_worker, layout.temporaryBytes(source_rows));
}

size_t Plan::fixedBytes() const
{
    const size_t per_partition = sizeof(UInt32) + sizeof(char *) + sizeof(Buffer *);
    const size_t per_worker = partition_count * per_partition + queue_lock_count * sizeof(PartitionMask) + frame_allowance;
    const size_t queues = partition_count * sizeof(PartitionQueue) + queue_lock_count * (sizeof(QueueLock) + sizeof(std::atomic<unsigned>));
    const size_t marks = track_referenced_blocks ? (last_block_no - first_block_no + 1) * sizeof(UInt8) : 0;
    const size_t metadata = sizeof(SharedBuild) + block_count * sizeof(InputBlock) + marks + queues + worker_count * per_worker;
    const size_t retained = std::min(total_retained_bytes, JoinSpillBudget::mul(worker_count, retained_bytes_per_worker));
    const size_t scratch = JoinSpillBudget::add(retained, JoinSpillBudget::mul(worker_count, temporary_bytes_per_worker));
    return JoinSpillBudget::add(metadata, scratch);
}

size_t Plan::bytesToReserve(size_t available, size_t cell_bytes)
{
    const size_t target = std::max({
        worker_count * partition_count * scatter_bytes_per_partition,
        JoinSpillBudget::mul(worker_count, largest_output_bytes),
        cell_bytes / 5});
    const auto scratchFor = [&](size_t output)
    {
        const size_t rows = output / worker_count / layout.record_bytes;
        retained_bytes_per_worker = std::max(largest_retained_bytes, layout.retainedBytes(rows, rows));
        return fixedBytes();
    };

    size_t output = std::min({target, total_output_bytes, available});
    if (!output || output < largest_output_bytes)
        return 0;

    if (scratchFor(output) > available - output)
    {
        /// Keep a whole block per worker in scratch even when workers must share a single output block.
        size_t lower = largest_output_bytes;
        if (scratchFor(lower) > available - lower)
            return 0;
        while (lower < output)
        {
            const size_t mid = lower + (output - lower) / 2 + 1;
            if (scratchFor(mid) <= available - mid)
                lower = mid;
            else
                output = mid - 1;
        }
    }
    return scratchFor(output) + output;
}

SharedBuild::SharedBuild(const Plan & plan, size_t reserved_bytes, const std::atomic<bool> & cancelled_, Wakeup & wakeup_)
    : layout(plan.layout)
    , partition_count(plan.partition_count)
    , queue_lock_count(plan.queue_lock_count)
    , worker_count(plan.worker_count)
    , preferred_insert_rows((preferred_insert_bytes + layout.record_bytes - 1) / layout.record_bytes)
    , retained_bytes_per_worker(plan.retained_bytes_per_worker)
    , output_capacity(reserved_bytes - plan.fixedBytes())
    , queues(partition_count)
    , queue_locks(queue_lock_count)
    , queue_status(queue_lock_count)
    , first_block_no(plan.first_block_no)
    , referenced_blocks(plan.track_referenced_blocks ? plan.last_block_no - plan.first_block_no + 1 : 0)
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
        queue.waiting.freeBefore(*this, nullptr);
    chassert(available_output_bytes.load() == output_capacity);
}

BuildWorker::BuildWorker(SharedBuild & build_, size_t worker_index_)
    : build(build_)
    , worker_index(worker_index_)
    , start_search_at(worker_index)
    , rows_per_partition(build.partition_count)
    , cursors(build.partition_count)
    , destinations(build.partition_count)
    , completed_partitions(build.queue_lock_count)
{
}

BuildWorker::~BuildWorker()
{
    for (auto * buffer : destinations)
        if (buffer)
            build.releaseOutput(build.freeBuffer(buffer));
}

}
