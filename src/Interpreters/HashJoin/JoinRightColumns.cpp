#include <Interpreters/HashJoin/JoinRightColumns.h>
#include <Interpreters/ExpressionActions.h>
#include <Interpreters/HashJoin/MatchedRowsStats.h>
#include <Common/ProfileEvents.h>
#include <base/MemorySanitizer.h>

#include <algorithm>

namespace ProfileEvents
{
extern const Event JoinProbeAmacRows;
}

namespace DB
{

namespace ErrorCodes
{
extern const int LOGICAL_ERROR;
}

namespace JoinProbe
{

namespace
{

constexpr size_t max_search_batch_rows = 4096;

size_t firstRowOf(const ScatteredBlock::Selector & selector)
{
    if (!selector.isContinuousRange())
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Unexpected hash join probe of a scattered block");
    return selector.getRange().first;
}

ProbeRows rowsToProbe(const JoinRightColumnsData & data, size_t k)
{
    const auto & unmatched_rows = data.left_block_state.unmatched_rows;
    if (data.functions.stops_at_first_match && k > 0)
        return {.first = 0, .rows = unmatched_rows.data(), .size = unmatched_rows.size()};
    return {.first = data.batch_first_row, .rows = nullptr, .size = data.batch_rows};
}

/// Makes the batch the rows that the previous call of the block looked up but did not finish, with their match words and
/// key offsets where that call left them. Returns false if there are none.
bool startLookedUpBatch(JoinRightColumnsData & data)
{
    const auto & looked_up = data.left_block_state.looked_up;
    if (looked_up.end_row <= data.first_row)
        return false;
    if (data.first_row < looked_up.first_row || looked_up.end_row > data.first_row + data.rows)
        throw Exception(
            ErrorCodes::LOGICAL_ERROR,
            "Hash join probe of rows {} to {} resumes rows {} to {}",
            data.first_row,
            data.first_row + data.rows,
            looked_up.first_row,
            looked_up.end_row);

    const size_t offset = data.first_row - looked_up.first_row;
    data.batch_first_row = data.first_row;
    data.batch_rows = looked_up.end_row - data.first_row;
    data.words_stride = looked_up.end_row - looked_up.first_row;
    data.match_words = data.left_block_state.match_words.data() + offset;
    data.key_offsets = data.functions.records_key_offsets ? data.left_block_state.key_offsets.data() + offset : nullptr;
    return true;
}

FindKeysFn ringFn(const JoinRightColumnsData & data, size_t k)
{
    const auto & ring = k == 0 ? data.functions.find_keys_ring_first : data.functions.find_keys_ring_later;
    return ring[data.tables[k]->partitionsAreRobinHood()];
}

size_t findKeysOfDisjunct(JoinRightColumnsData & data, size_t k)
{
    const Functions & functions = data.functions;
    DisjunctState & disjunct = data.left_block_state.disjuncts[k];
    const ProbeRows probe_rows = rowsToProbe(data, k);
    const FindKeysArgs args{
        .table = *data.tables[k],
        .disjunct = disjunct,
        .rows = probe_rows,
        .enable_prefetch = data.added_columns.enable_prefetch,
        .base = data.batch_first_row,
        .words = data.matchWordsOf(k),
        .key_offsets = data.key_offsets,
        .max_output_rows = data.max_joined_rows - std::min<size_t>(data.added_rows, data.max_joined_rows)};
    const FindKeysFn ring = probe_rows.size && args.table.shouldUseAmacLookup(data.added_columns.amac_mode) ? ringFn(data, k) : nullptr;
    if (!ring)
        return (k == 0 ? functions.find_keys_first : functions.find_keys_later)(args);
    if (const PrepareKeysFn prepare_keys = k == 0 ? functions.prepare_keys_first : functions.prepare_keys_later)
        prepare_keys(args);
    ProfileEvents::increment(ProfileEvents::JoinProbeAmacRows, probe_rows.size);
    return ring(args);
}

/// Drops rows matched by disjunct `k` from `unmatched_rows`; later disjuncts' match words for those rows are never read.
void keepUnmatchedRows(JoinRightColumnsData & data, size_t k)
{
    if (!data.functions.stops_at_first_match || k + 1 == data.tables.size())
        return;

    const MatchWord * words = data.matchWordsOf(k);
    auto & unmatched_rows = data.left_block_state.unmatched_rows;
    size_t kept = 0;
    if (k == 0)
    {
        unmatched_rows.resize(data.batch_rows);
        for (size_t j = 0; j < data.batch_rows; ++j)
        {
            unmatched_rows[kept] = data.batch_first_row + j;
            kept += words[j] == 0;
        }
    }
    else
    {
        for (const UInt64 row : unmatched_rows)
        {
            unmatched_rows[kept] = row;
            kept += words[row - data.batch_first_row] == 0;
        }
    }
    unmatched_rows.resize(kept);
}

ColumnPtr buildAdditionalFilter(
    size_t first_row,
    const PODArray<UInt64> & selected_rows,
    const IColumn::Offsets & row_replicate_offset,
    const AddedColumns & added_columns)
{
    ColumnPtr result_column;
    do
    {
        if (selected_rows.empty())
        {
            result_column = ColumnUInt8::create();
            break;
        }

        if (!added_columns.additional_filter_expression)
        {
            auto filter = ColumnUInt8::create();
            filter->insertMany(1, selected_rows.size());
            result_column = std::move(filter);
            break;
        }

        auto required_cols = added_columns.additional_filter_expression->getRequiredColumnsWithTypes();
        if (required_cols.empty())
        {
            Block block;
            added_columns.additional_filter_expression->execute(block);
            result_column = block.getByPosition(0).column->cloneResized(selected_rows.size());
            break;
        }

        ColumnsWithTypeAndName required_columns;
        required_columns.reserve(required_cols.size());
        auto rhs_pos_it = added_columns.additional_filter_required_rhs_pos.begin();
        auto req_cols_it = required_cols.begin();
        for (size_t pos = 0; pos < required_cols.size(); ++pos, ++req_cols_it)
        {
            if (rhs_pos_it != added_columns.additional_filter_required_rhs_pos.end() && pos == rhs_pos_it->first)
            {
                const auto & req_col = *req_cols_it;
                required_columns.emplace_back(nullptr, req_col.type, req_col.name);

                auto col = req_col.type->createColumn();
                for (const UInt64 selected_row : selected_rows)
                {
                    const auto * block = added_columns.lazy_output.stored_columns[refWordBlockNo(selected_row)];
                    const auto [src_col, row_pos] = getBlockColumnAndRow(block, refWordRowNo(selected_row), rhs_pos_it->second);
                    col->insertFrom(*src_col, row_pos);
                }
                required_columns[pos].column = std::move(col);
                ++rhs_pos_it;
            }
            else
            {
                const auto & col_name = req_cols_it->name;
                const auto * src_col = added_columns.left_block.findByName(col_name);
                if (!src_col)
                    throw Exception(
                        ErrorCodes::LOGICAL_ERROR,
                        "required columns: [{}], but not found any in left table. left table: {}, required column: {}",
                        required_cols.toString(),
                        added_columns.left_block.dumpNames(),
                        col_name);

                auto new_col = src_col->column->cloneEmpty();
                for (size_t i = 0; i < row_replicate_offset.size(); ++i)
                {
                    size_t rows = row_replicate_offset[i] - row_replicate_offset[static_cast<ssize_t>(i) - 1];
                    if (rows)
                        new_col->insertManyFrom(*src_col->column, first_row + i, rows);
                }
                required_columns.push_back({std::move(new_col), src_col->type, col_name});
            }
        }

        Block executed_block(std::move(required_columns));

        for (const auto & col : executed_block.getColumnsWithTypeAndName())
            if (!col.column || !col.type)
                throw Exception(ErrorCodes::LOGICAL_ERROR, "Illegal nullptr column in input block: {}", executed_block.dumpStructure());

        added_columns.additional_filter_expression->execute(executed_block);
        result_column = executed_block.getByPosition(0).column->convertToFullColumnIfConst();
        executed_block.clear();
    } while (false);

    result_column = result_column->convertToFullIfWrapped()->convertToFullColumnIfLowCardinality();
    if (result_column->isNullable())
    {
        /// Convert `Nullable(UInt8)` to `UInt8` ensuring that `NULL`s are zeros without copying when uniquely owned.
        ColumnPtr mask_column = assert_cast<const ColumnNullable &>(*result_column).getNullMapColumnPtr();

        MutableColumnPtr mutable_column;
        {
            ColumnPtr nested_column = assert_cast<const ColumnNullable &>(*result_column).getNestedColumnPtr();
            result_column.reset();
            mutable_column = IColumn::mutate(std::move(nested_column));
        }

        auto & column_data = assert_cast<ColumnUInt8 &>(*mutable_column).getData();
        const auto & mask_column_data = assert_cast<const ColumnUInt8 &>(*mask_column).getData();
        for (size_t i = 0; i < column_data.size(); ++i)
        {
            if (mask_column_data[i])
                column_data[i] = 0;
        }
        return mutable_column;
    }
    return result_column;
}

}

void addFoundRowAllWithFlagPerRow(
    const RowRefList & mapped,
    AddedColumns & added,
    IColumn::Offset & current_offset,
    KnownRowsHolder & known_rows,
    JoinStuff::JoinUsedFlags * claim_flags,
    bool is_last_disjunct,
    PODArray<UInt64> & new_known_rows)
{
    new_known_rows.clear();

    for (const UInt64 ref_word : refsOf(mapped.word))
    {
        if (known_rows.isKnown(ref_word))
            continue;

        if (claim_flags && !claim_flags->setUsedOnce<true>(refWordBlockNo(ref_word), refWordRowNo(ref_word)))
            continue;

        added.appendFromBlock(ref_word);
        ++current_offset;
        if (!is_last_disjunct)
            new_known_rows.push_back(ref_word);
    }

    if (!is_last_disjunct)
        known_rows.add(new_known_rows.begin(), new_known_rows.end());
}

ColumnPtr evaluateAdditionalFilter(JoinRightColumnsData & data)
{
    AddedColumns & added_columns = data.added_columns;
    const size_t num_disjuncts = data.tables.size();

    PODArray<UInt64> & selected_rows = data.left_block_state.selected_rows;
    selected_rows.clear();
    selected_rows.reserve(data.batch_rows);

    IColumn::Offsets & row_replicate_offset = data.left_block_state.row_replicate_offset;
    row_replicate_offset.clear();
    row_replicate_offset.reserve(data.batch_rows);

    PODArray<UInt64> & new_known_rows = data.left_block_state.new_known_rows;
    KnownRowsHolder known_rows;
    for (size_t i = 0; i < data.batch_rows && data.added_rows + selected_rows.size() < data.max_joined_rows; ++i)
    {
        if (num_disjuncts == 1)
        {
            if (const MatchWord word = data.matchWordsOf(0)[i])
                for (const UInt64 ref_word : refsOf(word))
                    selected_rows.push_back(ref_word);
        }
        else
        {
            known_rows.clear();
            for (size_t k = 0; k < num_disjuncts; ++k)
            {
                const MatchWord word = data.matchWordsOf(k)[i];
                if (!word)
                    continue;
                const bool is_last_disjunct = k + 1 == num_disjuncts;
                new_known_rows.clear();
                for (const UInt64 ref_word : refsOf(word))
                {
                    if (known_rows.isKnown(ref_word))
                        continue;
                    selected_rows.push_back(ref_word);
                    if (!is_last_disjunct)
                        new_known_rows.push_back(ref_word);
                }
                if (!is_last_disjunct)
                    known_rows.add(new_known_rows.begin(), new_known_rows.end());
            }
        }
        row_replicate_offset.push_back(selected_rows.size());
    }
    data.added_rows += selected_rows.size();

    ColumnPtr filter_col = buildAdditionalFilter(data.batch_first_row, selected_rows, row_replicate_offset, added_columns);
    if (added_columns.match_stats) [[unlikely]]
    {
        const PaddedPODArray<UInt8> & filter_flags = assert_cast<const ColumnUInt8 &>(*filter_col).getData();
        for (size_t row = 0; row < selected_rows.size(); ++row)
            if (filter_flags[row])
                added_columns.match_stats->markRightMatched(selected_rows[row]);
    }
    return filter_col;
}

size_t runProbe(
    const Functions & functions,
    Tables tables,
    JoinStuff::JoinUsedFlags & used_flags,
    AddedColumns & added_columns,
    LeftBlockState & left_block_state,
    const ScatteredBlock::Selector & selector)
{
    if (!functions.add_matches)
        throw Exception(
            ErrorCodes::LOGICAL_ERROR,
            "Unexpected hash join of {} disjuncts with need_filter = {}",
            tables.size(),
            added_columns.need_filter);

    const size_t rows = selector.size();
    JoinRightColumnsData data{
        .functions = functions,
        .tables = tables,
        .added_columns = added_columns,
        .left_block_state = left_block_state,
        .used_flags = used_flags,
        .first_row = firstRowOf(selector),
        .rows = rows,
        .max_joined_rows = added_columns.max_joined_block_rows,
    };

    if (!functions.max_batch_rows)
    {
        data.batch_first_row = data.first_row;
        data.batch_rows = rows;
        const size_t num_search_batches = (rows + max_search_batch_rows - 1) / max_search_batch_rows;
        data.search_batch_rows = num_search_batches ? (rows + num_search_batches - 1) / num_search_batches : 0;
        if (functions.uses_amac)
            ProfileEvents::increment(ProfileEvents::JoinProbeAmacRows, rows);
        return functions.add_matches(data);
    }

    if (!functions.find_keys_first || !functions.find_keys_later)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "No hash join key search for {} disjuncts", tables.size());

    size_t done = 0;
    if (startLookedUpBatch(data))
    {
        done = functions.add_matches(data);
        if (done < data.batch_rows || done == rows)
            return done;
    }

    /// Sized only after the looked-up rows are finished: until then their match words and key offsets are in these buffers.
    const size_t max_batch_rows = std::min(rows, functions.max_batch_rows);
    auto & key_offsets = left_block_state.key_offsets;
    if (functions.records_key_offsets)
        key_offsets.resize(max_batch_rows);
    auto & words = left_block_state.match_words;
    words.resize(tables.size() * max_batch_rows);

    do
    {
        data.batch_first_row = data.first_row + done;
        data.batch_rows = std::min(max_batch_rows, rows - done);
        data.match_words = words.data();
        data.words_stride = data.batch_rows;
        data.key_offsets = functions.records_key_offsets ? key_offsets.data() : nullptr;
        if (functions.records_key_offsets)
        {
            __msan_poison(key_offsets.data(), key_offsets.size() * sizeof(key_offsets[0]));
        }
        __msan_poison(words.data(), words.size() * sizeof(words[0]));
        for (size_t k = 0; k < tables.size(); ++k)
        {
            const size_t visited = findKeysOfDisjunct(data, k);
            if (k == 0)
                data.batch_rows = data.words_stride = visited;
            keepUnmatchedRows(data, k);
        }
        left_block_state.looked_up = {.first_row = data.batch_first_row, .end_row = data.batch_first_row + data.batch_rows};
        const size_t finished = functions.add_matches(data);
        done += finished;
        if (finished < data.batch_rows)
            break;
    } while (done < rows);
    return done;
}

bool canUseFastPath(const LeftBlockState & left_block_state)
{
    return std::ranges::all_of(
        left_block_state.disjuncts,
        [](const DisjunctState & disjunct)
        { return !disjunct.columns.null_map && disjunct.columns.join_mask_column.getKind() == JoinCommon::JoinMask::Kind::AllTrue; });
}

}

}
