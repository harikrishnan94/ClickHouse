#pragma once

#include <Interpreters/HashJoin/AddedColumns.h>
#include <Interpreters/HashJoin/HashJoinTable.h>
#include <Interpreters/HashJoin/JoinUsedFlags.h>
#include <Interpreters/HashJoin/KnownRowsHolder.h>
#include <Interpreters/HashJoin/LookupMethod.h>
#include <Interpreters/HashJoin/ScatteredBlock.h>

#include <memory>
#include <span>

namespace DB::JoinProbe
{

/// With one disjunct and no additional filter, the lookup handles each match. The AMAC ring can add the matches in the
/// order its lookups finish, or write one match word per left row for a second pass that keeps the row order.
/// With multiple disjuncts or an additional filter, each disjunct records its hits first. A separate
/// match step checks the full condition, updates used flags and enforces the output row limit.
struct JoinRightColumnsData;

using AddMatchesFn = size_t (*)(JoinRightColumnsData &);

AddMatchesFn selectAmacPostPass(bool need_replication, bool add_missing, bool keeps_rows_without_match);
size_t compactOrderedAmacRows(JoinRightColumnsData & data);

void addFoundRowAllWithFlagPerRow(
    const RowRefList & mapped,
    AddedColumns & added,
    IColumn::Offset & current_offset,
    KnownRowsHolder & known_rows,
    JoinStuff::JoinUsedFlags * claim_flags,
    bool is_last_disjunct,
    PODArray<UInt64> & new_known_rows);

ColumnPtr evaluateAdditionalFilter(JoinRightColumnsData & data);

using Tables = std::span<const std::unique_ptr<HashJoinTable>>;

struct Functions
{
    FindKeysFn find_keys_first = nullptr;
    FindKeysFn find_keys_later = nullptr;
    /// AMAC key searches (`AmacLookup.h`), indexed by `partitionsAreRobinHood`; `nullptr` if unsupported.
    FindKeysFn find_keys_ring_first[2]{};
    FindKeysFn find_keys_ring_later[2]{};
    /// Prepare step before an AMAC search (`PrepareKeys.h`); `nullptr` when keys are read directly from the column.
    PrepareKeysFn prepare_keys_first = nullptr;
    PrepareKeysFn prepare_keys_later = nullptr;
    AddMatchesFn add_matches = nullptr;
    AddMatchesFn amac_postpass = nullptr;
    /// Maximum rows per batch of the two-step paths, or 0 when `add_matches` looks up the keys of the whole block itself.
    size_t max_batch_rows = 0;
    bool uses_amac = false;
    /// With one disjunct, an additional filter and a used flag per key: the key search also writes the cell offset of each key.
    bool records_key_offsets = false;
    /// Later disjuncts probe only rows that no earlier disjunct matched.
    bool stops_at_first_match = false;
};

/// Per-call state shared by `runProbe` and its batch callbacks; cross-call block state lives in `LeftBlockState`.
struct JoinRightColumnsData
{
    [[nodiscard]] MatchWord * matchWordsOf(size_t k) const { return match_words + k * words_stride; }

    const Functions & functions;
    const Tables tables;
    AddedColumns & added_columns;
    LeftBlockState & left_block_state;
    JoinStuff::JoinUsedFlags & used_flags;
    /// The block rows `[first_row, first_row + rows)`.
    const size_t first_row;
    const size_t rows;
    const size_t max_joined_rows;

    /// The current batch: the block rows `[batch_first_row, batch_first_row + batch_rows)`.
    size_t batch_first_row = 0;
    size_t batch_rows = 0;
    /// `[k * words_stride + j]` is the match word of disjunct `k` for row `batch_first_row + j`.
    MatchWord * match_words = nullptr;
    /// How many rows the key search of the batch ran on: `batch_rows`, or more for the rest of a batch of an earlier call.
    size_t words_stride = 0;
    /// With `Functions::records_key_offsets`: `[j]` is the cell offset of the key of row `batch_first_row + j`.
    size_t * key_offsets = nullptr;
    /// What the row limit counts so far in this call: output rows, or with an additional filter, the pairs that match on the keys.
    IColumn::Offset added_rows = 0;
    /// For a single-disjunct fused pass, the number of rows of every search batch but the last, which may have fewer.
    size_t search_batch_rows = 0;
};

/// Runs `functions` on `selector` and returns how many rows it finished (at least one for a non-empty block).
size_t runProbe(
    const Functions & functions,
    Tables tables,
    JoinStuff::JoinUsedFlags & used_flags,
    AddedColumns & added_columns,
    LeftBlockState & left_block_state,
    const ScatteredBlock::Selector & selector);

/// True when no disjunct has a nullable key or an `ON` condition that can filter rows out.
bool canUseFastPath(const LeftBlockState & left_block_state);
}
