#pragma once

#include <Interpreters/HashJoin/AddedColumns.h>
#include <Interpreters/HashJoin/HashJoin.h>
#include <Interpreters/HashJoin/HashJoinTable.h>
#include <Interpreters/HashJoin/LeftBlockState.h>

#include <concepts>
#include <memory>

namespace DB::JoinProbe
{

/// The rows of a block that one key search visits: the range `[first, first + size)`, or, with `rows` set, the
/// increasing rows `rows[0..size)`.
struct ProbeRows
{
    size_t first = 0;
    const UInt64 * rows = nullptr;
    size_t size = 0;
};

/// What `findKeys` writes besides the match words, and which rows it visits.
enum class FindKeysMode : uint8_t
{
    Words,
    /// Stops after the row at which the right rows of the found keys reach `max_output_rows`.
    WordsUpToRowLimit,
    /// Also the cell offset of each key, for a join with a used flag per key.
    WordsAndKeyOffsetsUpToRowLimit,
    /// Visits the rows of the list `rows.rows`, not a range.
    WordsOfRowList,
};

/// One key search: what it reads and where it writes.
struct FindKeysArgs
{
    const HashJoinTable & table;
    DisjunctState & disjunct;
    ProbeRows rows;
    bool enable_prefetch = false;
    /// The search writes the result of block row `ind` to `words[ind - base]`, and with
    /// `FindKeysMode::WordsAndKeyOffsetsUpToRowLimit` also to `key_offsets[ind - base]`. A range of `rows` starts at `base`.
    size_t base = 0;
    MatchWord * words = nullptr;
    size_t * key_offsets = nullptr;
    size_t max_output_rows = 0;
    const UInt8 * used_flags = nullptr;

    [[nodiscard]] const JoinOnKeyColumns & keys() const
    {
        return disjunct.columns;
    }
};

/// Returns how many rows it visited: `rows.size`, unless the row limit stopped it.
using FindKeysFn = size_t (*)(const FindKeysArgs &);

template <typename KeyGetter>
concept BuildsKeys = detail::PacksKeysIntoBlob<KeyGetter> || PreparedKeyGetter<KeyGetter>;

/// Builds the keys of `args.rows` as an array of the map's key type and sets `args.disjunct.ready_keys` to it, valid until
/// the next prepare step on `args.disjunct`. The key of a row with a `NULL` key or masked out by `ON` is unspecified.
using PrepareKeysFn = void (*)(const FindKeysArgs & args);

/// `run` visits every row of `args.rows`, finds its key, and calls `on_row(i, ind, find_result)` for position `i` and block
/// row `ind`. `on_row` may return `false` to stop after that row; `run` returns how many rows it visited. Rows with a `NULL`
/// key or masked out by `ON` get a not-found result (`fast_path` assumes there is none). `retires_rows_in_order` says whether
/// `run` calls `on_row` in increasing `i`; only such a method gets the row-limit modes of `findKeys`.
template <typename Lookup>
concept LookupMethod = requires(const FindKeysArgs & args)
{
    { Lookup::retires_rows_in_order } -> std::convertible_to<bool>;
    { Lookup::template supports<HashJoin::Type::key64, HashJoin::MapsOne> } -> std::convertible_to<bool>;
    {
        Lookup::template run<HashJoin::Type::key64, HashJoin::MapsOne, true, false>(args, [](size_t, size_t, const auto &) { })
    } -> std::same_as<size_t>;
};

template <typename KeyGetter, bool is_asof_join>
NO_INLINE std::shared_ptr<void> makeKeyGetter(const FindKeysArgs & args)
{
    return std::make_shared<KeyGetter>(
        createJoinKeyGetter<KeyGetter, is_asof_join>(args.keys().key_columns, args.table.keySizes(), args.table.keyRange()));
}

template <typename T>
inline constexpr bool is_low_cardinality_join_key_getter = false;
template <typename BaseMethod, typename Mapped>
inline constexpr bool is_low_cardinality_join_key_getter<LowCardinalityKeyGetterForJoin<BaseMethod, Mapped>> = true;

/// All batches of one disjunct share this getter. Every consumer must use the same
/// `KeyGetterForType<TYPE, const JoinMapOf<TYPE, Maps>>::Type`.
template <typename KeyGetter, bool is_asof_join>
ALWAYS_INLINE KeyGetter & keptKeyGetter(const FindKeysArgs & args)
{
    std::shared_ptr<void> & kept = args.disjunct.key_getter;
    if (!kept)
        kept = makeKeyGetter<KeyGetter, is_asof_join>(args);
    return *static_cast<KeyGetter *>(kept.get());
}

/// Per-row skip bytes of `args.disjunct` for the whole block, or `nullptr` when no row is skipped (see
/// `JoinOnKeyColumns::buildRowSkipData`), built on first use and reused across batches.
inline const UInt8 * skipBytesOf(const FindKeysArgs & args)
{
    DisjunctState & disjunct = args.disjunct;
    if (!disjunct.skip)
        disjunct.skip = args.keys().buildRowSkipData(disjunct.skip_buffer);
    return *disjunct.skip;
}

/// Returns `keptKeyGetter` by reference for stateful getters, or a fresh getter by value otherwise.
template <typename KeyGetter, bool is_asof_join>
ALWAYS_INLINE decltype(auto) keyGetterOf(const FindKeysArgs & args)
{
    if constexpr (BuildsKeys<KeyGetter> || is_low_cardinality_join_key_getter<KeyGetter>)
        return keptKeyGetter<KeyGetter, is_asof_join>(args);
    else
        return createJoinKeyGetter<KeyGetter, is_asof_join>(args.keys().key_columns, args.table.keySizes(), args.table.keyRange());
}

/// Returns `findKeys` for `key_type` and `Lookup`, or `nullptr` when `Lookup` does not support `key_type` or `mode`.
template <typename Maps, LookupMethod Lookup>
FindKeysFn selectFindKeys(HashJoin::Type key_type, FindKeysMode mode, bool fast_path);

}
