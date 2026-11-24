#pragma once

#include <Interpreters/HashJoin/HashJoinTable.h>
#include <Interpreters/HashJoin/LookupMethod.h>

#include <type_traits>
#include <utility>

namespace DB::JoinProbe
{

/// Looks the keys up in row order, with the adaptive software prefetch of the probe.
struct PrefetchingLookup
{
    static constexpr bool retires_rows_in_order = true;
    template <HashJoin::Type, typename>
    static constexpr bool supports = true;

    template <HashJoin::Type TYPE, typename Maps, bool fast_path, bool row_list, typename OnRow>
    ALWAYS_INLINE static size_t run(const FindKeysArgs & args, OnRow && on_row)
    {
        return args.table.visitForm<TYPE, Maps>([&]<typename Form>(const Form & map) ALWAYS_INLINE -> size_t
        {
            return runOn<TYPE, Maps, fast_path, row_list>(args, map, on_row);
        });
    }

    template <HashJoin::Type TYPE, typename Maps, bool fast_path, bool row_list, typename Form, typename OnRow>
    ALWAYS_INLINE static size_t runOn(const FindKeysArgs & args, const Form & map, OnRow && on_row)
    {
        if constexpr (is_join_partitioned_view<Form>)
        {
            if (map.isRobinHood())
                return runWith<TYPE, Maps, fast_path, row_list>(args, map, typename Form::template Lookup<true>(map), on_row);
            return runWith<TYPE, Maps, fast_path, row_list>(args, map, typename Form::template Lookup<false>(map), on_row);
        }
        else
            return runWith<TYPE, Maps, fast_path, row_list>(args, map, map, on_row);
    }

    /// `finder` is `map`, or the `Lookup` of a partitioned view. It prefetches the cells of the keys; a `Lookup` also finds them.
    template <HashJoin::Type TYPE, typename Maps, bool fast_path, bool row_list, typename Form, typename Finder, typename OnRow>
    ALWAYS_INLINE static size_t runWith(const FindKeysArgs & args, const Form & map, const Finder & finder, OnRow && on_row)
    {
        using KeyGetter = typename KeyGetterForType<TYPE, const JoinMapOf<TYPE, Maps>>::Type;
        using FindResult = typename KeyGetter::FindResult;
        constexpr bool is_asof_join = std::is_same_v<Maps, HashJoin::MapsAsof>;

        chassert(row_list == (args.rows.rows != nullptr));
        decltype(auto) key_getter = keyGetterOf<KeyGetter, is_asof_join>(args);

        const size_t size = args.rows.size;
        const size_t first = args.rows.first;
        const UInt64 * const list = args.rows.rows;
        const auto row_of = [&](size_t i) ALWAYS_INLINE -> size_t { return row_list ? list[i] : first + i; };

        const UInt8 * skip_data = nullptr;
        if constexpr (!fast_path)
        {
            if (size)
                skip_data = skipBytesOf(args);
        }

        Arena pool;

        constexpr bool can_prefetch = join_prefetch_supported<KeyGetter, Form>;

        bool use_prefetch = false;
        if constexpr (can_prefetch)
            use_prefetch = shouldUseJoinPrefetch(args.enable_prefetch, &map);

        constexpr bool can_stop_early = std::is_same_v<decltype(on_row(size_t{}, size_t{}, std::declval<const FindResult &>())), bool>;

        /// Prepare keys before creating the prefetcher so look-ahead calibration times only the lookups.
        constexpr bool prepared = PreparedKeyGetter<KeyGetter>;
        if constexpr (prepared)
        {
            skip_data = key_getter.skipOrAllSelected(skip_data);
            if constexpr (row_list)
                key_getter.prepareAscendingRows({list, size}, skip_data);
            else
                key_getter.prepareRange({first, first + size}, skip_data, can_stop_early && first != 0);
        }

        auto prefetcher = makeJoinPrefetcher(
            use_prefetch,
            size,
            [&](size_t k) ALWAYS_INLINE
            {
                if constexpr (can_prefetch)
                {
                    const size_t row = row_of(k);
                    if (prepared && !fast_path && skip_data[row])
                        return;
                    finder.prefetch(key_getter.getKeyHolder(row, pool));
                }
            });

        const auto find_key = [&](size_t row) ALWAYS_INLINE -> FindResult
        {
            if constexpr (is_join_partitioned_view<Form>)
            {
                /// What `key_getter.findKey(map, row, pool)` does, but without hashing the found key again for its offset.
                static_assert(!KeyGetter::has_range_check && !KeyGetter::has_pre_computed_hashes && FindResult::has_offset);
                auto && key_holder = key_getter.getKeyHolder(row, pool);
                const auto [cell, offset] = finder.findWithOffset(keyHolderGetKey(key_holder));
                if constexpr (KeyGetter::has_mapped)
                    return FindResult(cell ? &cell->getMapped() : nullptr, cell != nullptr, offset);
                else
                    return FindResult(cell != nullptr, offset);
            }
            else
                return key_getter.findKey(map, row, pool);
        };

        for (size_t i = 0; i < size; ++i)
        {
            if constexpr (can_prefetch)
                prefetcher.prefetchAt(i);

            const size_t ind = row_of(i);

            bool skip_row = false;
            if constexpr (!fast_path)
                skip_row = (prepared || skip_data) && skip_data[ind];

            const FindResult result = skip_row ? FindResult() : find_key(ind);
            if constexpr (can_stop_early)
            {
                if (!on_row(i, ind, result))
                    return i + 1;
            }
            else
                on_row(i, ind, result);
        }
        return size;
    }
};

template <typename Maps, typename FindResult>
ALWAYS_INLINE MatchWord matchWordOf(const FindResult & result)
{
    if (!result.isFound())
        return 0;
    if constexpr (std::is_same_v<Maps, HashJoin::MapsAsof>)
        return reinterpret_cast<UInt64>(result.getMapped().get());
    else if constexpr (SetJoinMaps<Maps>)
        return 1;
    else if constexpr (std::is_same_v<Maps, HashJoin::MapsAll>)
        return result.getMapped().word;
    else
        return result.getMapped().encode();
}

/// Writes only the slots of the rows that `Lookup` visits, when it visits them, so `Lookup` may visit the rows in any order.
template <HashJoin::Type TYPE, typename Maps, bool fast_path, FindKeysMode mode, LookupMethod Lookup>
NO_INLINE size_t findKeys(const FindKeysArgs & args)
{
    constexpr bool row_list = mode == FindKeysMode::WordsOfRowList;
    constexpr bool records_key_offsets = mode == FindKeysMode::WordsAndKeyOffsetsUpToRowLimit;
    constexpr bool up_to_row_limit = mode == FindKeysMode::WordsUpToRowLimit || mode == FindKeysMode::WordsAndKeyOffsetsUpToRowLimit;
    static_assert(!up_to_row_limit || std::is_same_v<Maps, HashJoin::MapsAll>, "Only a `RowRefList` word holds several rows");
    static_assert(!up_to_row_limit || Lookup::retires_rows_in_order, "The row limit counts the output in row order");

    MatchWord * const words = args.words;
    size_t * const key_offsets [[maybe_unused]] = args.key_offsets;
    const size_t base [[maybe_unused]] = args.base;
    [[maybe_unused]] size_t output_rows_left = args.max_output_rows;

    return Lookup::template run<TYPE, Maps, fast_path, row_list>(
        args,
        [&](size_t i, size_t ind [[maybe_unused]], const auto & result) ALWAYS_INLINE
        {
            /// A range starts at block row `base`, so the position `i` of a row is its slot.
            const size_t slot = row_list ? ind - base : i;
            const MatchWord word = matchWordOf<Maps>(result);
            words[slot] = word;
            if constexpr (records_key_offsets)
                key_offsets[slot] = result.isFound() ? result.getOffset() : 0;
            if constexpr (up_to_row_limit)
            {
                /// Count saturates at `RowRefList::COUNT_SAT`; the match step enforces the exact row limit.
                const size_t found_rows = refWordIsInline(word) ? 1 : (word >> RowRefList::COUNT_SHIFT) & RowRefList::COUNT_SAT;
                if (found_rows >= output_rows_left)
                    return false;
                output_rows_left -= found_rows;
                return true;
            }
        });
}

template <typename Maps, LookupMethod Lookup>
FindKeysFn selectFindKeys(HashJoin::Type key_type, FindKeysMode mode, bool fast_path)
{
    constexpr bool maps_all = std::is_same_v<Maps, HashJoin::MapsAll>;

    const auto of_type = [&]<HashJoin::Type TYPE>() -> FindKeysFn
    {
        if constexpr (!Lookup::template supports<TYPE, Maps>)
            return nullptr;
        else
        {
            const auto with = [&]<FindKeysMode m>() -> FindKeysFn
            {
                return fast_path ? &findKeys<TYPE, Maps, true, m, Lookup> : &findKeys<TYPE, Maps, false, m, Lookup>;
            };
            switch (mode)
            {
                case FindKeysMode::Words:
                    return with.template operator()<FindKeysMode::Words>();
                case FindKeysMode::WordsUpToRowLimit:
                    if constexpr (!Lookup::retires_rows_in_order)
                        return nullptr;
                    else if constexpr (maps_all)
                        return with.template operator()<FindKeysMode::WordsUpToRowLimit>();
                    break;
                case FindKeysMode::WordsAndKeyOffsetsUpToRowLimit:
                    if constexpr (!Lookup::retires_rows_in_order)
                        return nullptr;
                    else if constexpr (maps_all)
                        return with.template operator()<FindKeysMode::WordsAndKeyOffsetsUpToRowLimit>();
                    break;
                case FindKeysMode::WordsOfRowList:
                    return with.template operator()<FindKeysMode::WordsOfRowList>();
            }
            UNREACHABLE();
        }
    };

    switch (key_type)
    {
#define M(TYPE) \
    case HashJoin::Type::TYPE: \
        return of_type.template operator()<HashJoin::Type::TYPE>();
        APPLY_FOR_JOIN_VARIANTS(M)
#undef M
    }
    UNREACHABLE();
}

extern template FindKeysFn selectFindKeys<HashJoin::MapsOne, PrefetchingLookup>(HashJoin::Type, FindKeysMode, bool);
extern template FindKeysFn selectFindKeys<HashJoin::MapsAll, PrefetchingLookup>(HashJoin::Type, FindKeysMode, bool);
extern template FindKeysFn selectFindKeys<HashJoin::MapsSet, PrefetchingLookup>(HashJoin::Type, FindKeysMode, bool);

}
