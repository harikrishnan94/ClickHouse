#include <gtest/gtest.h>

#include <Columns/ColumnFixedString.h>
#include <Columns/ColumnNullable.h>
#include <Columns/ColumnString.h>
#include <Columns/ColumnsNumber.h>
#include <Core/Block.h>
#include <DataTypes/DataTypeFixedString.h>
#include <DataTypes/DataTypeNullable.h>
#include <DataTypes/DataTypeString.h>
#include <DataTypes/DataTypesNumber.h>
#include <Interpreters/HashJoin/AddedColumns.h>
#include <Interpreters/HashJoin/AmacLookup.h>
#include <Interpreters/HashJoin/FindKeys.h>
#include <Interpreters/HashJoin/HashJoinTable.h>
#include <Interpreters/HashJoin/PrepareKeys.h>
#include <Interpreters/HashJoin/ScatteredBlock.h>
#include <Interpreters/JoinUtils.h>
#include <Common/PODArray.h>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace DB;
using namespace DB::JoinProbe;

namespace
{

constexpr size_t fixed_string_size = 40;

enum class KeyShape : uint8_t
{
    Number32,
    Number64,
    String,
    LongString,
    StringAndNumber,
    FixedString,
    Packed32,
    Packed64,
    Packed128,
    Packed256,
    PackedOddWidths,
};

struct KeyClass
{
    const char * name;
    HashJoin::Type type;
    KeyShape shape;
    Sizes key_sizes;
};

const std::vector<KeyClass> & keyClasses()
{
    static const std::vector<KeyClass> classes{
        {"key32", HashJoin::Type::key32, KeyShape::Number32, {4}},
        {"key64", HashJoin::Type::key64, KeyShape::Number64, {8}},
        {"key_string", HashJoin::Type::key_string, KeyShape::String, {0}},
        {"key_fixed_string", HashJoin::Type::key_fixed_string, KeyShape::FixedString, {fixed_string_size}},
        {"keys32", HashJoin::Type::keys32, KeyShape::Packed32, {2, 2}},
        {"keys64", HashJoin::Type::keys64, KeyShape::Packed64, {4, 4}},
        {"keys128", HashJoin::Type::keys128, KeyShape::Packed128, {8, 8}},
        {"keys256", HashJoin::Type::keys256, KeyShape::Packed256, {8, 8, 8}},
        {"keys32 of odd widths", HashJoin::Type::keys32, KeyShape::PackedOddWidths, {3, 1}},
        {"key_packed_string", HashJoin::Type::key_packed_string, KeyShape::String, {0}},
        {"key_packed_string of long strings", HashJoin::Type::key_packed_string, KeyShape::LongString, {0}},
        {"hashed", HashJoin::Type::hashed, KeyShape::StringAndNumber, {0, 8}},
    };
    return classes;
}

const KeyClass & keyClass(HashJoin::Type type)
{
    return *std::ranges::find(keyClasses(), type, &KeyClass::type);
}

template <typename Maps>
struct JoinOf;

template <>
struct JoinOf<HashJoin::MapsOne>
{
    static constexpr JoinKind kind = JoinKind::Left;
    static constexpr JoinStrictness strictness = JoinStrictness::Any;
    static constexpr JoinMapsKind maps_kind = JoinMapsKind::Default;
};

template <>
struct JoinOf<HashJoin::MapsAll>
{
    static constexpr JoinKind kind = JoinKind::Inner;
    static constexpr JoinStrictness strictness = JoinStrictness::All;
    static constexpr JoinMapsKind maps_kind = JoinMapsKind::Default;
};

template <>
struct JoinOf<HashJoin::MapsAsof>
{
    static constexpr JoinKind kind = JoinKind::Inner;
    static constexpr JoinStrictness strictness = JoinStrictness::Asof;
    static constexpr JoinMapsKind maps_kind = JoinMapsKind::Default;
};

template <>
struct JoinOf<HashJoin::MapsSet>
{
    static constexpr JoinKind kind = JoinKind::Left;
    static constexpr JoinStrictness strictness = JoinStrictness::Semi;
    static constexpr JoinMapsKind maps_kind = JoinMapsKind::Set;
};

template <typename Maps>
constexpr bool is_asof = std::is_same_v<Maps, HashJoin::MapsAsof>;

template <typename T, typename ValueOfId>
ColumnWithTypeAndName numberColumn(const String & name, const std::vector<UInt64> & ids, ValueOfId && value_of_id)
{
    auto column = ColumnVector<T>::create();
    auto & data = column->getData();
    data.reserve(ids.size());
    for (const UInt64 id : ids)
        data.push_back(static_cast<T>(value_of_id(id)));
    return {std::move(column), std::make_shared<DataTypeNumber<T>>(), name};
}

std::string stringKeyOf(UInt64 id)
{
    if (id == 0)
        return {};
    std::string key(reinterpret_cast<const char *>(&id), sizeof(id));
    key.append(id % 3, 'x');
    return key;
}

ColumnWithTypeAndName stringColumn(const String & name, const std::vector<UInt64> & ids, bool long_strings)
{
    auto column = ColumnString::create();
    for (const UInt64 id : ids)
    {
        std::string key = stringKeyOf(id);
        if (long_strings && id != 0)
            key.insert(0, "a prefix of 21 bytes ");
        column->insertData(key.data(), key.size());
    }
    return {std::move(column), std::make_shared<DataTypeString>(), name};
}

/// Id 0 maps to the zero key, except for `FixedString` and `hashed`, whose maps have no reachable zero key.
ColumnsWithTypeAndName keyColumns(KeyShape shape, const std::vector<UInt64> & ids)
{
    switch (shape)
    {
        case KeyShape::Number32:
            return {numberColumn<UInt32>("k0", ids, [](UInt64 id) { return id; })};
        case KeyShape::Number64:
            return {numberColumn<UInt64>("k0", ids, [](UInt64 id) { return id; })};
        case KeyShape::String:
            return {stringColumn("k0", ids, /*long_strings=*/false)};
        case KeyShape::LongString:
            return {stringColumn("k0", ids, /*long_strings=*/true)};
        case KeyShape::StringAndNumber:
            return {stringColumn("k0", ids, /*long_strings=*/false), numberColumn<UInt64>("k1", ids, [](UInt64 id) { return id * 31; })};
        case KeyShape::FixedString:
        {
            auto column = ColumnFixedString::create(fixed_string_size);
            for (const UInt64 id : ids)
            {
                const std::string key = fmt::format("{:0{}}", id, fixed_string_size);
                column->insertData(key.data(), key.size());
            }
            return {ColumnWithTypeAndName(std::move(column), std::make_shared<DataTypeFixedString>(fixed_string_size), "k0")};
        }
        case KeyShape::Packed32:
            return {
                numberColumn<UInt16>("k0", ids, [](UInt64 id) { return id; }),
                numberColumn<UInt16>("k1", ids, [](UInt64 id) { return id >> 16; })};
        case KeyShape::Packed64:
            return {
                numberColumn<UInt32>("k0", ids, [](UInt64 id) { return id; }),
                numberColumn<UInt32>("k1", ids, [](UInt64 id) { return id * 31; })};
        case KeyShape::Packed128:
            return {
                numberColumn<UInt64>("k0", ids, [](UInt64 id) { return id; }),
                numberColumn<UInt64>("k1", ids, [](UInt64 id) { return id * 31; })};
        case KeyShape::Packed256:
            return {
                numberColumn<UInt64>("k0", ids, [](UInt64 id) { return id; }),
                numberColumn<UInt64>("k1", ids, [](UInt64 id) { return id * 31; }),
                numberColumn<UInt64>("k2", ids, [](UInt64 id) { return id * 131; })};
        case KeyShape::PackedOddWidths:
        {
            auto column = ColumnFixedString::create(3);
            for (const UInt64 id : ids)
                column->insertData(reinterpret_cast<const char *>(&id), 3);
            return {
                ColumnWithTypeAndName(std::move(column), std::make_shared<DataTypeFixedString>(3), "k0"),
                numberColumn<UInt8>("k1", ids, [](UInt64 id) { return id >> 24; })};
        }
    }
    UNREACHABLE();
}

ColumnWithTypeAndName asofColumn(const std::vector<UInt64> & ids)
{
    return numberColumn<UInt32>("t", ids, [](UInt64 id) { return id % 100; });
}

constexpr std::array<size_t, 5> partition_bits_to_test{0, 1, 8, 9, 10};

template <typename Maps>
std::unique_ptr<HashJoinTable> createTable(const KeyClass & key_class, size_t partition_bits)
{
    Sizes key_sizes = key_class.key_sizes;
    if constexpr (is_asof<Maps>)
        key_sizes.push_back(sizeof(UInt32));
    auto table = std::make_unique<HashJoinTable>(
        key_class.type,
        key_sizes,
        JoinOf<Maps>::kind,
        JoinOf<Maps>::strictness,
        JoinOf<Maps>::maps_kind,
        partition_bits ? HashJoinBuildLayout::parallelLayout(1) : HashJoinBuildLayout::serialLayout(1),
        /*robin_hood_allowed=*/true);
    if (partition_bits)
        table->usePartitions(partition_bits);
    return table;
}

template <HashJoin::Type TYPE, typename Maps, typename Key>
size_t hashOfKey(const HashJoinTable & table, const Key & key)
{
    return table.visitForm<TYPE, Maps>([&](const auto & form) -> size_t { return form.hash(key); });
}

size_t partitionOfHash(size_t hash, size_t partition_bits)
{
    return partition_bits ? (hash >> (32 - partition_bits)) & ((1uz << partition_bits) - 1) : 0;
}

template <typename Maps>
void fillAndFreeze(HashJoinTable & table, const KeyClass & key_class, const std::vector<UInt64> & ids)
{
    ColumnsWithTypeAndName columns = keyColumns(key_class.shape, ids);
    if constexpr (is_asof<Maps>)
        columns.push_back(asofColumn(ids));

    ColumnRawPtrs key_columns;
    for (const auto & column : columns)
        key_columns.push_back(column.column.get());
    const ScatteredBlock::Selector selector(0, ids.size());
    const JoinCommon::JoinMask join_mask(true, ids.size());
    const HashJoinTable::InsertSettings settings{
        .any_take_last_row = false,
        .enable_software_prefetch = true,
        .must_keep_right_blocks = false,
        .asof_type = is_asof<Maps> ? std::optional<TypeIndex>(TypeIndex::UInt32) : std::nullopt,
        .asof_inequality = ASOFJoinInequality::GreaterOrEquals};
    table.insert<Maps>(
        settings, {key_columns, selector, /*stored_block_no=*/0, /*null_map=*/nullptr, join_mask}, /*stream=*/0, [](size_t) {});
    table.freezeForProbing(/*bytes_per_key_outside_table=*/0);
}

template <typename Maps>
std::unique_ptr<DisjunctState> makeJoinKeys(
    const KeyClass & key_class, const std::vector<UInt64> & ids, const std::vector<UInt8> & null_rows, const std::vector<UInt8> & mask)
{
    ColumnsWithTypeAndName columns = keyColumns(key_class.shape, ids);
    if (!null_rows.empty())
    {
        auto null_map = ColumnUInt8::create();
        null_map->getData().assign(null_rows.begin(), null_rows.end());
        const ColumnPtr null_map_column = std::move(null_map);
        auto & first = columns.front();
        first.column = ColumnNullable::create(first.column, null_map_column);
        first.type = std::make_shared<DataTypeNullable>(first.type);
    }
    if constexpr (is_asof<Maps>)
        columns.push_back(asofColumn(ids));
    Names key_names;
    for (const auto & column : columns)
        key_names.push_back(column.name);

    String condition_name;
    if (!mask.empty())
    {
        auto condition = ColumnUInt8::create();
        condition->getData().assign(mask.begin(), mask.end());
        condition_name = "condition";
        columns.emplace_back(std::move(condition), std::make_shared<DataTypeUInt8>(), condition_name);
    }

    const ScatteredBlock block{Block(columns)};
    return std::make_unique<DisjunctState>(JoinOnKeyColumns(block, key_names, condition_name));
}

constexpr UInt64 not_visited = 0x5A5A5A5A5A5A5A5AULL;

template <typename Maps>
void prepareKeysForRing(const HashJoinTable & table, DisjunctState & keys, ProbeRows rows, size_t base, bool fast_path)
{
    if (const PrepareKeysFn prepare_keys = selectPrepareKeys<Maps>(table.type(), rows.rows != nullptr, fast_path))
        prepare_keys({table, keys, rows, /*enable_prefetch=*/true, base, nullptr, nullptr, /*max_output_rows=*/0});
}

template <typename Maps, typename Lookup>
std::vector<size_t> foundKeyOffsets(const HashJoinTable & table, DisjunctState & keys, ProbeRows rows, size_t base, size_t slots, bool fast_path)
{
    std::vector<size_t> key_offsets(slots, not_visited);
    auto on_row = [&](size_t, size_t ind, const auto & result)
    {
        if (result.isFound())
            key_offsets[ind - base] = result.getOffset();
    };
    if constexpr (!std::is_same_v<Lookup, PrefetchingLookup>)
        prepareKeysForRing<Maps>(table, keys, rows, base, fast_path);
    const FindKeysArgs args{table, keys, rows, /*enable_prefetch=*/true, base, nullptr, nullptr, /*max_output_rows=*/0};
    const auto run = [&]<HashJoin::Type TYPE>()
    {
        if constexpr (Lookup::template supports<TYPE, Maps>)
        {
            const auto with = [&]<bool fast, bool row_list>()
            {
                Lookup::template run<TYPE, Maps, fast, row_list>(args, on_row);
            };
            if constexpr (!is_asof<Maps>)
            {
                if (rows.rows)
                    return fast_path ? with.template operator()<true, true>() : with.template operator()<false, true>();
            }
            fast_path ? with.template operator()<true, false>() : with.template operator()<false, false>();
        }
        else
            ADD_FAILURE() << "The lookup method does not support the key type of the table";
    };
    switch (table.type())
    {
#define M(TYPE) \
    case HashJoin::Type::TYPE: \
        run.template operator()<HashJoin::Type::TYPE>(); \
        break;
        APPLY_FOR_JOIN_VARIANTS(M)
#undef M
    }
    return key_offsets;
}

template <typename Maps>
void expectRingFindsWhatPrefetchingLookupFinds(
    const HashJoinTable & table, DisjunctState & keys, const std::vector<UInt8> & found, ProbeRows rows, size_t base, bool fast_path)
{
    const FindKeysMode mode = rows.rows ? FindKeysMode::WordsOfRowList : FindKeysMode::Words;
    const bool robin_hood = table.partitionsAreRobinHood();
    const FindKeysFn in_row_order = selectFindKeys<Maps, PrefetchingLookup>(table.type(), mode, fast_path);
    const FindKeysFn ring = robin_hood
        ? selectFindKeys<Maps, AmacLookup<true>>(table.type(), mode, fast_path)
        : selectFindKeys<Maps, AmacLookup<false>>(table.type(), mode, fast_path);
    ASSERT_TRUE(in_row_order != nullptr);
    ASSERT_TRUE(ring != nullptr);

    const auto row_of = [&](size_t i) -> size_t { return rows.rows ? rows.rows[i] : rows.first + i; };
    const size_t slots = rows.size ? row_of(rows.size - 1) + 1 - base : 0;

    std::vector<MatchWord> words_in_row_order(slots, not_visited);
    std::vector<MatchWord> words_ring(slots, not_visited);
    const auto search = [&](FindKeysFn find_keys, std::vector<MatchWord> & words)
    {
        return find_keys({table, keys, rows, /*enable_prefetch=*/true, base, words.data(), nullptr, /*max_output_rows=*/0});
    };
    ASSERT_EQ(search(in_row_order, words_in_row_order), rows.size);
    prepareKeysForRing<Maps>(table, keys, rows, base, fast_path);
    ASSERT_EQ(search(ring, words_ring), rows.size);

    const std::vector<size_t> key_offsets_in_row_order = foundKeyOffsets<Maps, PrefetchingLookup>(table, keys, rows, base, slots, fast_path);
    const std::vector<size_t> key_offsets_ring = robin_hood
        ? foundKeyOffsets<Maps, AmacLookup<true>>(table, keys, rows, base, slots, fast_path)
        : foundKeyOffsets<Maps, AmacLookup<false>>(table, keys, rows, base, slots, fast_path);
    const auto first_difference = [](const auto & left, const auto & right) -> size_t
    {
        return static_cast<size_t>(std::ranges::mismatch(left, right).in1 - left.begin());
    };
    ASSERT_EQ(first_difference(words_ring, words_in_row_order), slots) << "the first slot whose words differ";
    ASSERT_EQ(first_difference(key_offsets_ring, key_offsets_in_row_order), key_offsets_in_row_order.size())
        << "the first slot whose key offsets differ";

    size_t wrong_rows = 0;
    for (size_t i = 0; i < rows.size; ++i)
        wrong_rows += (words_ring[row_of(i) - base] != 0) != (found[row_of(i)] != 0);
    ASSERT_EQ(wrong_rows, 0u) << "rows whose word does not tell whether the table has their key";
}

constexpr size_t num_keys = 5000;
constexpr size_t first_row = 7;
constexpr size_t max_rows = 20000;
constexpr std::array<size_t, 11> row_counts{0, 1, 31, 32, 33, 255, 256, 8191, 8192, 8193, max_rows};

std::vector<UInt64> buildIds(bool with_zero_id)
{
    std::vector<UInt64> ids;
    if (with_zero_id)
        ids.push_back(0);
    for (UInt64 key_no = 1; key_no <= num_keys; ++key_no)
    {
        ids.push_back(2 * key_no);
        if (key_no % 3 == 0)
            ids.push_back(2 * key_no);
    }
    return ids;
}

enum class HitRate : uint8_t
{
    All,
    Half,
    None,
};

bool hitsInHalf(size_t row)
{
    return (row / 3) % 2 == 0;
}

size_t scattered(size_t row, size_t size)
{
    return (row * 7919) % size;
}

std::vector<UInt64> probeIds(HitRate hit_rate)
{
    std::vector<UInt64> ids(first_row + max_rows);
    for (size_t row = 0; row < ids.size(); ++row)
    {
        if (row % 16 == 8)
            continue;
        const UInt64 key_no = 1 + scattered(row, num_keys);
        const bool hit = hit_rate == HitRate::All || (hit_rate == HitRate::Half && hitsInHalf(row));
        ids[row] = 2 * key_no + !hit;
    }
    return ids;
}

template <typename Maps>
void checkKeyClass(const KeyClass & key_class, size_t partition_bits, bool with_zero_id, bool reduced)
{
    SCOPED_TRACE(fmt::format("{}, partition_bits {}, with_zero_id {}", key_class.name, partition_bits, with_zero_id));

    auto table = createTable<Maps>(key_class, partition_bits);
    fillAndFreeze<Maps>(*table, key_class, buildIds(with_zero_id));
    ASSERT_EQ(table->keys(), num_keys + with_zero_id);

    const auto has_key = [&](UInt64 id) -> bool { return id == 0 ? with_zero_id : id % 2 == 0; };
    const auto range = [](size_t rows) -> ProbeRows { return {.first = first_row, .rows = nullptr, .size = rows}; };

    for (const HitRate hit_rate : {HitRate::Half, HitRate::All, HitRate::None})
    {
        if (reduced && hit_rate != HitRate::Half)
            continue;

        const std::vector<UInt64> ids = probeIds(hit_rate);
        const auto keys = makeJoinKeys<Maps>(key_class, ids, {}, {});
        std::vector<UInt8> found(ids.size());
        for (size_t row = 0; row < ids.size(); ++row)
            found[row] = has_key(ids[row]);

        for (const size_t rows : row_counts)
        {
            if (reduced ? rows != 8193 : (hit_rate != HitRate::Half && rows != max_rows))
                continue;
            for (const bool fast_path : {false, true})
            {
                SCOPED_TRACE(fmt::format("rows {}, fast_path {}", rows, fast_path));
                ASSERT_NO_FATAL_FAILURE(expectRingFindsWhatPrefetchingLookupFinds<Maps>(
                    *table, *keys, found, range(rows), first_row, fast_path));
            }
        }

        if constexpr (!is_asof<Maps>)
        {
            if (hit_rate != HitRate::Half)
                continue;
            PaddedPODArray<UInt64> list;
            for (size_t row = first_row + 2; row < ids.size(); row += 2)
                list.push_back(row);
            for (const size_t rows : {0uz, 1uz, 33uz, 256uz, 8193uz, list.size()})
                for (const bool fast_path : {false, true})
                {
                    SCOPED_TRACE(fmt::format("row list of {} rows, fast_path {}", rows, fast_path));
                    ASSERT_NO_FATAL_FAILURE(expectRingFindsWhatPrefetchingLookupFinds<Maps>(
                        *table, *keys, found, {.first = 0, .rows = list.data(), .size = rows}, first_row, fast_path));
                }
        }
    }

    if (reduced)
        return;

    const std::vector<UInt64> ids = probeIds(HitRate::Half);
    std::vector<UInt8> null_rows(ids.size());
    std::vector<UInt8> mask(ids.size());
    for (size_t row = 0; row < ids.size(); ++row)
    {
        null_rows[row] = row % 5 == 0;
        mask[row] = row % 7 != 0;
    }
    for (const bool with_nulls : {false, true})
        for (const bool with_mask : {false, true})
        {
            if (!with_nulls && !with_mask)
                continue;
            const auto keys = makeJoinKeys<Maps>(
                key_class, ids, with_nulls ? null_rows : std::vector<UInt8>{}, with_mask ? mask : std::vector<UInt8>{});
            std::vector<UInt8> found(ids.size());
            for (size_t row = 0; row < ids.size(); ++row)
                found[row] = has_key(ids[row]) && !(with_nulls && null_rows[row]) && !(with_mask && !mask[row]);

            for (const size_t rows : {300uz, max_rows})
            {
                SCOPED_TRACE(fmt::format("rows {}, with_nulls {}, with_mask {}", rows, with_nulls, with_mask));
                ASSERT_NO_FATAL_FAILURE(expectRingFindsWhatPrefetchingLookupFinds<Maps>(
                    *table, *keys, found, range(rows), first_row, /*fast_path=*/false));
            }
        }
}

template <typename Maps>
void checkRowsOutsideTheRing(const KeyClass & key_class, size_t partition_bits, bool with_zero_id)
{
    SCOPED_TRACE(fmt::format("{}, partition_bits {}, with_zero_id {}", key_class.name, partition_bits, with_zero_id));

    auto table = createTable<Maps>(key_class, partition_bits);
    fillAndFreeze<Maps>(*table, key_class, buildIds(with_zero_id));
    const auto has_key = [&](UInt64 id) -> bool { return id == 0 ? with_zero_id : id % 2 == 0; };
    const auto range = [](size_t rows) -> ProbeRows { return {.first = first_row, .rows = nullptr, .size = rows}; };

    const std::vector<UInt64> ids = probeIds(HitRate::Half);
    std::vector<UInt8> null_rows(ids.size());
    const std::array<std::pair<size_t, size_t>, 4> null_runs{
        {{first_row, 32}, {first_row + 500, 33}, {first_row + 1000, 70}, {ids.size() - 50, 50}}};
    for (const auto & [begin, size] : null_runs)
        std::fill_n(null_rows.begin() + begin, size, 1);
    const auto keys = makeJoinKeys<Maps>(key_class, ids, null_rows, {});
    std::vector<UInt8> found(ids.size());
    for (size_t row = 0; row < ids.size(); ++row)
        found[row] = has_key(ids[row]) && !null_rows[row];
    for (const size_t rows : {300uz, max_rows})
    {
        SCOPED_TRACE(fmt::format("runs of NULL keys, rows {}", rows));
        ASSERT_NO_FATAL_FAILURE(expectRingFindsWhatPrefetchingLookupFinds<Maps>(
            *table, *keys, found, range(rows), first_row, /*fast_path=*/false));
    }

    const std::vector<UInt64> zero_ids(first_row + 8193, 0);
    const auto zero_keys = makeJoinKeys<Maps>(key_class, zero_ids, {}, {});
    const std::vector<UInt8> zero_found(zero_ids.size(), has_key(0));
    for (const size_t rows : {300uz, 8193uz})
        for (const bool fast_path : {false, true})
        {
            SCOPED_TRACE(fmt::format("only zero keys, rows {}, fast_path {}", rows, fast_path));
            ASSERT_NO_FATAL_FAILURE(expectRingFindsWhatPrefetchingLookupFinds<Maps>(
                *table, *zero_keys, zero_found, range(rows), first_row, fast_path));
        }
}

template <typename Maps>
class HashJoinAmacLookup : public ::testing::Test
{
};

using AllMaps = ::testing::Types<HashJoin::MapsOne, HashJoin::MapsAll, HashJoin::MapsAsof, HashJoin::MapsSet>;

#define M(TYPE) \
    static_assert(AmacLookup<false>::supports<HashJoin::Type::TYPE, HashJoin::MapsAll>); \
    static_assert(AmacLookup<true>::supports<HashJoin::Type::TYPE, HashJoin::MapsAll>);
M(key32) M(key64) M(key_string) M(key_fixed_string) M(keys32) M(keys64) M(keys128) M(keys256) M(hashed) M(key_packed_string)
#undef M
static_assert(!AmacLookup<false>::supports<HashJoin::Type::key8, HashJoin::MapsAll>);
static_assert(!AmacLookup<false>::supports<HashJoin::Type::key16, HashJoin::MapsAll>);
static_assert(!AmacLookup<false>::supports<HashJoin::Type::range16_key32, HashJoin::MapsAll>);
static_assert(!AmacLookup<false>::supports<HashJoin::Type::low_cardinality_key_string, HashJoin::MapsAll>);

}

TYPED_TEST_SUITE(HashJoinAmacLookup, AllMaps);


TYPED_TEST(HashJoinAmacLookup, FindsWhatPrefetchingLookupFinds)
{
    for (const KeyClass & key_class : keyClasses())
        for (const size_t partition_bits : partition_bits_to_test)
        {
            ASSERT_NO_FATAL_FAILURE(checkKeyClass<TypeParam>(key_class, partition_bits, /*with_zero_id=*/true, /*reduced=*/false));
            ASSERT_NO_FATAL_FAILURE(checkKeyClass<TypeParam>(key_class, partition_bits, /*with_zero_id=*/false, /*reduced=*/true));
        }
}

TYPED_TEST(HashJoinAmacLookup, RowsOutsideTheRing)
{
    for (const HashJoin::Type type :
         {HashJoin::Type::key64, HashJoin::Type::key_string, HashJoin::Type::keys128, HashJoin::Type::key_packed_string})
        for (const size_t partition_bits : partition_bits_to_test)
            for (const bool with_zero_id : {false, true})
                ASSERT_NO_FATAL_FAILURE(checkRowsOutsideTheRing<TypeParam>(keyClass(type), partition_bits, with_zero_id));
}


namespace
{

void checkWalkPastTheEndOfTheBuffer(size_t partition_bits, bool robin_hood)
{
    constexpr auto TYPE = HashJoin::Type::key64;
    using Maps = HashJoin::MapsOne;
    const size_t num_partitions = 1uz << partition_bits;
    const size_t partition = robin_hood ? 42 : num_partitions - 1;
    const size_t cells = robin_hood ? 1uz << 16 : 256;
    const size_t first_home_cell = cells - (robin_hood ? 32uz : 10uz);
    constexpr size_t keys_of_each_kind = 100;

    const KeyClass & key_class = keyClass(TYPE);
    auto table = createTable<Maps>(key_class, partition_bits);

    std::vector<UInt64> present;
    std::vector<UInt64> absent;
    for (UInt64 id = 1; absent.size() < keys_of_each_kind; ++id)
    {
        const size_t hash = hashOfKey<TYPE, Maps>(*table, id);
        if (partitionOfHash(hash, partition_bits) != partition || (hash & (cells - 1)) < first_home_cell)
            continue;
        (present.size() < keys_of_each_kind ? present : absent).push_back(id);
    }
    if (robin_hood)
        table->setPartitionReserveOnFirstInsert(cells / 2 + 1);
    else if (partition_bits)
        table->setPartitionReserveOnFirstInsert(128);
    fillAndFreeze<Maps>(*table, key_class, present);
    if (robin_hood)
    {
        ASSERT_TRUE(table->partitionsAreRobinHood());
        ASSERT_TRUE(table->shouldUseAmacLookup(HashJoinAmacMode::AUTO));
    }

    const auto desc = table->visitForm<TYPE, Maps>([&](const auto & form) { return form.desc(partition); });
    ASSERT_EQ(desc.mask + 1, cells) << "the cells of partition " << partition;
    size_t keys_past_the_end = 0;
    for (const UInt64 id : present)
    {
        const auto * cell = table->visitForm<TYPE, Maps>([&](const auto & form) { return form.find(id); });
        ASSERT_NE(cell, nullptr) << "id " << id;
        keys_past_the_end += static_cast<size_t>(cell - desc.cells) < first_home_cell;
    }
    ASSERT_GT(keys_past_the_end, 0u);

    std::vector<UInt64> ids;
    std::vector<UInt8> found;
    for (size_t row = 0; row < 20 * keys_of_each_kind; ++row)
    {
        const bool hit = row % 2 == 0;
        ids.push_back((hit ? present : absent)[(row / 2) % keys_of_each_kind]);
        found.push_back(hit);
    }
    const auto keys = makeJoinKeys<Maps>(key_class, ids, {}, {});
    for (const bool fast_path : {false, true})
        ASSERT_NO_FATAL_FAILURE(expectRingFindsWhatPrefetchingLookupFinds<Maps>(
            *table, *keys, found, {.first = 0, .rows = nullptr, .size = ids.size()}, 0, fast_path));
}

template <HashJoin::Type TYPE, typename Maps>
void checkPartitionsInRobinHoodMode()
{
    using Map = JoinMapOf<TYPE, Maps>;
    constexpr size_t partition_bits = 8;
    constexpr size_t num_partitions = 1uz << partition_bits;
    constexpr size_t cells_per_partition = 1uz << 16;
    constexpr size_t keys_per_partition = cells_per_partition * 7 / 10;
    constexpr size_t absent_keys = 20000;
    constexpr std::array<size_t, 4> filled_partitions{0, 85, 170, 255};
    constexpr bool string_key = std::is_same_v<typename Map::key_type, std::string_view>;
    constexpr bool packed_string_key = TYPE == HashJoin::Type::key_packed_string;

    const KeyClass & key_class = keyClass(TYPE);
    auto table = createTable<Maps>(key_class, partition_bits);
    const auto partition_of = [&](UInt64 id) -> size_t
    {
        if constexpr (packed_string_key)
        {
            /// `PackedStringJoinKey::build` reads 16 bytes from the start of the string.
            const std::string key = stringKeyOf(id);
            std::array<char, 16> padded{};
            std::copy(key.begin(), key.end(), padded.begin());
            return partitionOfHash(
                hashOfKey<TYPE, Maps>(*table, PackedStringJoinKey::build(padded.data(), key.size())), partition_bits);
        }
        else if constexpr (string_key)
        {
            const std::string key = stringKeyOf(id);
            return partitionOfHash(hashOfKey<TYPE, Maps>(*table, std::string_view(key)), partition_bits);
        }
        else
            return partitionOfHash(hashOfKey<TYPE, Maps>(*table, id), partition_bits);
    };

    std::vector<UInt64> present;
    std::vector<UInt64> absent;
    std::array<size_t, num_partitions> keys_in_partition{};
    for (UInt64 id = 1; present.size() < filled_partitions.size() * keys_per_partition || absent.size() < absent_keys; ++id)
    {
        const size_t partition = partition_of(id);
        if (std::ranges::find(filled_partitions, partition) == filled_partitions.end())
            continue;
        if (keys_in_partition[partition] < keys_per_partition)
        {
            present.push_back(id);
            ++keys_in_partition[partition];
        }
        else if (absent.size() < absent_keys)
            absent.push_back(id);
    }

    table->setPartitionReserveOnFirstInsert(cells_per_partition / 2 + 1);
    fillAndFreeze<Maps>(*table, key_class, present);
    const auto & view = table->template partitionedView<TYPE, Maps>();
    ASSERT_TRUE(view.isRobinHood());
    ASSERT_TRUE(table->partitionsAreRobinHood());
    ASSERT_TRUE(table->shouldUseAmacLookup(HashJoinAmacMode::AUTO));
    for (const size_t partition : filled_partitions)
        ASSERT_EQ(view.desc(partition).mask + 1, cells_per_partition) << "partition " << partition;

    constexpr size_t rows_to_probe = 400000;
    std::vector<UInt64> ids(first_row + rows_to_probe);
    std::vector<UInt8> found(ids.size());
    for (size_t row = 0; row < ids.size(); ++row)
    {
        if (row % 16 == 8)
            continue;
        const bool hit = hitsInHalf(row);
        ids[row] = hit ? present[scattered(row, present.size())] : absent[scattered(row, absent.size())];
        found[row] = hit;
    }
    const auto keys = makeJoinKeys<Maps>(key_class, ids, {}, {});

    for (const size_t rows : {300uz, 8193uz, rows_to_probe})
        for (const bool fast_path : {false, true})
        {
            SCOPED_TRACE(fmt::format("rows {}, fast_path {}", rows, fast_path));
            ASSERT_NO_FATAL_FAILURE(expectRingFindsWhatPrefetchingLookupFinds<Maps>(
                *table, *keys, found, {.first = first_row, .rows = nullptr, .size = rows}, first_row, fast_path));
        }

    PaddedPODArray<UInt64> list;
    for (size_t row = first_row + 2; row < ids.size(); row += 2)
        list.push_back(row);
    ASSERT_NO_FATAL_FAILURE(expectRingFindsWhatPrefetchingLookupFinds<Maps>(
        *table, *keys, found, {.first = 0, .rows = list.data(), .size = list.size()}, first_row, /*fast_path=*/true));
}

}


TEST(HashJoinAmacLookupWalk, GoesPastTheEndOfTheBuffer)
{
    for (const size_t partition_bits : partition_bits_to_test)
        ASSERT_NO_FATAL_FAILURE(checkWalkPastTheEndOfTheBuffer(partition_bits, /*robin_hood=*/false));
}

TEST(HashJoinAmacLookupWalk, GoesPastTheEndOfTheBufferInRobinHoodMode)
{
    ASSERT_NO_FATAL_FAILURE(checkWalkPastTheEndOfTheBuffer(/*partition_bits=*/8, /*robin_hood=*/true));
}


TEST(HashJoinAmacLookupRobinHood, IntegerKeys)
{
    checkPartitionsInRobinHoodMode<HashJoin::Type::key64, HashJoin::MapsOne>();
}

TEST(HashJoinAmacLookupRobinHood, StringKeys)
{
    checkPartitionsInRobinHoodMode<HashJoin::Type::key_string, HashJoin::MapsSet>();
}

TEST(HashJoinAmacLookupRobinHood, PackedStringKeys)
{
    checkPartitionsInRobinHoodMode<HashJoin::Type::key_packed_string, HashJoin::MapsSet>();
}

TEST(HashJoinAmacOutput, GathersInCompletionOrder)
{
    const std::array<size_t, 4> permutation{5, 7, 6, 8};
    for (bool lazy : {false, true})
    {
        for (bool scattered : {false, true})
        {
            auto source = ColumnUInt64::create();
            auto indexes = ColumnUInt64::create();
            for (UInt64 i = 0; i < 20; ++i)
            {
                source->getData().push_back(i);
                if (i % 2)
                    indexes->getData().push_back(i);
            }

            Block block{{std::move(source), std::make_shared<DataTypeUInt64>(), "id"}};
            ScatteredBlock input = scattered ? ScatteredBlock(std::move(block), std::move(indexes)) : ScatteredBlock(std::move(block));
            IColumn::Offsets selected(permutation.data(), permutation.data() + permutation.size());
            input.gather(std::move(selected), lazy);
            const auto & result = *input.getByName("id").column;
            ASSERT_EQ(result.size(), permutation.size());
            for (size_t i = 0; i < permutation.size(); ++i)
                EXPECT_EQ(result.getUInt(i), scattered ? 2 * permutation[i] + 1 : permutation[i]);
        }
    }
}
