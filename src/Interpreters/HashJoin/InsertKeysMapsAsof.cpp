#include <Interpreters/HashJoin/InsertKeys.h>

namespace DB
{
template BuildResult
HashJoinTable::insert<HashJoin::MapsAsof>(
    const InsertSettings &, const InsertRows &, absl::FunctionRef<void(size_t, bool)>, absl::FunctionRef<bool(size_t)>);
}
