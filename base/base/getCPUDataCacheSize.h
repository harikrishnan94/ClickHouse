#pragma once

#include <cstddef>

/// Size in bytes of the current CPU's data or unified cache at `level` (1 to 3), or 0 when it cannot be read.
/// Read from CPUID on x86_64, otherwise from sysfs on Linux and from `sysctl` on Darwin, which knows only levels 2 and 3.
/// Each call reads the value again.
size_t getCPUDataCacheSize(unsigned level);
