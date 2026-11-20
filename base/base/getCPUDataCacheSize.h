#pragma once

#include <cstddef>

/// Size in bytes of the current CPU's data or unified cache at `level` (2 or 3), or 0 when it cannot be read.
/// Read from CPUID on x86_64, otherwise from sysfs on Linux and from `sysctl` on Darwin.
/// Each call reads the value again.
size_t getCPUDataCacheSize(unsigned level);
