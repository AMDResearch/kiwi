// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "error.hpp"
#include <hip/hip_runtime.h>

namespace kiwi::queue {

/// Native lanes per wave on the current HIP device. Use this for launch
/// geometry on the host and for wave indexing in kernels.
__host__ __device__ inline int wavefront_size() {
#if defined(__HIP_DEVICE_COMPILE__)
    return warpSize;
#else
    int device, lanes;
    KIWI_HIP_CHECK(hipGetDevice(&device));
    KIWI_HIP_CHECK(hipDeviceGetAttribute(&lanes, hipDeviceAttributeWarpSize, device));
    return lanes;
#endif
}

} // namespace kiwi::queue
