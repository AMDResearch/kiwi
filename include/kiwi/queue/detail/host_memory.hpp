// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>

namespace kiwi::queue::detail {

/// HIP allocation flags for VRAM flags or slots polled by the GPU while the CPU writes.
unsigned int device_poll_alloc_flags();

void* host_malloc_uc(std::size_t size);
void host_free_uc(void* ptr) noexcept;

template<typename T>
T* host_malloc_uc(std::size_t count) {
    return static_cast<T*>(host_malloc_uc(count * sizeof(T)));
}

} // namespace kiwi::queue::detail
