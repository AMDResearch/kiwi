// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file mpmc_host_to_device_queue.cpp
 * @brief Host-side implementation of MPMC H2D Queue
 *
 * Implements constructor, destructor, push(), and device_handle().
 * Uses Vyukov-style MPMC queue with CAS-based multi-producer enqueue.
 *
 * Push uses the standard Vyukov bounded MPMC pattern:
 *   1. Load producer_index
 *   2. Read sequence from target slot
 *   3. Claim a free slot with CAS, write the payload and publish the ready sequence.
 *   4. Return false if the previous lap still owns the slot.
 *   5. Retry if another producer advanced the cursor.
 */

#include <kiwi/queue/mpmc_host_to_device_queue.hip.hpp>
#include <kiwi/queue/detail/host_memory.hpp>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <cassert>
#include <string>

namespace kiwi::queue {

Queue<Direction::HostToDevice, Concurrency::MPMC>::Queue(
    size_t capacity, size_t notify_interval)
    : capacity_(capacity)
    , log2_capacity_(0)
    , capacity_mask_(capacity - 1)
    , notify_interval_(notify_interval == 0 ? capacity / 4 : notify_interval)
    , slots_(nullptr)
    , producer_index_(nullptr)
    , consumer_index_(nullptr)
    , consumer_progress_(nullptr)
    , producer_progress_(nullptr)
{
    // Validate capacity: must be a non-zero power of 2
    if (capacity_ == 0 || (capacity_ & (capacity_ - 1)) != 0) {
        throw queue_error("Queue capacity must be a power of 2");
    }

    log2_capacity_ = __builtin_ctzll(capacity_);

    // Ensure notify_interval is at least 1
    if (notify_interval_ == 0) {
        notify_interval_ = 1;
    }

    // Allocate extended-scope host memory for wave-slot array.
    // Each wave-slot is 8 consecutive uint64_t values (64 bytes)
    slots_ = detail::host_malloc_uc<uint64_t>(capacity_ * 8);

    // Verify 64-byte alignment
    assert(reinterpret_cast<uintptr_t>(slots_) % 64 == 0 &&
           "Slots must be 64-byte aligned");

    // Initialize all wave-slots: lanes 0-6 = 0, lane 7 = slot index
    // Lane 7 holds the sequence number for Vyukov-style MPMC.
    // Initial sequence = slot index, meaning producer at position i can claim slot i.
    for (size_t i = 0; i < capacity_; i++) {
        for (int lane = 0; lane < 7; lane++) {
            slots_[i * 8 + lane] = 0;
        }
        slots_[i * 8 + 7] = free_sequence(i, capacity_);
    }

    // Allocate extended-scope host memory for producer index.
    try {
        producer_index_ = detail::host_malloc_uc<uint64_t>(1);
    } catch (...) {
        detail::host_free_uc(slots_);
        throw;
    }
    *producer_index_ = 0;

    // Allocate the shared device-side consumer cursor.
    try {
        KIWI_HIP_CHECK(hipMalloc(&consumer_index_, sizeof(uint64_t)));
    } catch (...) {
        detail::host_free_uc(producer_index_);
        detail::host_free_uc(slots_);
        throw;
    }
    KIWI_HIP_CHECK(hipMemset(consumer_index_, 0, sizeof(uint64_t)));

    // Allocate extended-scope host memory for consumer progress.
    try {
        consumer_progress_ = detail::host_malloc_uc<uint64_t>(1);
    } catch (...) {
        KIWI_HIP_CHECK_NOEXCEPT(hipFree(consumer_index_));
        detail::host_free_uc(producer_index_);
        detail::host_free_uc(slots_);
        throw;
    }
    *consumer_progress_ = 0;

    // Allocate extended-scope host memory for producer progress.
    try {
        producer_progress_ = detail::host_malloc_uc<uint64_t>(1);
    } catch (...) {
        detail::host_free_uc(consumer_progress_);
        KIWI_HIP_CHECK_NOEXCEPT(hipFree(consumer_index_));
        detail::host_free_uc(producer_index_);
        detail::host_free_uc(slots_);
        throw;
    }
    *producer_progress_ = 0;
}

Queue<Direction::HostToDevice, Concurrency::MPMC>::~Queue() {
    if (producer_progress_) {
        detail::host_free_uc(producer_progress_);
    }
    if (consumer_progress_) {
        detail::host_free_uc(consumer_progress_);
    }
    if (consumer_index_) {
        KIWI_HIP_CHECK_NOEXCEPT(hipFree(consumer_index_));
    }
    if (producer_index_) {
        detail::host_free_uc(producer_index_);
    }
    if (slots_) {
        detail::host_free_uc(slots_);
    }
}

// Publish a contiguous prefix. A later CPU producer can finish before an
// earlier one, so its own position alone is insufficient evidence.
void Queue<Direction::HostToDevice, Concurrency::MPMC>::publish_ready_prefix(uint64_t pos) {
    uint64_t prefix = __atomic_load_n(producer_progress_, __ATOMIC_ACQUIRE);
    const uint64_t end = pos + 1;
    const uint64_t distance = end - prefix;
    if (static_cast<int64_t>(distance) <= 0) return;

    // Owning pos already proves that pos - capacity was consumed. Scan at
    // most one lap, accepting slots that were published and already recycled.
    uint64_t next = end - std::min<uint64_t>(distance, capacity_);
    for (; next != end; ++next) {
        const size_t sequence_lane = ((next & capacity_mask_) << 3) + 7;
        const uint64_t seq = __atomic_load_n(&slots_[sequence_lane], __ATOMIC_ACQUIRE);
        const uint64_t ready = free_sequence(next, capacity_) + 1;
        if (static_cast<int64_t>(seq - ready) < 0) break;
    }
    if (next != prefix) {
        // Another producer winning this CAS has also advanced the prefix.
        // Consumers check the individual slot beyond the advertised boundary.
        __atomic_compare_exchange_n(producer_progress_, &prefix, next, false,
                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
}

bool Queue<Direction::HostToDevice, Concurrency::MPMC>::push(const void* data) {
    while (true) {
        uint64_t pos = __atomic_load_n(producer_index_, __ATOMIC_RELAXED);
        size_t slot_idx = pos & capacity_mask_;
        size_t slot_base = slot_idx << 3;

        // Read sequence from lane 7
        uint64_t seq = __atomic_load_n(&slots_[slot_base + 7], __ATOMIC_ACQUIRE);
        const uint64_t free = free_sequence(pos, capacity_);
        int64_t dif = static_cast<int64_t>(seq - free);

        if (dif == 0) {
            // Slot is free for this producer position. Try to claim it.
            if (__atomic_compare_exchange_n(producer_index_, &pos, pos + 1,
                                            /*weak=*/true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                // Successfully claimed position pos.
                // Write payload lanes 0-6.
                for (int lane = 0; lane < 7; ++lane) {
                    __atomic_store_n(&slots_[slot_base + lane], pack_wave_lane(data, lane, 0),
                                     __ATOMIC_RELAXED);
                }

                // Publish the payload to a consumer checking this position.
                __atomic_store_n(&slots_[slot_base + 7], free + 1, __ATOMIC_RELEASE);

                const size_t notify_mask = capacity_ >= 4 ? (capacity_ >> 2) - 1 : 0;
                if ((pos & notify_mask) == 0) {
                    publish_ready_prefix(pos);
                }

                return true;
            }
            // CAS failed — another producer claimed this position, retry
        } else if (dif < 0) {
            return false;  // Queue full (slot not recycled yet by consumer)
        }
        // dif > 0: another producer already wrote here, retry with new pos
    }
}

Queue<Direction::HostToDevice, Concurrency::MPMC>::DeviceHandle
Queue<Direction::HostToDevice, Concurrency::MPMC>::device_handle() const {
    uint64_t cp = __atomic_load_n(consumer_progress_, __ATOMIC_RELAXED);
    return DeviceHandle{
        .slots = slots_,
        .consumer_progress_host = consumer_progress_,
        .producer_progress = producer_progress_,
        .consumer_index = consumer_index_,
        .consumer_index_estimate = cp,   // start at consumer_progress (safe lower bound)
        .producer_progress_cached = cp,  // first pop acquires publication on the GPU
        .log2_capacity = log2_capacity_,
        .consumer_notify_interval = notify_interval_,
        .pops_since_notify = 0
    };
}

} // namespace kiwi::queue
