// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file mpmc_host_to_device_queue.hip.hpp
 * @brief Queue<HostToDevice, MPMC> — multi-producer multi-consumer CPU-push, GPU-pop queue
 *
 * CPU producers and GPU consumer waves claim positions with compare-and-swap.
 * Each 64-byte slot holds 56 payload bytes and a sequence word in lane 7.
 * A producer publishes its payload in that word. A consumer claims only a
 * published position and recycles the slot after reading its payload.
 */

#pragma once

#include "queue.hip.hpp"
#include "slot.hip.hpp"
#include "error.hpp"
#include "detail/address_space.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <atomic>

namespace kiwi::queue {

/**
 * @brief Multi-producer multi-consumer host-to-device queue
 *
 * Multiple CPU threads can push concurrently. Multiple GPU wavefronts
 * can pop concurrently. Slot coordination uses Vyukov-style sequence
 * numbers stored in lane 7 of each wave-slot.
 *
 * A push returns false when the target slot is full. A pop returns false
 * when the next position has no published message. Each consumer wave calls
 * flush_consumer_index() before returning to publish its final progress.
 */
template<>
class Queue<Direction::HostToDevice, Concurrency::MPMC> {
    // A ready slot has sequence free_sequence(pos) + 1. A one-slot ring
    // needs separate free and ready phases even on consecutive positions.
    static __host__ __device__ constexpr uint64_t free_sequence(uint64_t pos, size_t capacity) {
        return capacity == 1 ? 2 * pos : pos;
    }

public:
    /**
     * @brief A batch distributed over the registers of a full consumer wave.
     *
     * Each group of eight lanes holds one message. Keep the batch local to
     * the wave that popped it. All lanes must call copy() with the same index.
     */
    struct Batch {
        static constexpr unsigned capacity = 4;
        uint64_t word;
        unsigned count;

        /// Copy the message at index < count into a 56-byte buffer in each lane.
        __device__ void copy(unsigned index, void* buf) const {
            auto* dst = static_cast<uint8_t*>(buf);
            for (unsigned lane = 0; lane < 7; ++lane) {
                const uint64_t val = __shfl(word, index * 8 + lane);
                __builtin_memcpy(dst + lane * 8, &val, 8);
            }
        }
    };

    /**
     * @brief Lightweight device-side handle for kernel arguments
     *
     * Passed BY VALUE to kernels so scalar fields land in SGPRs.
     * The consumer_index field is a POINTER to device memory because
     * multiple wavefronts claim positions via compare-and-swap.
     */
    struct DeviceHandle {
        volatile uint64_t* slots;              ///< extended-scope host memory
        uint64_t* consumer_progress_host;      ///< extended-scope host memory
        volatile uint64_t* producer_progress;  ///< extended-scope host memory
        uint64_t* consumer_index;              ///< device cursor shared by all consumer waves
        uint64_t consumer_index_estimate;      ///< register, lower bound on consumer_index (avoids device mem read)
        uint64_t producer_progress_cached;     ///< exclusive end of the known published prefix
        size_t log2_capacity;                  ///< log2(capacity); capacity and mask derived from this
        size_t consumer_notify_interval;       ///< pops between consumer_progress notifications
        size_t pops_since_notify;              ///< counter, lives in SGPR

        /**
         * @brief Pop one wave-slot from the queue (GPU-side, full wavefront)
         *
         * CPU producers advertise a contiguous prefix of published positions.
         * Beyond it a wave checks the slot sequence directly. Only the wave
         * that advances the shared cursor owns the payload.
         *
         * @param buf Output buffer (must be at least 56 bytes)
         * @return true if a message was popped, false if the next FIFO position is unpublished
         */
        __device__ bool pop(void* buf) {
            const Batch batch = pop_batch(1);
            if (batch.count == 0) return false;
            batch.copy(0, buf);
            return true;
        }

        /**
         * @brief Claim up to four consecutive slots with a single wave-wide pop.
         *
         * All lanes must pass the same limit. Only the returned count is
         * consumed. A zero limit or an unpublished head yields an empty batch.
         */
        __device__ Batch pop_batch(unsigned limit = Batch::capacity) {
            if (limit == 0) return {};
            const unsigned lid = __lane_id();
            const size_t cap = 1ULL << log2_capacity;
            uint64_t pos = consumer_index_estimate;
            uint64_t published = producer_progress_cached;
            unsigned count = 0;
            if (lid == 0) count = try_claim(pos, published, cap, limit);
            pos = __shfl(pos, 0);
            producer_progress_cached = __shfl(published, 0);
            consumer_index_estimate = pos;
            count = __builtin_amdgcn_readfirstlane(count);
            if (count == 0) return {};

            // Each group of eight lanes owns one claimed slot. Mask each
            // position separately so a batch may cross the end of the ring.
            const unsigned group = lid / 8;
            const unsigned word = lid % 8;
            const uint64_t slot_pos = pos + group;
            const size_t slot_base = (slot_pos & (cap - 1)) << 3;
            sync_payload_lanes();
            uint64_t my_val = 0;
            if (group < count && word < 7) {
                my_val = slots[slot_base + word];
            }
            sync_payload_lanes();
            if (group < count && word == 7) {
                __hip_atomic_store(&slots[slot_base + 7], free_sequence(slot_pos + cap, cap),
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }

            consumer_index_estimate = pos + count;
            if (count >= consumer_notify_interval - pops_since_notify) {
                if (lid == 0) {
                    __hip_atomic_store(consumer_progress_host, consumer_index_estimate,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                pops_since_notify = 0;
            } else {
                pops_since_notify += count;
            }
            return {my_val, count};
        }

        /**
         * @brief Flush consumer_index to host memory
         *
         * Call before returning to give subsequently created handles a
         * recent consumer position. Concurrent waves may publish a stale
         * estimate, which pop() checks against the shared device cursor.
         */
        __device__ void flush_consumer_index() {
            if (__lane_id() == 0) {
                uint64_t ci = __hip_atomic_load(consumer_index, __ATOMIC_RELAXED,
                                                __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(consumer_progress_host, ci, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
            pops_since_notify = 0;
        }

    private:
        __device__ bool is_published(uint64_t pos, uint64_t& published, size_t cap) const {
            const size_t sequence_lane = ((pos & (cap - 1)) << 3) + 7;
            const uint64_t ready = free_sequence(pos, cap) + 1;
#if defined(__GFX11__) || defined(__GFX12__)
            // Issue both PCIe reads before waiting. An acquire fence after
            // observing either release publishes the payload to this consumer.
            const auto ring = (detail::global_ptr<volatile uint64_t>)slots;
            const auto prefix = (detail::global_ptr<volatile uint64_t>)producer_progress;
            const uint64_t seq = __hip_atomic_load(ring + sequence_lane, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM);
            published = __hip_atomic_load(prefix, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            if (seq != ready && static_cast<int64_t>(pos - published) >= 0) return false;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
#else
            if (__hip_atomic_load(&slots[sequence_lane], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)
                != ready) return false;
            published = __hip_atomic_load(producer_progress, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
            return true;
        }

        // Lane 0 checks publication before advancing the shared cursor. A
        // lost CAS supplies a fresh position, which must be checked again.
        __device__ unsigned try_claim(uint64_t& pos, uint64_t& published, size_t cap,
                                      unsigned limit) const {
            const unsigned max_count = limit < Batch::capacity ? limit : Batch::capacity;
            for (;;) {
                if (static_cast<int64_t>(pos - published) >= 0 && !is_published(pos, published, cap)) {
                    const uint64_t head = __hip_atomic_load(consumer_index, __ATOMIC_RELAXED,
                                                            __HIP_MEMORY_SCOPE_AGENT);
                    if (head == pos) return 0;
                    pos = head;
                    continue;
                }

                // A sequence check alone proves only the first slot. The
                // acquired prefix can authorize more slots in the same CAS.
                const int64_t available = static_cast<int64_t>(published - pos);
                unsigned count = 1;
                if (available > 1) {
                    count = available < max_count ? static_cast<unsigned>(available) : max_count;
                }
                if (__hip_atomic_compare_exchange_strong(consumer_index, &pos, pos + count,
                        __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
                    return count;
                }
            }
        }

        // Equivalent to HIP's __syncwarp() on toolchains that expose it.
        __device__ static void sync_payload_lanes() {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        }
    };

    /**
     * @brief Construct a multi-producer multi-consumer CPU->GPU queue
     *
     * @param capacity Number of wave-slots (must be power of 2)
     * @param notify_interval Pops between GPU->CPU consumer_progress notifications.
     *                        0 = default (at least one, otherwise capacity / 4).
     * @throws queue_error if capacity is not a power of 2 or allocation fails
     */
    __host__ explicit Queue(size_t capacity, size_t notify_interval = 0);
    __host__ ~Queue();

    // Non-copyable, non-movable
    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;
    Queue(Queue&&) noexcept = delete;
    Queue& operator=(Queue&&) noexcept = delete;

    /**
     * @brief Push one 56-byte wave-slot to the queue (CPU-side, thread-safe)
     *
     * Multiple CPU threads may call push() concurrently. Each thread claims
     * a slot via CAS on producer_index, then writes payload and sequence.
     * Uses Vyukov-style protocol: no wasted positions on failure.
     *
     * @param data Input buffer (must be at least 56 bytes)
     * @return true if pushed successfully, false if queue is full
     */
    __host__ bool push(const void* data);

    /**
     * @brief Get the capacity of the queue
     *
     * @return Number of wave-slots in the queue
     */
    __host__ size_t capacity() const { return capacity_; }

    /**
     * @brief Get a lightweight device handle for passing to kernels by value
     *
     * The handle contains pointers and capacity metadata.
     * Pass it by value to kernels so fields land in SGPRs.
     *
     * @return DeviceHandle with pointers to queue storage
     */
    __host__ DeviceHandle device_handle() const;

private:
    void publish_ready_prefix(uint64_t pos);

    // Configuration
    size_t capacity_;                          ///< Number of wave-slots (power of 2)
    size_t log2_capacity_;                     ///< log2(capacity_) for bitwise division
    size_t capacity_mask_;                     ///< capacity_ - 1 for bitwise modulo
    size_t notify_interval_;                   ///< Pops between GPU->CPU notifications

    // Ring buffer storage (extended-scope host memory)
    // Array of capacity_ * 8 uint64_t elements (8 per wave-slot)
    uint64_t* slots_;

    // Producer index (extended-scope host memory, CAS target for multi-producer)
    // Accessed via __atomic builtins in push(); stored as raw pointer because
    // The extended-scope host allocator manages this storage.
    uint64_t* producer_index_;

    // Consumer index (device memory, shared across consumer waves)
    uint64_t* consumer_index_;

    // Consumer progress (extended-scope host memory, GPU writes batched, CPU reads)
    // Updated by GPU after pop() to notify CPU of freed slots.
    // May lag behind consumer_index (batched notification).
    uint64_t* consumer_progress_;

    // Producer progress (extended-scope host memory, CPU writes batched, GPU reads)
    // Updated by CPU after push() to notify GPU of available data.
    // May lag behind producer_index (batched notification).
    uint64_t* producer_progress_;
};

} // namespace kiwi::queue
