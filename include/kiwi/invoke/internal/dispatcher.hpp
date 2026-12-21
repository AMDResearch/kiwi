// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "callback_registry.hpp"
#include <kiwi/queue/queue.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace kiwi::invoke {
namespace internal {

// CPU-side callback dispatcher. Each queue message is one whole callback:
// its metadata is the callback_id and its bytes are the serialized
// arguments. Until a callback returns CallbackStatus::Retry the dispatcher
// keeps no state between messages, so concurrent progress() calls are safe
// whenever the queue's pop() is. An endpoint that may get a retrying callback
// needs one progress() caller at a time.
template<typename QueueType = kiwi::queue::SPSCD2HQueue>
class CallbackDispatcher {
public:
    CallbackDispatcher(CallbackRegistry& registry, QueueType* queue)
        : registry_(registry), queue_(queue) {}

    // Process pending callbacks, return count executed
    // max_callbacks = -1 means process all available
    // A callback that returns Retry is parked and ends this call. The next
    // call re-runs it before popping anything newer, so one slot suffices.
    size_t progress(int max_callbacks = -1) {
        size_t executed = 0;
        if (__builtin_expect(pending_, 0) && max_callbacks != 0) {
            // Cleared first, so a re-run that throws drops the message like a
            // first run does.
            pending_ = false;
            const CallbackStatus status =
                registry_.get(parked_->callback_id)
                    .execute(parked_->args, parked_->bytes);
            if (status == CallbackStatus::Retry) {
                pending_ = true;
                return 0;
            }
            executed = 1;
        }

        alignas(8) uint8_t args[kiwi::queue::kMaxMessageBytes];
        while (max_callbacks < 0 || static_cast<int>(executed) < max_callbacks) {
            uint32_t meta = 0;
            size_t arg_bytes = 0;
            if (!queue_->pop(args, &meta, &arg_bytes)) {
                break;  // No complete message available (non-blocking)
            }
            const uint8_t callback_id = static_cast<uint8_t>(meta);
            // execute() throws if arg_bytes differs from the registered size.
            const CallbackStatus status =
                registry_.get(callback_id).execute(args, arg_bytes);
            if (__builtin_expect(status == CallbackStatus::Retry, 0)) {
                park(callback_id, args, arg_bytes);
                break;
            }
            executed++;
        }

        return executed;
    }

    // True while a retried message waits for the next progress() call.
    bool has_pending() const { return pending_; }

private:
    struct Parked {
        uint8_t callback_id;
        size_t bytes;
        alignas(8) uint8_t args[kiwi::queue::kMaxMessageBytes];
    };

    void park(uint8_t callback_id, const uint8_t* args, size_t bytes) {
        if (!parked_) {
            parked_ = std::make_unique<Parked>();
        }
        parked_->callback_id = callback_id;
        parked_->bytes = bytes;
        std::memcpy(parked_->args, args, bytes);
        pending_ = true;
    }

    CallbackRegistry& registry_;
    QueueType* queue_;
    bool pending_ = false;
    // Out of line and allocated on first Retry, keeping the hot state compact.
    std::unique_ptr<Parked> parked_;
};

}  // namespace internal
}  // namespace kiwi::invoke
