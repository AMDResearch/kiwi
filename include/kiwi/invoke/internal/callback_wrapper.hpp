// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "serializer.hip.hpp"
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <cstdint>
#include <cstddef>

namespace kiwi::invoke {

// What a host callback may return instead of void (which means Done). Retry
// must be decided before any side effect: the dispatcher re-runs the callback
// later with the same arguments, before anything newer from its endpoint.
enum class CallbackStatus {
    Done,
    Retry
};

namespace internal {

// Type-erased callback wrapper
class CallbackWrapper {
public:
    CallbackWrapper() : expected_arg_bytes_(0) {}

    // Create wrapper from typed callback function returning void or
    // CallbackStatus
    template<typename... Args, typename R>
    static CallbackWrapper create(std::function<R(Args...)> func) {
        static_assert(std::is_void_v<R> || std::is_same_v<R, CallbackStatus>,
                      "invoke callbacks return void or kiwi::invoke::CallbackStatus");
        CallbackWrapper wrapper;

        // Calculate total argument size
        if constexpr (sizeof...(Args) == 0) {
            wrapper.expected_arg_bytes_ = 0;
        } else {
            wrapper.expected_arg_bytes_ = (sizeof(Args) + ...);
        }

        // Type-erased executor: deserialize arguments and invoke callback
        wrapper.executor_ = [func](const uint8_t* data, size_t bytes) {
            (void)bytes;  // Unused: size validated by caller
            auto args = ArgumentSerializer<Args...>::deserialize(data);
            if constexpr (std::is_void_v<R>) {
                std::apply(func, args);
                return CallbackStatus::Done;
            } else {
                return std::apply(func, args);
            }
        };

        return wrapper;
    }

    // Execute callback with serialized argument data
    CallbackStatus execute(const uint8_t* arg_data, size_t arg_bytes) const {
        if (arg_bytes != expected_arg_bytes_) {
            throw std::runtime_error(
                "Argument size mismatch: expected " +
                std::to_string(expected_arg_bytes_) +
                " bytes, got " +
                std::to_string(arg_bytes)
            );
        }
        return executor_(arg_data, arg_bytes);
    }

    // Get expected argument size in bytes
    size_t expected_arg_bytes() const {
        return expected_arg_bytes_;
    }

private:
    std::function<CallbackStatus(const uint8_t*, size_t)> executor_;
    size_t expected_arg_bytes_;
};

}  // namespace internal
}  // namespace kiwi::invoke
