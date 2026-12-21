// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "comm/context.hip.hpp"
#include "lci.hpp"

namespace kiwi::ep::internal {

void proxy_network_progress();

void proxy_network_record_posted_write(lci::error_t error);
void proxy_network_record_injected_write(lci::error_t error);

// Reserves `writes` WRITEs of `phase` of round epoch `round` under the send
// fence and sets the user_context to post each of them with (nullptr when the
// fence is disabled). Returns false, reserving nothing, while the fence holds
// them back.
bool proxy_network_fence_try_reserve(send_phase_t phase, uint32_t round,
                                     uint64_t writes, void** user_context);

} // namespace kiwi::ep::internal
