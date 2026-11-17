# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused Triton Ascend kernel for logical-to-physical token slots."""

import triton
import triton.language as tl


@triton.jit
def _translate_slots(
    X: tl.tensor,
    M: tl.tensor,
    Y: tl.tensor,
    N: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    SHIFT: tl.constexpr,
    MAGIC: tl.constexpr,
    TILE: tl.constexpr,
    MAP_TILE: tl.constexpr,
) -> None:
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < N
    layer = tl.program_id(1)
    x = tl.load(X + i, valid, other=-1)
    u = tl.maximum(x, 0)
    if SHIFT >= 0:
        page = u >> SHIFT
        offset = u & (S - 1)
    else:
        # ceil(2**32/S) gives a quotient at most one above floor(u/S).
        # Signed int64 intermediates also cover the possible one-page excess.
        page = ((u.to(tl.int64) * MAGIC) >> 32).to(tl.int32)
        page = page - (page.to(tl.int64) * S > u.to(tl.int64)).to(tl.int32)
        offset = u - page * S
    if B <= 8192:
        ids = tl.arange(0, MAP_TILE)
        table = tl.load(M + layer * B + ids, ids < B, other=0)
        # This backend exposes gather for fp32 but not int32. A bitcast
        # preserves all 32 bits (including INT32_MAX), without conversion.
        mapped = tl.gather(table.to(tl.float32, bitcast=True), page, axis=0)
        mapped = mapped.to(tl.int32, bitcast=True)
    else:
        # Do not attempt to fit arbitrarily large mapping tables in UB.
        mapped = tl.load(M + layer * B + page, valid & (x >= 0), other=0)
    # prepare proves mapped*S+S-1 fits int32, so address arithmetic is exact.
    result = mapped * S + offset.to(tl.int32)
    result = tl.where(x >= 0, result, -1)
    tl.store(Y + layer * N + i, result, valid)
