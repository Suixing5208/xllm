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

"""Token slot to physical slot translation on Ascend NPU."""

from collections.abc import Sequence

import torch
import triton

if __package__:
    from .slot_kernel import _translate_slots
else:
    from slot_kernel import _translate_slots

_I32_MAX = 2**31 - 1


def _validate(inputs: Sequence[torch.Tensor], attributes: dict[str, int]) -> tuple[int, bool]:
    if not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence")
    if len(inputs) != 2:
        raise ValueError("expected [slots, M]")
    if not isinstance(attributes, dict) or set(attributes) != {"block_size"}:
        raise ValueError('attributes must be {"block_size": S}')
    block_size = attributes["block_size"]
    if isinstance(block_size, bool) or type(block_size) is not int:
        raise ValueError("block_size must be an integer")
    if not 1 <= block_size <= _I32_MAX:
        raise ValueError("block_size out of range")
    slots, mapping = inputs
    for tensor in (slots, mapping):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("inputs must be tensors")
        if tensor.dtype != torch.int32:
            raise TypeError("inputs must be int32")
        if tensor.device.type != "npu":
            raise ValueError("NPU inputs required")
        if not tensor.is_contiguous():
            raise ValueError("contiguous inputs required")
        if tensor.numel() > _I32_MAX:
            raise ValueError("input indexing exceeds int32")
    if slots.device != mapping.device:
        raise ValueError("inputs must share a device")
    if slots.ndim != 1:
        raise ValueError("slots must have shape [N]")
    if mapping.ndim not in (1, 2) or mapping.shape[-1] < 1:
        raise ValueError("M must have shape [B] or [L,B]")
    if mapping.ndim == 2 and mapping.shape[0] < 1:
        raise ValueError("M must have at least one layer")
    # One-time prepare preflight; prepared.run observes later legal updates.
    slot_values = slots.detach().cpu().tolist()
    map_values = mapping.detach().cpu().reshape(-1).tolist()
    if any(value < 0 for value in map_values):
        raise ValueError("M must be nonnegative")
    blocks = mapping.shape[-1]
    if any(value >= 0 and value // block_size >= blocks for value in slot_values):
        raise ValueError("logical slot out of range")
    if any(value * block_size + block_size - 1 > _I32_MAX for value in map_values):
        raise ValueError("translated slot overflows int32")
    layers = 1 if mapping.ndim == 1 else mapping.shape[0]
    if layers * slots.numel() > _I32_MAX:
        raise ValueError("output indexing exceeds int32")
    return block_size, mapping.ndim == 1


class _Prepared:
    def __init__(self, slots: torch.Tensor, mapping: torch.Tensor, block_size: int, single: bool) -> None:
        self._slots, self._mapping = slots, mapping
        self._block_size, self._single = block_size, single
        self._slots_shape, self._mapping_shape = tuple(slots.shape), tuple(mapping.shape)
        self._device, self._dtype = slots.device, slots.dtype
        self._n = slots.numel()
        self._b = mapping.shape[-1]
        self._shape = tuple(slots.shape) if single else (mapping.shape[0], *slots.shape)
        self._total = slots.numel() * (1 if single else mapping.shape[0])
        self._shift = block_size.bit_length() - 1 if block_size & (block_size - 1) == 0 else -1
        self._magic = ((1 << 32) + block_size - 1) // block_size
        self._grid = (triton.cdiv(self._n, 1024), 1 if single else mapping.shape[0])
        self._map_tile = triton.next_power_of_2(min(self._b, 8192))

    def run(self) -> torch.Tensor:
        slots, mapping = self._slots, self._mapping
        if (
            tuple(slots.shape) != self._slots_shape
            or tuple(mapping.shape) != self._mapping_shape
            or slots.device != self._device
            or mapping.device != self._device
            or slots.dtype != self._dtype
            or mapping.dtype != self._dtype
        ):
            raise ValueError("prepared input metadata changed; call prepare again")
        output = torch.empty(self._shape, dtype=torch.int32, device=self._device)
        if self._total:
            _translate_slots[self._grid](
                slots,
                mapping,
                output,
                self._n,
                self._b,
                self._block_size,
                self._shift,
                self._magic,
                1024,
                self._map_tile,
            )
        return output


def prepare(inputs: Sequence[torch.Tensor], attributes: dict[str, int]) -> _Prepared:
    block_size, single = _validate(inputs, attributes)
    return _Prepared(inputs[0], inputs[1], block_size, single)


def run(inputs: Sequence[torch.Tensor], attributes: dict[str, int]) -> torch.Tensor:
    return prepare(inputs, attributes).run()
