# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Host Transfer

from __future__ import annotations

import math
from collections.abc import Callable

import torch


_MIB = 1024**2


def block_frames(output: torch.Tensor, available: int | None) -> int:
    frame_bytes = math.prod(output.shape[1:]) * 4
    budget = min(128 * _MIB, available // 64 if available is not None else 32 * _MIB)
    if frame_bytes * 2 > budget or len(output) < 2:
        return 0
    return min(8, len(output), budget // (2 * frame_bytes))


class HostTransfer:
    def __init__(self, output: torch.Tensor, device: torch.device, count: int,
                 completed: Callable[[int], None]) -> None:
        self.output = output
        self.device = device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
        self.count = count
        self.completed = completed
        self.buffers = [torch.empty((count, *output.shape[1:]), dtype=torch.float32,
                                    device="cpu", pin_memory=True) for _ in range(2)]
        self.stream = torch.cuda.Stream(device=self.device)
        self.events = [torch.cuda.Event() for _ in self.buffers]
        self.starts = [0, 0]
        self.used = [0, 0]
        self.slot = 0

    @classmethod
    def create(cls, output: torch.Tensor, device: torch.device, available: int | None,
               completed: Callable[[int], None]) -> HostTransfer | None:
        count = block_frames(output, available)
        if count == 0:
            return None
        try:
            return cls(output, device, count, completed)
        except (RuntimeError, MemoryError):
            return None

    def _drain(self, slot: int) -> None:
        count = self.used[slot]
        if not count:
            return
        self.events[slot].synchronize()
        start = self.starts[slot]
        self.output[start:start + count].copy_(self.buffers[slot][:count])
        self.used[slot] = 0
        self.completed(start + count)

    def submit(self, index: int, frame: torch.Tensor) -> None:
        slot = self.slot
        if self.used[slot] == self.count:
            slot = self.slot = 1 - slot
            self._drain(slot)
        offset = self.used[slot]
        if not offset:
            self.starts[slot] = index
        if frame.device != self.device or frame.dtype != torch.float32:
            raise RuntimeError("TrueHDR transfer received an incompatible CUDA frame")
        frame = frame.contiguous()
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.buffers[slot][offset].copy_(frame, non_blocking=True)
            frame.record_stream(self.stream)
            self.events[slot].record(self.stream)
        self.used[slot] += 1

    def finish(self) -> None:
        for slot in sorted(range(2), key=self.starts.__getitem__):
            self._drain(slot)
        self.close()

    def close(self) -> None:
        self.stream.synchronize()
