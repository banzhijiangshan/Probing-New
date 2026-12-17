"""Measure asynchronous device work using a CUDA stream-value gate or NPU external event."""

from __future__ import annotations

from dataclasses import dataclass

from probing.timing.backend import event_pair, record_event
from probing.timing.gates import acquire_gate

METHOD = "cuda_event_wait_value32_ffi"


@dataclass(frozen=True)
class TimingRecord:
    """One measured workload call: elapsed time, method used, and return value."""

    elapsed_ms: float
    method: str
    value: object


class AcceleratorTimer:
    """Time workloads on the selected device, excluding host enqueue latency."""

    def __init__(self, torch, device: int):
        self._torch = torch
        self._device = device
        npu = getattr(torch, "npu", None)
        self._release_stream = None
        if npu is not None and npu.is_available():
            with npu.device(device):
                self._release_stream = npu.Stream()
            self._gate = None
        else:
            self._gate = acquire_gate(torch, device)

    @property
    def method(self) -> str:
        return "npu_external_event" if self._release_stream is not None else METHOD

    def run(self, fn, *args, **kwargs) -> TimingRecord:
        """Run one workload and return its :class:`TimingRecord`."""
        start, end, stream = event_pair(self._torch, self._device)
        if self._release_stream is None:
            self._gate.reset(stream)
            self._gate.block(stream)
            release = self._gate.release
        else:
            # A fresh external event keeps overlapping calls independent.
            gate = self._torch.npu.ExternalEvent()
            gate.wait(stream)

            def release():
                gate.record(self._release_stream)

        try:
            record_event(start, stream)
            value = fn(*args, **kwargs)
            record_event(end, stream)
        finally:
            release()
        end.synchronize()
        elapsed_ms = float(start.elapsed_time(end))
        return TimingRecord(elapsed_ms, self.method, value)
