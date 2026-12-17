"""Two-rank HCCL throughput, using completed 4-MiB FP32 sum reductions."""

import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
data = torch.zeros(1024 * 1024, device=f"npu:{rank}")
assert dist.get_world_size() == 2
# Check a non-zero reduction before benchmarking the reusable zero buffer.
data[0] = rank + 1
dist.all_reduce(data)
assert data[0].item() == 3
data.zero_()


def elapsed_ms(count):
    dist.barrier()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(count):
        dist.all_reduce(data)
    torch.npu.synchronize()
    local = (time.perf_counter() - started) * 1000 / count
    slowest = torch.tensor(local, dtype=torch.float32, device=data.device)
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    return slowest.item()


elapsed_ms(30)
detail = os.environ.get("BENCH_DETAIL") == "1"
if detail:
    from torch_npu import profiler

    capture = profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
    )
    capture.start()
samples = [elapsed_ms(100) for _ in range(9)]
if detail:
    capture.stop()
if rank == 0:
    paths = Path("/proc/self/maps").read_text().splitlines()
    libraries = sorted({line.split()[-1] for line in paths if "/libprofapi.so" in line})
    print("HCCL_BENCH", json.dumps(dict(mode=os.environ["BENCH_MODE"], detail=detail, libraries=libraries,
                                        group_ms=samples, median_ms=statistics.median(samples))), flush=True)
dist.destroy_process_group()
