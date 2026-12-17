"""Check real torchrun rendezvous independently of GPU/NPU availability."""

import time

import probing
import torch.distributed as dist

dist.init_process_group("gloo")
try:
    if dist.get_rank() == 0:
        deadline = time.monotonic() + 30
        while True:
            ranks = sorted(probing.query("SELECT rank FROM cluster.nodes")["rank"])
            if ranks == [0, 1]:
                break
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"Expected both torchrun ranks, registered {ranks}"
                )
            time.sleep(0.25)
    dist.barrier()
finally:
    dist.destroy_process_group()
