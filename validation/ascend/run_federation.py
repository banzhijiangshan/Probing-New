"""Run the two-rank acceptance test with PyTorch's non-libuv TCPStore."""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

from torch.distributed import TCPStore

if __name__ == "__main__":
    # The parent owns the store until both ranks have shut down.
    store = TCPStore(
        "127.0.0.1", 0, None, True, timedelta(seconds=30),
        wait_for_workers=False, use_libuv=False,
    )
    env = dict(
        os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(store.port),
        TORCHELASTIC_USE_AGENT_STORE="True", WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
        GROUP_RANK="0", GROUP_WORLD_SIZE="1", TORCH_HCCL_TRACE_BUFFER_SIZE="1024",
        PROBING="2", PROBING_PORT=os.environ.get("PROBING_PORT", "18212"),
        PROBING_ADVERTISE_ADDR="127.0.0.1", PROBING_CLUSTER_REPORT_INTERVAL_SEC="1",
    )
    test = Path(__file__).with_name("federation.py")
    children = []
    try:
        for rank in range(2):
            child_env = dict(env, LOCAL_RANK=str(rank), RANK=str(rank))
            children.append(subprocess.Popen([sys.executable, str(test)], env=child_env))
        codes = [child.wait(timeout=90) for child in children]
        if any(codes):
            raise SystemExit(f"Federation check failed with rank exit codes {codes}")
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
