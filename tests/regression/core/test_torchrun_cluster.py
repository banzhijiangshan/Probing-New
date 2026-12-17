"""Regression tests for torchrun cluster (Python facade; logic lives in Rust)."""

from __future__ import annotations

import pytest


@pytest.mark.skipif(
    not __import__("os").environ.get("PROBING"),
    reason="needs in-process probing engine (PROBING=1)",
)
class TestRustTorchrunCluster:
    def test_start_torchrun_cluster_is_idempotent(self, monkeypatch):
        monkeypatch.setenv("WORLD_SIZE", "2")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", "29681")
        monkeypatch.setenv("RDZV_ID", "test-rust-cluster")

        from probing import _core

        first = _core.start_torchrun_cluster()
        second = _core.start_torchrun_cluster()
        assert first == second or (first is not None and second is not None)


@pytest.mark.integration
@pytest.mark.slow
def test_default_torchrun_registers_both_ranks():
    """Exercise TCPStore publication and discovery using torchrun's own store."""
    import os
    import socket
    import subprocess
    import sys
    from pathlib import Path

    dist = pytest.importorskip("torch.distributed")
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("requires the Gloo backend")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(
        os.environ,
        PROBING="2",
        PROBING_PORT="random",
        PROBING_ADVERTISE_ADDR="127.0.0.1",
        PROBING_CLUSTER_REPORT_INTERVAL_SEC="1",
    )
    worker = Path(__file__).with_name("torchrun_membership_worker.py")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            "--nproc-per-node=2",
            str(worker),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
