"""Exercise rank discovery and the local Web/MCP endpoints of this test job."""

import json
import os
import time
import urllib.request

import probing
from probing.profiling.flight_recorder import snapshot
import torch
import torch.distributed as dist


def mcp_tool(base, headers, request_id, name, arguments):
    body = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    req = urllib.request.Request(base + "/mcp", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=10) as response:
        for line in response:
            if line.startswith(b"data:"):
                line = line[5:].strip()
            if not line.startswith(b"{"):
                continue
            message = json.loads(line)
            if message.get("id") != request_id:
                continue
            assert "error" not in message, message
            result = message["result"]
            assert not result.get("isError"), result
            return json.loads(result["content"][0]["text"])
    raise AssertionError(f"No reply to {name}")


rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
x = torch.ones(2, device=f"npu:{rank}")
dist.all_reduce(x)
torch.npu.synchronize()
assert x.tolist() == [2, 2]
print(f"ALLREDUCE rank={rank} value={x.tolist()}", flush=True)
snapshot(include_stack_traces=False)
dist.barrier()
if rank == 0:
    base = "http://127.0.0.1:" + os.environ["PROBING_PORT"]
    with urllib.request.urlopen(base + "/", timeout=5) as response:
        assert response.status == 200 and "html" in response.headers.get_content_type()
        print("WEB", response.status, flush=True)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    request = urllib.request.Request(
        base + "/mcp",
        data=json.dumps(dict(jsonrpc="2.0", id=1, method="initialize", params=dict(
            protocolVersion="2025-03-26", capabilities={},
            clientInfo=dict(name="integration-test", version="1")
        ))).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        assert b"serverInfo" in response.read()
        session = response.headers.get("Mcp-Session-Id")
        print("MCP initialize", response.status, flush=True)
    if session:
        headers["Mcp-Session-Id"] = session
    ready = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    notification = urllib.request.Request(
        base + "/mcp", data=json.dumps(ready).encode(), headers=headers
    )
    with urllib.request.urlopen(notification, timeout=5) as response:
        assert response.status in (200, 202, 204)
    sql = "SELECT DISTINCT _rank FROM global.python.torch_nccl_flight_record"
    deadline = time.monotonic() + 45
    while True:
        ranks = sorted(int(r) for r in probing.query(sql)["_rank"])
        if ranks == [0, 1]:
            break
        if time.monotonic() > deadline:
            raise RuntimeError(f"Ranks returned by federation: {ranks}")
        time.sleep(1)
    print("FEDERATION", ranks, flush=True)
    members = mcp_tool(base, headers, 2, "list_cluster_nodes", {})
    registered = sorted(node["rank"] for node in members["nodes"])
    assert registered == [0, 1], members
    print("MCP list_cluster_nodes", registered, flush=True)
    result = mcp_tool(base, headers, 3, "cluster_query", {
        "sql": "SELECT DISTINCT rank FROM python.torch_nccl_flight_record",
        "cluster": True,
    })
    meta = result["meta"]
    ranks = sorted({row["rank"] for row in result["dataframe"]["rows"]})
    print("MCP cluster_query", ranks, meta, flush=True)
    assert ranks == [0, 1] and meta["nodes_queried"] == 2
    assert not meta["partial"] and not meta["nodes_failed"] and not meta["peer_batches_dropped"]
dist.barrier()
dist.destroy_process_group()
