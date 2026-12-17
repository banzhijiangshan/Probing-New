"""Exercise the actual MCP dispatcher. Initialization alone cannot verify it."""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from spec_loader import load_api_spec


@pytest.mark.integration
def test_mcp_lists_and_dispatches_read_tools():
    spec = load_api_spec()
    endpoint = next(r for r in spec["top_level"] if r["path"] == "/mcp")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    url = f"http://{address}/mcp"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    def rpc(method, params, request_id=None):
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            body["id"] = request_id
        request = urllib.request.Request(url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=5) as response:
            if session := response.headers.get("Mcp-Session-Id"):
                headers["Mcp-Session-Id"] = session
            if request_id is None:
                return
            for line in response:
                payload = line.removeprefix(b"data:").strip()
                if payload.startswith(b"{"):
                    message = json.loads(payload)
                    if message.get("id") == request_id:
                        assert "error" not in message, message
                        return message["result"]
        pytest.fail(f"No response for {method}")

    env = dict(os.environ, PROBING="1", PROBING_SERVER_ADDR=address, WORLD_SIZE="1")
    env.pop("PROBING_PORT", None)
    env.pop("PROBING_AUTH_TOKEN", None)
    child = subprocess.Popen(
        [sys.executable, "-c", "import probing, time; time.sleep(60)"], env=env
    )
    try:
        init = {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "contract-test", "version": "1"},
        }
        deadline = time.monotonic() + 15
        while True:
            try:
                rpc("initialize", init, 1)
                break
            except urllib.error.URLError as exc:
                if (
                    not isinstance(exc.reason, ConnectionRefusedError)
                    or time.monotonic() >= deadline
                ):
                    raise
                time.sleep(0.1)
        rpc("notifications/initialized", {})
        tools = rpc("tools/list", {}, 2)["tools"]
        assert set(endpoint["read_tools"]) <= {tool["name"] for tool in tools}
        reply = rpc("tools/call", {"name": "list_cluster_nodes", "arguments": {}}, 3)
        assert not reply.get("isError"), reply
        assert "nodes" in json.loads(reply["content"][0]["text"])
        args = {"schema": "probing", "table": "table_docs"}
        reply = rpc("tools/call", {"name": "describe_tables", "arguments": args}, 4)
        assert not reply.get("isError"), reply
        cols = json.loads(reply["content"][0]["text"])["columns"]
        assert cols["columns"] == endpoint["column_metadata"]
        rows = cols["rows"]
        assert rows and all(row["table_schema"] == "probing" for row in rows)
        assert all(row["table_name"] == "table_docs" for row in rows)
        assert any(
            row["column_name"] == "synonyms" and row["data_type"] for row in rows
        )
        resource = rpc(
            "resources/read", {"uri": "probing://schema/probing/table_docs"}, 5
        )
        assert json.loads(resource["contents"][0]["text"])["columns"]["rows"] == rows
    finally:
        child.terminate()
        child.wait(timeout=10)
