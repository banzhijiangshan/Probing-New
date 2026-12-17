"""Read torch_npu's Chrome trace into the existing profiler hotspot contract."""

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class AscendEvent:
    name: str
    bucket_kind: str
    self_cpu_time_total: float
    cpu_time_total: float


def trace_events(trace):
    """Keep CPU operators and physical device work, excluding analysis tracks."""
    hardware = {
        row["pid"]
        for row in trace
        if row.get("name") == "process_name"
        and row.get("args", {}).get("name") == "Ascend Hardware"
    }
    threads = defaultdict(list)
    events = []
    for row in trace:
        if row.get("ph") != "X":
            continue
        duration = float(row["dur"])
        name = row["name"]
        if row["pid"] in hardware:
            lower = name.lower()
            kind = "kernel"
            if "hccl" in lower or "hcom" in lower:
                kind = "collective"
            elif "memcpy" in lower:
                kind = "memcpy"
            events.append(AscendEvent(name, kind, duration, duration))
        elif row.get("cat") == "cpu_op":
            threads[row["pid"], row["tid"]].append(row)

    # CPU operator spans nest. Exclusive time excludes immediate child spans.
    for rows in threads.values():
        stack = []
        for row in sorted(rows, key=lambda r: (float(r["ts"]), -float(r["dur"]))):
            start = float(row["ts"])
            duration = float(row["dur"])
            end = start + duration
            while stack and (start >= stack[-1][0] or end > stack[-1][0]):
                stack.pop()
            if stack:
                parent = stack[-1][1]
                parent.self_cpu_time_total = max(
                    0, parent.self_cpu_time_total - duration
                )
            event = AscendEvent(row["name"], "cpu_op", duration, duration)
            stack.append((end, event))
            events.append(event)
    return events
