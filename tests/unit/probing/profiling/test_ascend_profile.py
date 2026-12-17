from probing.profiling.torch_profiler.ascend import trace_events


def test_hardware_filter_and_nested_cpu_self_time():
    def span(pid, name, start, duration, cat="cpu_op"):
        return dict(ph="X", pid=pid, tid=1, name=name, ts=start, dur=duration, cat=cat)

    trace = [
        dict(ph="M", pid=7, name="process_name", args={"name": "Ascend Hardware"}),
        span(1, "inner", 2, 3),
        span(1, "outer", 0, 10),
        span(7, "matmul", 1, 5, None),
        span(7, "HcomAllReduce", 7, 2, None),
        span(8, "Computing", 1, 5, None),
    ]
    events = {e.name: e for e in trace_events(trace)}
    assert set(events) == {"inner", "outer", "matmul", "HcomAllReduce"}
    assert events["outer"].self_cpu_time_total == 7
    assert events["outer"].cpu_time_total == 10
    assert events["matmul"].bucket_kind == "kernel"
    assert events["HcomAllReduce"].bucket_kind == "collective"
