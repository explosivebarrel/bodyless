"""Tests for thread-safe AppContext (context.py)."""

import threading
import time
from mlbodytracking.context import AppContext


def test_app_context_dict_interface():
    ctx = AppContext({"foo": 1, "bar": "test"})
    assert ctx["foo"] == 1
    assert ctx.get("bar") == "test"
    assert ctx.get("baz", 42) == 42
    assert len(ctx) == 2
    assert set(ctx.keys()) == {"foo", "bar"}

    ctx["baz"] = 100
    assert ctx["baz"] == 100
    del ctx["foo"]
    assert "foo" not in ctx


def test_app_context_swap_solver_and_filters():
    class DummyPipeline:
        solver = None
        filters = None

    pipe = DummyPipeline()
    ctx = AppContext({"solver": "old_solver", "pipeline": pipe, "filters": None})

    ctx.swap_solver("new_solver")
    assert ctx["solver"] == "new_solver"
    assert pipe.solver == "new_solver"

    ctx.swap_filters("new_filters")
    assert ctx["filters"] == "new_filters"
    assert pipe.filters == "new_filters"


def test_app_context_thread_safety():
    ctx = AppContext({"counter": 0})

    def worker():
        for _ in range(500):
            with ctx.lock:
                ctx["counter"] += 1
            time.sleep(0.0001)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert ctx["counter"] == 2500
