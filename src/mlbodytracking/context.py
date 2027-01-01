"""Thread-safe application context coordinating shared runtime state."""

import threading
from typing import Any, MutableMapping


class AppContext(MutableMapping[str, Any]):
    """Thread-safe context holding shared pipeline and server state.

    Supports dictionary-like access (`ctx["key"]`, `ctx.get("key")`) for full
    compatibility with existing endpoints and tests, while adding synchronized
    swaps for atomic hot-reloads without race conditions across threads.
    """

    def __init__(self, initial: dict[str, Any] | None = None):
        self._data: dict[str, Any] = dict(initial or {})
        self._lock = threading.RLock()

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value

    def __delitem__(self, key: str) -> None:
        with self._lock:
            del self._data[key]

    def __iter__(self):
        with self._lock:
            return iter(list(self._data.keys()))

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def update(self, *args, **kwargs) -> None:
        with self._lock:
            self._data.update(*args, **kwargs)

    @property
    def lock(self) -> threading.RLock:
        """The synchronization lock for multi-step atomic operations."""
        return self._lock

    def swap_solver(self, new_solver) -> None:
        """Atomically swap the solver in both context and pipeline."""
        with self._lock:
            self._data["solver"] = new_solver
            pipe = self._data.get("pipeline")
            if pipe is not None:
                pipe.solver = new_solver

    def swap_filters(self, new_filters) -> None:
        """Atomically swap filters in both context and pipeline."""
        with self._lock:
            self._data["filters"] = new_filters
            pipe = self._data.get("pipeline")
            if pipe is not None:
                pipe.filters = new_filters

    # ---- Typed accessors for core runtime dependencies ----

    @property
    def config(self) -> Any:
        return self.get("config")

    @property
    def solver(self) -> Any:
        return self.get("solver")

    @property
    def filters(self) -> Any:
        return self.get("filters")

    @property
    def pipeline(self) -> Any:
        return self.get("pipeline")

    @property
    def multi_hub(self) -> Any:
        return self.get("multi_hub")

    @property
    def vr_overlay(self) -> Any:
        return self.get("vr_overlay")

    @property
    def virtual_cam(self) -> Any:
        return self.get("virtual_cam")

    @property
    def triangulate_extrinsics_map(self) -> dict[int, tuple]:
        val = self.get("triangulate_extrinsics_map")
        return val if isinstance(val, dict) else {}
