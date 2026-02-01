"""
Lightweight profiling/logger for performance timing.
Writes JSONL-like lines to a log file when enabled.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager

from booth_config import PROFILE_ENABLED, PROFILE_LOG_PATH


class Profiler:
    def __init__(self, enabled: bool | None = None, log_path: str | None = None) -> None:
        self.enabled = PROFILE_ENABLED if enabled is None else enabled
        self.log_path = PROFILE_LOG_PATH if log_path is None else log_path

    def log(self, event: str, **fields) -> None:
        if not self.enabled:
            return
        record = {"ts": time.time(), "event": event}
        record.update(fields)
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=True) + "\n")
        except Exception:
            # Logging must never crash the booth
            return

    @contextmanager
    def span(self, name: str, **fields):
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self.log(name, duration_ms=round(duration_ms, 2), **fields)


PROFILER = Profiler()
