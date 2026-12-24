"""Per-browser-tab session data that the backend keeps between requests.

The chat history itself lives in the LangGraph checkpointer (thread_id = session_id). This store keeps the last
photo result, so the assistant's my_result route can explain it.
"""
from __future__ import annotations

import threading
import time

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class SessionStore:
    def __init__(self, ttl_seconds: int = 7200, max_sessions: int = 500, clock=time.monotonic):
        self._ttl, self._max, self._clock = ttl_seconds, max_sessions, clock
        self._data: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def set_prediction(self, session_id: str, prediction: dict) -> None:
        with self._lock:
            self._prune()
            self._data[session_id] = (self._clock(), dict(prediction))
            while len(self._data) > self._max:
                oldest = min(self._data, key=lambda k: self._data[k][0])
                del self._data[oldest]

    def last_prediction(self, session_id: str) -> dict | None:
        with self._lock:
            self._prune()
            item = self._data.get(session_id)
            return dict(item[1]) if item else None

    def _prune(self) -> None:
        cutoff = self._clock() - self._ttl
        for key in [k for k, (t, _) in self._data.items() if t < cutoff]:
            del self._data[key]

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
