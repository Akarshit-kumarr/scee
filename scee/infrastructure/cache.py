"""Cache abstraction.

`MemoryCache` is the default. `RedisCache` is a drop-in for the Redis layer named
in the synopsis and activates automatically when SCEE_CACHE_URL starts with
`redis://` and the `redis` package is installed.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional, Protocol


class Cache(Protocol):
    def get(self, key: str) -> Optional[Any]: ...
    def set(self, key: str, value: Any, ttl: int = 60) -> None: ...
    def delete(self, key: str) -> None: ...
    def clear_prefix(self, prefix: str) -> None: ...


class MemoryCache:
    """Thread-safe TTL cache (stands in for Redis in local runs)."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[float, Any]] = {}
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if expires_at < time.time():
                self._data.pop(key, None)
                self.misses += 1
                return None
            self.hits += 1
            return value

    def set(self, key: str, value: Any, ttl: int = 60) -> None:
        with self._lock:
            self._data[key] = (time.time() + ttl, value)

    def delete(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)

    def clear_prefix(self, prefix: str) -> None:
        with self._lock:
            for key in [k for k in self._data if k.startswith(prefix)]:
                self._data.pop(key, None)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"keys": len(self._data), "hits": self.hits, "misses": self.misses}


class RedisCache:  # pragma: no cover - exercised only with a live Redis
    def __init__(self, url: str) -> None:
        import json

        import redis  # type: ignore

        self._json = json
        self._client = redis.Redis.from_url(url, decode_responses=True)

    def get(self, key: str) -> Optional[Any]:
        raw = self._client.get(key)
        return None if raw is None else self._json.loads(raw)

    def set(self, key: str, value: Any, ttl: int = 60) -> None:
        self._client.setex(key, ttl, self._json.dumps(value, default=str))

    def delete(self, key: str) -> None:
        self._client.delete(key)

    def clear_prefix(self, prefix: str) -> None:
        for key in self._client.scan_iter(match=f"{prefix}*"):
            self._client.delete(key)

    def stats(self) -> dict[str, int]:
        return {"keys": int(self._client.dbsize())}


def build_cache(url: str) -> Cache:
    if url.startswith("redis://") or url.startswith("rediss://"):
        try:
            return RedisCache(url)
        except Exception:  # fall back rather than refuse to boot
            pass
    return MemoryCache()


def cached(cache: Cache, key: str, ttl: int, producer: Callable[[], Any]) -> Any:
    hit = cache.get(key)
    if hit is not None:
        return hit
    value = producer()
    cache.set(key, value, ttl)
    return value
