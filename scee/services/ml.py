"""Model registry - the AI/ML inference service.

Holds the fitted recommender, Evara's retrieval index and the attendance
forecaster behind one lock-protected object. The job scheduler refreshes it
periodically and the event bus triggers an out-of-band refresh whenever the
catalogue changes materially, so inference never blocks a web request on a fit.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any, Optional

from ..ai.evara import EvaraAssistant
from ..ai.forecasting import AttendanceForecaster
from ..ai.llm import ResilientProvider, build_provider
from ..ai.recommender import HybridRecommender
from ..config import Settings, get_settings
from ..data.db import session_scope, utcnow
from ..data.repositories import Repositories
from ..infrastructure.bus import (
    TOPIC_EVENT_CREATED,
    TOPIC_EVENT_UPDATED,
    TOPIC_MODEL_REFRESH,
    TOPIC_REGISTRATION,
    InProcessBus,
    Message,
)
from ..infrastructure.logging import get_logger

log = get_logger("scee.services.ml")


class ModelRegistry:
    """Thread-safe container for the three fitted models."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self.recommender = HybridRecommender()
        self.forecaster = AttendanceForecaster()
        self.evara = EvaraAssistant(
            provider=ResilientProvider(build_provider(self.settings))
        )
        self.last_refresh: Optional[datetime] = None
        self.refresh_count = 0
        self._pending = False

    # -- training ----------------------------------------------------------- #
    def refresh(self, repos: Optional[Repositories] = None) -> dict[str, Any]:
        """Refit every model from the current database snapshot."""
        if repos is not None:
            return self._refresh_with(repos)
        with session_scope() as session:
            return self._refresh_with(Repositories(session))

    def _refresh_with(self, repos: Repositories) -> dict[str, Any]:
        with self._lock:
            started = utcnow()

            events = list(repos.events.all_for_index())
            interactions = repos.registrations.interaction_pairs()
            self.recommender.fit(events, interactions, now=started)

            self.evara.index_corpus(events, list(repos.knowledge.all()), now=started)
            self.forecaster.fit(repos.attendance.history(), now=started)

            self.last_refresh = started
            self.refresh_count += 1
            self._pending = False

            summary = {
                "refreshed_at": started.isoformat(),
                "duration_ms": round((utcnow() - started).total_seconds() * 1000, 1),
                "events": len(events),
                "interactions": len(interactions),
                "recommender": self.recommender.stats,
                "evara": self.evara.stats,
                "forecaster": self.forecaster.stats,
            }
            log.info(
                "models refreshed: %d events, %d interactions, %d docs in %.0fms",
                len(events), len(interactions), len(self.evara.index),
                summary["duration_ms"],
            )
            return summary

    def refresh_if_stale(self, max_age_seconds: int = 300) -> bool:
        if self.last_refresh is None:
            self.refresh()
            return True
        age = (utcnow() - self.last_refresh).total_seconds()
        if age > max_age_seconds or self._pending:
            self.refresh()
            return True
        return False

    def mark_stale(self) -> None:
        """Flag that a refresh is wanted without doing it on the request path."""
        self._pending = True

    # -- bus wiring --------------------------------------------------------- #
    def subscribe(self, bus: InProcessBus) -> None:
        def on_change(_message: Message) -> None:
            self.mark_stale()

        for topic in (TOPIC_EVENT_CREATED, TOPIC_EVENT_UPDATED, TOPIC_REGISTRATION):
            bus.subscribe(topic, on_change)

        def on_refresh_request(_message: Message) -> None:
            try:
                self.refresh()
            except Exception:
                log.exception("scheduled model refresh failed")

        bus.subscribe(TOPIC_MODEL_REFRESH, on_refresh_request)

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "last_refresh": self.last_refresh.isoformat() if self.last_refresh else None,
                "refresh_count": self.refresh_count,
                "refresh_pending": self._pending,
                "recommender": self.recommender.stats,
                "evara": self.evara.stats,
                "forecaster": self.forecaster.stats,
            }


_registry: Optional[ModelRegistry] = None
_registry_lock = threading.Lock()


def get_registry() -> ModelRegistry:
    """Process-wide singleton (a real deployment would run this as its own service)."""
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = ModelRegistry()
    return _registry


def reset_registry() -> None:
    """Used by tests to isolate model state between cases."""
    global _registry
    _registry = None
