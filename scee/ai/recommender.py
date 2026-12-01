"""Hybrid personalised event recommendation.

Implements the three signal families named in the synopsis:

  collaborative  - item-item co-registration similarity over the registration
                   matrix ("students like you also registered for ...")
  content        - cosine similarity between the student interest/history
                   profile and event text, via the TF-IDF vector index
  contextual     - department match, academic-year fit, recency/time-to-event,
                   venue load, popularity and calendar-conflict penalties

Scores are blended with configurable weights. A cold-start student (no history)
automatically shifts weight onto content and context, which is the behaviour the
synopsis calls the content-based fallback.

Every recommendation carries human-readable `reasons`, so the UI can explain
why an event was surfaced.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Optional, Sequence

from ..data.models import Event, User
from ..data.vectorstore import Document, LocalVectorIndex, tokenize


@dataclass
class Weights:
    collaborative: float = 0.35
    content: float = 0.30
    context: float = 0.25
    popularity: float = 0.10

    def cold_start(self) -> "Weights":
        """No registration history - lean on content and context instead."""
        return Weights(collaborative=0.0, content=0.45, context=0.40, popularity=0.15)

    def normalised(self) -> "Weights":
        total = self.collaborative + self.content + self.context + self.popularity
        if total <= 0:
            return Weights()
        return Weights(
            collaborative=self.collaborative / total,
            content=self.content / total,
            context=self.context / total,
            popularity=self.popularity / total,
        )


@dataclass
class Scored:
    event: Event
    score: float
    components: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


class HybridRecommender:
    """Fit once from the current data snapshot, then score many students.

    `fit` is cheap enough (a sparse co-occurrence pass plus one TF-IDF build)
    to run on a schedule - the job scheduler refreshes it every few minutes.
    """

    def __init__(self, weights: Optional[Weights] = None) -> None:
        self.weights = (weights or Weights()).normalised()
        self.index = LocalVectorIndex()
        self._events: dict[int, Event] = {}
        self._cooccurrence: dict[int, dict[int, float]] = {}
        self._event_popularity: dict[int, int] = {}
        self._max_popularity = 1
        self._user_events: dict[int, set[int]] = {}
        self.fitted_at: Optional[datetime] = None

    # -- training ----------------------------------------------------------- #
    def fit(
        self,
        events: Sequence[Event],
        interactions: Iterable[tuple[int, int]],
        now: Optional[datetime] = None,
    ) -> "HybridRecommender":
        now = now or datetime.utcnow()
        self._events = {event.id: event for event in events}

        self.index.clear()
        self.index.upsert(
            Document(
                doc_id=str(event.id),
                text=event.searchable_text,
                metadata={"category": event.category, "department": event.department or ""},
            )
            for event in events
        )

        user_events: dict[int, set[int]] = defaultdict(set)
        popularity: dict[int, int] = defaultdict(int)
        for user_id, event_id in interactions:
            user_events[user_id].add(event_id)
            popularity[event_id] += 1

        self._user_events = {uid: set(evs) for uid, evs in user_events.items()}
        self._event_popularity = dict(popularity)
        self._max_popularity = max(popularity.values(), default=1)
        self._cooccurrence = self._build_cooccurrence(user_events, popularity)
        self.fitted_at = now
        return self

    @staticmethod
    def _build_cooccurrence(
        user_events: dict[int, set[int]], popularity: dict[int, int]
    ) -> dict[int, dict[int, float]]:
        """Cosine-normalised item-item co-registration counts."""
        raw: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        for events in user_events.values():
            items = list(events)
            for i, left in enumerate(items):
                for right in items[i + 1:]:
                    raw[left][right] += 1.0
                    raw[right][left] += 1.0

        normalised: dict[int, dict[int, float]] = {}
        for left, neighbours in raw.items():
            left_count = popularity.get(left, 1)
            row: dict[int, float] = {}
            for right, count in neighbours.items():
                denom = (left_count * popularity.get(right, 1)) ** 0.5
                if denom > 0:
                    row[right] = count / denom
            normalised[left] = row
        return normalised

    # -- scoring ------------------------------------------------------------ #
    def recommend(
        self,
        user: User,
        candidate_events: Sequence[Event],
        *,
        exclude_event_ids: Optional[set[int]] = None,
        user_history: Optional[set[int]] = None,
        top_k: int = 10,
        now: Optional[datetime] = None,
    ) -> list[Scored]:
        now = now or datetime.utcnow()
        history = user_history if user_history is not None else self._user_events.get(user.id, set())
        excluded = exclude_event_ids or set()
        weights = (self.weights if history else self.weights.cold_start()).normalised()

        profile_text = self._profile_text(user, history)
        content_scores = self._content_scores(profile_text, candidate_events)
        busy_windows = self._busy_windows(history)

        scored: list[Scored] = []
        for event in candidate_events:
            if event.id in excluded:
                continue

            collaborative = self._collaborative_score(event.id, history)
            content = content_scores.get(event.id, 0.0)
            context, context_reasons = self._context_score(user, event, now, busy_windows)
            popularity = self._event_popularity.get(event.id, 0) / self._max_popularity

            total = (
                weights.collaborative * collaborative
                + weights.content * content
                + weights.context * context
                + weights.popularity * popularity
            )

            reasons = list(context_reasons)
            if collaborative > 0.15:
                reasons.insert(0, "Students with similar registrations attended this")
            if content > 0.15:
                reasons.insert(0, "Matches your interests and past events")
            if popularity > 0.6:
                reasons.append("Popular across campus right now")
            if not reasons:
                reasons.append("Broadens your event mix")

            scored.append(
                Scored(
                    event=event,
                    score=round(float(total), 4),
                    components={
                        "collaborative": round(collaborative, 3),
                        "content": round(content, 3),
                        "context": round(context, 3),
                        "popularity": round(popularity, 3),
                    },
                    reasons=reasons[:3],
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return self._diversify(scored, top_k)

    # -- signal components -------------------------------------------------- #
    def _collaborative_score(self, event_id: int, history: set[int]) -> float:
        if not history:
            return 0.0
        similarities = [
            self._cooccurrence.get(past, {}).get(event_id, 0.0) for past in history
        ]
        if not similarities:
            return 0.0
        # Mean of the strongest three neighbours keeps one coincidence from dominating.
        top = sorted(similarities, reverse=True)[:3]
        return float(min(1.0, sum(top) / len(top)))

    def _profile_text(self, user: User, history: set[int]) -> str:
        parts: list[str] = list(user.interests or [])
        if user.department:
            parts.append(user.department)
        for event_id in history:
            event = self._events.get(event_id)
            if event is not None:
                parts.extend([event.title, event.category, " ".join(event.tags or [])])
        return " ".join(parts)

    def _content_scores(
        self, profile_text: str, candidates: Sequence[Event]
    ) -> dict[int, float]:
        if not profile_text.strip() or not candidates:
            return {}

        # The index holds the whole catalogue, including past events, so the
        # query has to cover it all - asking for only len(candidates) matches
        # lets past events crowd the upcoming ones out of the result and every
        # candidate silently scores zero.
        matches = self.index.query(profile_text, top_k=max(len(self._events), 1))
        if not matches:
            return {}

        candidate_ids = {event.id for event in candidates}
        relevant = {
            int(m.doc_id): m.score for m in matches if int(m.doc_id) in candidate_ids
        }
        if not relevant:
            return {}
        best = max(relevant.values()) or 1.0
        return {event_id: score / best for event_id, score in relevant.items()}

    def _busy_windows(self, history: set[int]) -> list[tuple[datetime, datetime]]:
        windows = []
        for event_id in history:
            event = self._events.get(event_id)
            if event is not None:
                windows.append((event.starts_at, event.ends_at))
        return windows

    def _context_score(
        self,
        user: User,
        event: Event,
        now: datetime,
        busy_windows: list[tuple[datetime, datetime]],
    ) -> tuple[float, list[str]]:
        score = 0.5
        reasons: list[str] = []

        if user.department and event.department and user.department == event.department:
            score += 0.22
            reasons.append(f"Hosted by your department ({event.department})")

        interest_terms = set(tokenize(" ".join(user.interests or [])))
        event_terms = set(tokenize(f"{event.category} {' '.join(event.tags or [])}"))
        if interest_terms & event_terms:
            score += 0.15
            overlap = sorted(interest_terms & event_terms)[:2]
            reasons.append("Tagged " + ", ".join(overlap))

        # Time-to-event: soon is good, but not so soon it is unattendable.
        hours_away = (event.starts_at - now).total_seconds() / 3600.0
        if hours_away < 0:
            score -= 0.35
        elif hours_away < 6:
            score += 0.05
        elif hours_away <= 72:
            score += 0.18
            reasons.append("Happening in the next three days")
        elif hours_away <= 240:
            score += 0.08
        else:
            score -= 0.05

        # Calendar conflict with something the student already signed up for.
        for start, end in busy_windows:
            if event.starts_at < end and event.ends_at > start:
                score -= 0.3
                reasons.append("Overlaps an event you already joined")
                break

        if user.year and event.category == "academic" and user.year >= 3:
            score += 0.06
        if event.is_paid:
            score -= 0.06

        return max(0.0, min(1.0, score)), reasons

    @staticmethod
    def _diversify(scored: list[Scored], top_k: int, per_category: int = 3) -> list[Scored]:
        """Cap any single category so the list does not collapse to one theme."""
        selected: list[Scored] = []
        counts: dict[str, int] = defaultdict(int)
        overflow: list[Scored] = []

        for item in scored:
            category = item.event.category
            if counts[category] < per_category:
                selected.append(item)
                counts[category] += 1
            else:
                overflow.append(item)
            if len(selected) >= top_k:
                return selected

        selected.extend(overflow[: max(0, top_k - len(selected))])
        return selected[:top_k]

    # -- similar-events (event detail page) --------------------------------- #
    def similar_events(self, event_id: int, top_k: int = 4) -> list[Scored]:
        results: list[Scored] = []
        for match in self.index.similar_to(str(event_id), top_k=top_k):
            event = self._events.get(int(match.doc_id))
            if event is not None:
                results.append(
                    Scored(event=event, score=match.score, components={"content": match.score},
                           reasons=["Similar topic and tags"])
                )
        return results

    @property
    def stats(self) -> dict:
        return {
            "events_indexed": len(self._events),
            "users_with_history": len(self._user_events),
            "cooccurrence_rows": len(self._cooccurrence),
            "fitted_at": self.fitted_at.isoformat() if self.fitted_at else None,
            "weights": {
                "collaborative": self.weights.collaborative,
                "content": self.weights.content,
                "context": self.weights.context,
                "popularity": self.weights.popularity,
            },
        }


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int = 5) -> float:
    """Offline evaluation helper used by the tests and the admin ML panel."""
    if k <= 0 or not recommended:
        return 0.0
    top = list(recommended)[:k]
    return round(sum(1 for item in top if item in relevant) / len(top), 3)


def coverage(recommended_lists: Sequence[Sequence[int]], catalogue_size: int) -> float:
    """Share of the catalogue the recommender actually surfaces."""
    if catalogue_size <= 0:
        return 0.0
    shown = {event_id for row in recommended_lists for event_id in row}
    return round(len(shown) / catalogue_size, 3)
