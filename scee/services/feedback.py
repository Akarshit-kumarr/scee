"""Feedback service - collection plus aspect-level sentiment analysis."""

from __future__ import annotations

from typing import Any, Optional

from ..ai.sentiment import (
    LexiconSentimentAnalyzer,
    SentimentResult,
    build_analyzer,
    summarise_aspects,
)
from ..data.models import Feedback, User
from ..data.repositories import Repositories
from ..data.schemas import FeedbackCreate
from ..infrastructure.bus import TOPIC_FEEDBACK, InProcessBus
from ..infrastructure.logging import get_logger

log = get_logger("scee.services.feedback")


class FeedbackError(Exception):
    pass


class FeedbackService:
    def __init__(
        self,
        repos: Repositories,
        bus: Optional[InProcessBus] = None,
        analyzer: Optional[LexiconSentimentAnalyzer] = None,
    ) -> None:
        self.repos = repos
        self.bus = bus
        self.analyzer = analyzer or build_analyzer()

    # -- submit ------------------------------------------------------------- #
    def submit(self, event_id: int, user: User, payload: FeedbackCreate) -> Feedback:
        event = self.repos.events.get(event_id)
        if event is None:
            raise FeedbackError(f"Event {event_id} not found")

        # Only verified attendees can rate an event - this is what keeps the
        # sentiment analytics trustworthy.
        if self.repos.attendance.get(event_id, user.id) is None:
            raise FeedbackError("Only checked-in attendees can submit feedback")
        if self.repos.feedback.by_event_and_user(event_id, user.id) is not None:
            raise FeedbackError("You have already submitted feedback for this event")

        result: SentimentResult = self.analyzer.analyze(payload.comment, payload.rating)
        feedback = self.repos.feedback.create(
            event_id=event_id, user_id=user.id, rating=payload.rating,
            comment=payload.comment, sentiment_label=result.label,
            sentiment_score=result.score, aspects=result.aspects_as_dict(),
        )
        self.repos.commit()

        if self.bus:
            negative_aspects = [
                name for name, aspect in result.aspects.items() if aspect.label == "negative"
            ]
            self.bus.publish(
                TOPIC_FEEDBACK,
                {"event_id": event_id, "event_title": event.title, "user_id": user.id,
                 "organizer_id": event.organizer_id, "rating": payload.rating,
                 "sentiment_label": result.label, "sentiment_score": result.score,
                 "negative_aspects": negative_aspects},
            )
        log.info("feedback for event %s: %s (%.2f)", event_id, result.label, result.score)
        return feedback

    # -- analysis ----------------------------------------------------------- #
    def event_analysis(self, event_id: int) -> dict[str, Any]:
        rows = list(self.repos.feedback.for_event(event_id))
        confirmed = self.repos.registrations.confirmed_count(event_id)
        attended = self.repos.attendance.count_for_event(event_id)

        if not rows:
            return {
                "event_id": event_id, "responses": 0, "response_rate": 0.0,
                "average_rating": None, "sentiment_split": {"positive": 0, "neutral": 0,
                                                            "negative": 0},
                "aspects": {}, "strengths": [], "improvements": [], "themes": [],
                "sample_comments": [],
                "note": "No feedback submitted yet.",
            }

        results = [
            self.analyzer.analyze(row.comment, row.rating) for row in rows
        ]
        aspect_summary = summarise_aspects(results)

        strengths = [
            {"aspect": name, "score": data["mean_score"], "mentions": data["mentions"]}
            for name, data in aspect_summary.items() if data["label"] == "positive"
        ][::-1]
        improvements = [
            {"aspect": name, "score": data["mean_score"], "mentions": data["mentions"]}
            for name, data in aspect_summary.items() if data["label"] == "negative"
        ]

        ratings = [row.rating for row in rows]
        return {
            "event_id": event_id,
            "responses": len(rows),
            "response_rate": round(len(rows) / attended, 3) if attended else 0.0,
            "average_rating": round(sum(ratings) / len(ratings), 2),
            "rating_distribution": {
                str(star): sum(1 for r in ratings if r == star) for star in range(1, 6)
            },
            "mean_sentiment": round(sum(r.score for r in results) / len(results), 3),
            "sentiment_split": self.repos.feedback.sentiment_split(event_id),
            "aspects": aspect_summary,
            "strengths": strengths[:3],
            "improvements": improvements[:3],
            "themes": self._themes(rows),
            "sample_comments": self._samples(rows),
            "coverage": {
                "confirmed_registrations": confirmed,
                "attended": attended,
                "responded": len(rows),
            },
        }

    @staticmethod
    def _themes(rows: list[Feedback], top_n: int = 6) -> list[dict[str, Any]]:
        """Most frequent content words across comments - a quick theme view."""
        from ..data.vectorstore import tokenize

        counts: dict[str, int] = {}
        for row in rows:
            for token in set(tokenize(row.comment)):
                if len(token) < 4:
                    continue
                counts[token] = counts.get(token, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        return [{"term": term, "mentions": count} for term, count in ranked[:top_n] if count > 1]

    @staticmethod
    def _samples(rows: list[Feedback], per_label: int = 2) -> list[dict[str, Any]]:
        """A couple of representative comments per sentiment label."""
        buckets: dict[str, list[dict[str, Any]]] = {}
        for row in sorted(rows, key=lambda r: abs(r.sentiment_score), reverse=True):
            if not row.comment.strip():
                continue
            bucket = buckets.setdefault(row.sentiment_label, [])
            if len(bucket) < per_label:
                bucket.append({
                    "label": row.sentiment_label,
                    "rating": row.rating,
                    "score": row.sentiment_score,
                    "comment": row.comment[:260],
                })
        return [item for label in ("negative", "neutral", "positive")
                for item in buckets.get(label, [])]

    def campus_analysis(self) -> dict[str, Any]:
        """Institution-wide aspect rollup for the administrator portal."""
        rows = list(self.repos.feedback.all())
        if not rows:
            return {"responses": 0, "aspects": {}, "average_rating": None,
                    "sentiment_split": {"positive": 0, "neutral": 0, "negative": 0}}

        results = [self.analyzer.analyze(row.comment, row.rating) for row in rows]
        ratings = [row.rating for row in rows]
        return {
            "responses": len(rows),
            "average_rating": round(sum(ratings) / len(ratings), 2),
            "sentiment_split": self.repos.feedback.sentiment_split(),
            "aspects": summarise_aspects(results),
            "model": self.analyzer.model_name,
        }
