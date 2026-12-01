"""Analytics service - dashboard KPIs, trends and predictive views."""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Optional

from ..ai.forecasting import engagement_score, forecast_budget, plan_resources, trend
from ..ai.vision import OccupancyAnalyzer
from ..data.db import utcnow
from ..data.models import EVENT_CANCELLED, REG_CONFIRMED
from ..data.repositories import Repositories
from ..data.schemas import DashboardKpis, ForecastOut
from ..infrastructure.cache import Cache
from ..infrastructure.logging import get_logger
from .ml import ModelRegistry

log = get_logger("scee.services.analytics")


class AnalyticsService:
    def __init__(
        self,
        repos: Repositories,
        registry: ModelRegistry,
        cache: Optional[Cache] = None,
    ) -> None:
        self.repos = repos
        self.registry = registry
        self.cache = cache
        self.analyzer = OccupancyAnalyzer()

    # -- KPIs --------------------------------------------------------------- #
    def dashboard(self, *, ttl_seconds: int = 20) -> DashboardKpis:
        cache_key = "analytics:dashboard"
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return DashboardKpis(**cached)

        kpis = self._compute_dashboard()
        if self.cache is not None:
            self.cache.set(cache_key, kpis.model_dump(), ttl_seconds)
        return kpis

    def _compute_dashboard(self) -> DashboardKpis:
        total_events = self.repos.events.count()
        upcoming = self.repos.events.count_upcoming()
        live_events = list(self.repos.events.live())
        registrations = self.repos.registrations.total()
        attendance = self.repos.attendance.total()

        history = self.repos.attendance.history()
        registered_past = sum(row["registered"] for row in history)
        attended_past = sum(row["attended"] for row in history)
        attendance_rate = round(attended_past / registered_past, 3) if registered_past else 0.0

        sentiment = self.repos.feedback.sentiment_split()
        responses = sum(sentiment.values())
        mean_sentiment = 0.0
        if responses:
            mean_sentiment = (sentiment["positive"] - sentiment["negative"]) / responses

        occupancy_percent = None
        if live_events:
            percentages = []
            for event in live_events:
                readings = self.repos.occupancy.latest_for_event(event.id)
                if readings:
                    status = self.analyzer.status(readings, capacity=event.capacity)
                    percentages.append(status.occupancy_percent)
            if percentages:
                occupancy_percent = round(sum(percentages) / len(percentages), 1)

        revenue = 0.0
        for event in self.repos.events.search(include_unpublished=True, limit=1000):
            if event.is_paid and event.status != EVENT_CANCELLED:
                revenue += event.price * self.repos.registrations.confirmed_count(event.id)

        return DashboardKpis(
            total_events=total_events,
            upcoming_events=upcoming,
            live_events=len(live_events),
            total_registrations=registrations,
            total_attendance=attendance,
            attendance_rate=attendance_rate,
            no_show_rate=round(max(0.0, 1.0 - attendance_rate), 3),
            average_rating=self.repos.feedback.average_rating(),
            sentiment_split=sentiment,
            engagement_score=engagement_score(
                attendance_rate=attendance_rate,
                average_rating=self.repos.feedback.average_rating(),
                feedback_response_rate=round(responses / attendance, 3) if attendance else 0.0,
                sentiment_score=mean_sentiment,
            ),
            occupancy_percent=occupancy_percent,
            revenue=round(revenue, 2),
        )

    # -- trends ------------------------------------------------------------- #
    def registration_trend(self, days: int = 30) -> dict[str, Any]:
        series = self.repos.registrations.registrations_by_day(days=days)
        values = [float(count) for _, count in series]
        return {
            "labels": [day for day, _ in series],
            "values": [count for _, count in series],
            "trend": trend(values),
            "total": int(sum(values)),
        }

    def category_breakdown(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for category in sorted(self.repos.events.categories()):
            events = self.repos.events.search(
                category=category, include_unpublished=True, limit=500
            )
            registered = sum(self.repos.registrations.confirmed_count(e.id) for e in events)
            attended = sum(self.repos.attendance.count_for_event(e.id) for e in events)
            ratings = [
                self.repos.feedback.average_rating(e.id) for e in events
            ]
            ratings = [r for r in ratings if r is not None]
            rows.append({
                "category": category,
                "events": len(events),
                "registrations": registered,
                "attendance": attended,
                "attendance_rate": round(attended / registered, 3) if registered else 0.0,
                "average_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
            })
        return sorted(rows, key=lambda r: r["registrations"], reverse=True)

    def department_breakdown(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for department in sorted(d for d in self.repos.events.departments() if d):
            events = self.repos.events.search(
                department=department, include_unpublished=True, limit=500
            )
            registered = sum(self.repos.registrations.confirmed_count(e.id) for e in events)
            rows.append({
                "department": department,
                "events": len(events),
                "registrations": registered,
            })
        return sorted(rows, key=lambda r: r["registrations"], reverse=True)

    def top_events(self, limit: int = 5) -> list[dict[str, Any]]:
        rows = []
        for event in self.repos.events.search(include_unpublished=True, limit=500):
            confirmed = self.repos.registrations.confirmed_count(event.id)
            attended = self.repos.attendance.count_for_event(event.id)
            rows.append({
                "event_id": event.id,
                "title": event.title,
                "category": event.category,
                "starts_at": event.starts_at.isoformat(),
                "registrations": confirmed,
                "attendance": attended,
                "fill_rate": round(100.0 * confirmed / max(event.capacity, 1), 1),
                "average_rating": self.repos.feedback.average_rating(event.id),
            })
        return sorted(rows, key=lambda r: r["registrations"], reverse=True)[:limit]

    # -- predictive --------------------------------------------------------- #
    def forecast(self, event_id: int) -> ForecastOut:
        event = self.repos.events.get(event_id)
        if event is None:
            raise ValueError(f"Event {event_id} not found")

        self.registry.refresh_if_stale()
        result = self.registry.forecaster.predict(
            event_id=event_id,
            registered=self.repos.registrations.confirmed_count(event_id),
            capacity=event.capacity,
            category=event.category,
            is_paid=event.is_paid,
            starts_at=event.starts_at,
            created_at=event.created_at,
            waitlisted=self.repos.registrations.waitlist_count(event_id),
        )
        return ForecastOut(**result.as_dict())

    def resource_plan(self, event_id: int) -> dict[str, Any]:
        event = self.repos.events.get(event_id, with_relations=True)
        if event is None:
            raise ValueError(f"Event {event_id} not found")

        forecast = self.forecast(event_id)
        duration_hours = (event.ends_at - event.starts_at).total_seconds() / 3600.0
        plan = plan_resources(
            forecast.predicted_attendance,
            duration_hours=duration_hours,
            venue_capacity=event.venue.capacity if event.venue else event.capacity,
        )
        budget = forecast_budget(
            forecast.predicted_attendance,
            ticket_price=event.price if event.is_paid else 0.0,
        )
        return {
            "event_id": event_id,
            "event_title": event.title,
            "forecast": forecast.model_dump(),
            "resources": plan.as_dict(),
            "budget": budget,
            "duration_hours": round(duration_hours, 1),
        }

    def upcoming_forecasts(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = []
        for event in self.repos.events.upcoming(limit=limit):
            try:
                rows.append({
                    "event_id": event.id,
                    "title": event.title,
                    "starts_at": event.starts_at.isoformat(),
                    "capacity": event.capacity,
                    "registered": self.repos.registrations.confirmed_count(event.id),
                    **self.forecast(event.id).model_dump(),
                })
            except ValueError:
                continue
        return rows

    def at_risk_events(self, threshold: float = 55.0) -> list[dict[str, Any]]:
        """Upcoming events projected to under-fill - where promotion should go."""
        return [
            row for row in self.upcoming_forecasts(limit=25)
            if row["capacity_utilisation"] < threshold
        ]

    # -- operational -------------------------------------------------------- #
    def live_overview(self) -> list[dict[str, Any]]:
        from .attendance import AttendanceService

        service = AttendanceService(self.repos)
        rows = []
        for event in self.repos.events.live():
            try:
                rows.append(service.live_status(event.id))
            except Exception:
                log.exception("live status failed for event %s", event.id)
        return rows

    def funnel(self, days: int = 90) -> dict[str, Any]:
        """Discovery -> registration -> attendance -> feedback conversion."""
        since = utcnow() - timedelta(days=days)
        events = [
            e for e in self.repos.events.search(include_unpublished=True, limit=1000)
            if e.starts_at >= since
        ]
        capacity = sum(e.capacity for e in events)
        registered = sum(self.repos.registrations.confirmed_count(e.id) for e in events)
        attended = sum(self.repos.attendance.count_for_event(e.id) for e in events)
        feedback = sum(len(self.repos.feedback.for_event(e.id)) for e in events)
        return {
            "window_days": days,
            "events": len(events),
            "stages": [
                {"stage": "Seats offered", "count": capacity, "rate": 1.0},
                {"stage": "Registered", "count": registered,
                 "rate": round(registered / capacity, 3) if capacity else 0.0},
                {"stage": "Attended", "count": attended,
                 "rate": round(attended / registered, 3) if registered else 0.0},
                {"stage": "Gave feedback", "count": feedback,
                 "rate": round(feedback / attended, 3) if attended else 0.0},
            ],
        }

    def student_summary(self, user_id: int) -> dict[str, Any]:
        registrations = self.repos.registrations.for_user(user_id)
        attended = self.repos.attendance.user_event_ids(user_id)
        certificates = self.repos.certificates.for_user(user_id)
        confirmed = [r for r in registrations if r.status == REG_CONFIRMED]
        upcoming = [r for r in confirmed if r.event and r.event.starts_at >= utcnow()]
        return {
            "registrations": len(registrations),
            "confirmed": len(confirmed),
            "upcoming": len(upcoming),
            "attended": len(attended),
            "certificates": len(certificates),
            "attendance_rate": round(len(attended) / len(confirmed), 2) if confirmed else 0.0,
            "unread_notifications": self.repos.notifications.unread_count(user_id),
        }

    def ml_health(self) -> dict[str, Any]:
        return {
            "models": self.registry.stats,
            "chat": self.repos.chat.stats(),
            "knowledge_docs": self.repos.knowledge.count(),
        }
