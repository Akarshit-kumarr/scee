"""Event service - lifecycle management for the event catalogue."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional, Sequence

from ..ai.forecasting import detect_conflicts
from ..data.db import utcnow
from ..data.models import (
    EVENT_CANCELLED,
    EVENT_COMPLETED,
    EVENT_PUBLISHED,
    REG_CONFIRMED,
    Event,
    User,
)
from ..data.repositories import Repositories
from ..data.schemas import EventCreate, EventDetail, EventUpdate, VenueOut
from ..infrastructure.bus import (
    TOPIC_EVENT_CREATED,
    TOPIC_EVENT_UPDATED,
    TOPIC_NOTIFY,
    InProcessBus,
)
from ..infrastructure.logging import get_logger

log = get_logger("scee.services.events")


class EventServiceError(Exception):
    """Domain-level failure the API turns into a 400/403/404."""


class EventService:
    def __init__(self, repos: Repositories, bus: Optional[InProcessBus] = None) -> None:
        self.repos = repos
        self.bus = bus

    # -- queries ------------------------------------------------------------ #
    def search(self, **kwargs: Any) -> Sequence[Event]:
        return self.repos.events.search(**kwargs)

    def detail(self, event_id: int, viewer: Optional[User] = None) -> EventDetail:
        event = self.repos.events.get(event_id, with_relations=True)
        if event is None:
            raise EventServiceError(f"Event {event_id} not found")

        taken = self.repos.registrations.confirmed_count(event.id)
        waitlist = self.repos.registrations.waitlist_count(event.id)

        registration = None
        if viewer is not None:
            registration = self.repos.registrations.by_event_and_user(event.id, viewer.id)

        detail = EventDetail.model_validate(event)
        detail.venue = VenueOut.model_validate(event.venue) if event.venue else None
        detail.organizer_name = event.organizer.name if event.organizer else None
        detail.seats_taken = taken
        detail.seats_available = max(0, event.capacity - taken)
        detail.waitlist_count = waitlist
        detail.is_registered = registration is not None and registration.status != "cancelled"
        detail.registration_status = registration.status if registration else None
        detail.average_rating = self.repos.feedback.average_rating(event.id)
        return detail

    # -- mutations ---------------------------------------------------------- #
    def create(self, payload: EventCreate, organizer: User) -> Event:
        if payload.venue_id is not None:
            venue = self.repos.venues.get(payload.venue_id)
            if venue is None:
                raise EventServiceError(f"Venue {payload.venue_id} does not exist")
            if payload.capacity > venue.capacity:
                raise EventServiceError(
                    f"Capacity {payload.capacity} exceeds venue capacity {venue.capacity}"
                )

        event = self.repos.events.create(
            **payload.model_dump(), organizer_id=organizer.id
        )
        self.repos.audit.log(
            "event.created", actor_id=organizer.id, entity="event", entity_id=event.id,
            meta={"title": event.title, "capacity": event.capacity},
        )
        self.repos.commit()

        if self.bus:
            self.bus.publish(
                TOPIC_EVENT_CREATED,
                {"event_id": event.id, "title": event.title, "category": event.category,
                 "organizer_id": organizer.id},
            )
        log.info("event %s created by user %s", event.id, organizer.id)
        return event

    def update(self, event_id: int, payload: EventUpdate, actor: User) -> Event:
        event = self.repos.events.get(event_id)
        if event is None:
            raise EventServiceError(f"Event {event_id} not found")
        self._assert_can_manage(event, actor)

        changes = payload.model_dump(exclude_unset=True, exclude_none=True)
        schedule_changed = any(k in changes for k in ("starts_at", "ends_at", "venue_id"))

        if "capacity" in changes:
            taken = self.repos.registrations.confirmed_count(event.id)
            if changes["capacity"] < taken:
                raise EventServiceError(
                    f"Cannot reduce capacity to {changes['capacity']}; "
                    f"{taken} seats are already confirmed"
                )

        for field, value in changes.items():
            setattr(event, field, value)
        event.updated_at = utcnow()

        self.repos.audit.log(
            "event.updated", actor_id=actor.id, entity="event", entity_id=event.id,
            meta={"fields": sorted(changes)},
        )
        self.repos.commit()

        if self.bus:
            self.bus.publish(
                TOPIC_EVENT_UPDATED,
                {"event_id": event.id, "fields": sorted(changes), "actor_id": actor.id},
            )
            if schedule_changed:
                self._notify_registrants(
                    event, "Event details changed",
                    f"{event.title} now starts at {event.starts_at:%d %b, %I:%M %p}"
                    + (f" in {event.venue.name}." if event.venue else "."),
                )
        # Capacity increase may let waitlisted students in.
        if changes.get("capacity"):
            self._promote_waitlist(event)
        return event

    def cancel(self, event_id: int, actor: User, reason: str = "") -> Event:
        event = self.repos.events.get(event_id)
        if event is None:
            raise EventServiceError(f"Event {event_id} not found")
        self._assert_can_manage(event, actor)

        event.status = EVENT_CANCELLED
        self.repos.audit.log(
            "event.cancelled", actor_id=actor.id, entity="event", entity_id=event.id,
            meta={"reason": reason},
        )
        self.repos.commit()

        if self.bus:
            self._notify_registrants(
                event, f"{event.title} cancelled",
                reason or "The organiser has cancelled this event. No action is needed from you.",
            )
            self.bus.publish(
                TOPIC_EVENT_UPDATED, {"event_id": event.id, "fields": ["status"],
                                      "actor_id": actor.id}
            )
        return event

    def complete_due_events(self) -> int:
        """Scheduled job: flip finished events to `completed`."""
        completed = 0
        for event in self.repos.events.search(
            status=EVENT_PUBLISHED, include_unpublished=True, limit=500
        ):
            if event.ends_at < utcnow():
                event.status = EVENT_COMPLETED
                completed += 1
        if completed:
            self.repos.commit()
            log.info("marked %d event(s) completed", completed)
        return completed

    # -- scheduling intelligence -------------------------------------------- #
    def check_schedule(
        self,
        starts_at: datetime,
        ends_at: datetime,
        venue_id: Optional[int] = None,
        exclude_event_id: Optional[int] = None,
    ) -> dict[str, Any]:
        overlapping = self.repos.events.conflicts(
            starts_at, ends_at, venue_id=venue_id, exclude_event_id=exclude_event_id
        )
        result = detect_conflicts(
            starts_at, ends_at,
            overlapping_events=overlapping,
            exam_windows=self._exam_windows(starts_at),
            holidays=self._holidays(starts_at),
        )
        result["overlapping_event_ids"] = [e.id for e in overlapping]
        result["suggested_slots"] = self._suggest_slots(starts_at, ends_at, venue_id)
        return result

    def _suggest_slots(
        self, starts_at: datetime, ends_at: datetime, venue_id: Optional[int], tries: int = 6
    ) -> list[str]:
        """Nearby clash-free windows, evening-first."""
        duration = ends_at - starts_at
        suggestions: list[str] = []
        for day_offset in range(0, tries):
            for hour in (17, 14, 10):
                candidate = (starts_at + timedelta(days=day_offset)).replace(
                    hour=hour, minute=0, second=0, microsecond=0
                )
                if candidate <= utcnow() or candidate == starts_at:
                    continue
                clashes = self.repos.events.conflicts(
                    candidate, candidate + duration, venue_id=venue_id
                )
                if not clashes and candidate.weekday() < 6:
                    suggestions.append(candidate.strftime("%a %d %b, %I:%M %p"))
                if len(suggestions) >= 3:
                    return suggestions
        return suggestions

    @staticmethod
    def _exam_windows(reference: datetime) -> list[tuple[datetime, datetime]]:
        """Academic examination windows.

        Placeholder for the SIS integration described in the synopsis - a real
        deployment reads these from the institutional academic calendar. The
        dates below follow a typical Indian university semester pattern.
        """
        year = reference.year
        return [
            (datetime(year, 5, 5), datetime(year, 5, 25)),
            (datetime(year, 11, 25), datetime(year, 12, 18)),
        ]

    @staticmethod
    def _holidays(reference: datetime) -> list[datetime]:
        year = reference.year
        return [
            datetime(year, 1, 26),   # Republic Day
            datetime(year, 8, 15),   # Independence Day
            datetime(year, 10, 2),   # Gandhi Jayanti
        ]

    # -- helpers ------------------------------------------------------------ #
    def _assert_can_manage(self, event: Event, actor: User) -> None:
        if actor.role == "admin" or event.organizer_id == actor.id:
            return
        raise EventServiceError("You can only manage events you organise")

    def _notify_registrants(self, event: Event, title: str, body: str) -> None:
        if not self.bus:
            return
        for registration in self.repos.registrations.for_event(event.id):
            if registration.status == "cancelled":
                continue
            self.bus.publish(
                TOPIC_NOTIFY,
                {"user_id": registration.user_id, "title": title, "body": body,
                 "event_id": event.id},
            )

    def _promote_waitlist(self, event: Event) -> int:
        """Fill freed seats from the waitlist, in order.

        Delegates to the registration service so the capacity arithmetic and
        the waitlist ordering live in exactly one place.
        """
        from .registrations import RegistrationService

        return RegistrationService(self.repos, self.bus).promote_waitlist(event.id)
