"""Registration service - sign-up, waitlist and cancellation."""

from __future__ import annotations

from typing import Optional, Sequence

from ..data.db import utcnow
from ..data.models import (
    EVENT_CANCELLED,
    EVENT_PUBLISHED,
    REG_CANCELLED,
    REG_CONFIRMED,
    REG_WAITLISTED,
    Event,
    Registration,
    User,
)
from ..data.repositories import Repositories
from ..gateway.security import new_qr_token
from ..infrastructure.bus import (
    TOPIC_NOTIFY,
    TOPIC_REGISTRATION,
    TOPIC_REGISTRATION_CANCELLED,
    InProcessBus,
)
from ..infrastructure.logging import get_logger

log = get_logger("scee.services.registrations")


class RegistrationError(Exception):
    pass


class RegistrationService:
    def __init__(self, repos: Repositories, bus: Optional[InProcessBus] = None) -> None:
        self.repos = repos
        self.bus = bus

    # -- register ----------------------------------------------------------- #
    def register(self, event_id: int, user: User, source: str = "web") -> Registration:
        event = self.repos.events.get(event_id)
        if event is None:
            raise RegistrationError(f"Event {event_id} not found")
        self._assert_open(event)

        existing = self.repos.registrations.by_event_and_user(event_id, user.id)
        if existing is not None and existing.status != REG_CANCELLED:
            raise RegistrationError(
                "Already waitlisted for this event" if existing.status == REG_WAITLISTED
                else "Already registered for this event"
            )

        taken = self.repos.registrations.confirmed_count(event_id)
        at_capacity = taken >= event.capacity

        if at_capacity:
            status = REG_WAITLISTED
            position = self.repos.registrations.waitlist_count(event_id) + 1
        else:
            status, position = REG_CONFIRMED, None

        if existing is not None:
            # Re-activate a previously cancelled registration.
            existing.status = status
            existing.waitlist_position = position
            existing.qr_token = existing.qr_token or new_qr_token()
            existing.created_at = utcnow()
            registration = existing
        else:
            registration = self.repos.registrations.create(
                event_id=event_id, user_id=user.id, status=status,
                waitlist_position=position, source=source, qr_token=new_qr_token(),
            )

        self.repos.audit.log(
            "registration.created", actor_id=user.id, entity="registration",
            entity_id=registration.id, meta={"event_id": event_id, "status": status},
        )
        self.repos.commit()

        if self.bus:
            self.bus.publish(
                TOPIC_REGISTRATION,
                {"registration_id": registration.id, "event_id": event_id,
                 "event_title": event.title, "user_id": user.id, "status": status,
                 "waitlist_position": position},
            )
        log.info("user %s %s for event %s", user.id, status, event_id)
        return registration

    def _assert_open(self, event: Event) -> None:
        if event.status == EVENT_CANCELLED:
            raise RegistrationError("This event has been cancelled")
        if event.status != EVENT_PUBLISHED:
            raise RegistrationError("This event is not open for registration")
        if event.starts_at < utcnow():
            raise RegistrationError("Registration has closed - the event already started")

    # -- cancel ------------------------------------------------------------- #
    def cancel(self, event_id: int, user: User) -> Registration:
        registration = self.repos.registrations.by_event_and_user(event_id, user.id)
        if registration is None or registration.status == REG_CANCELLED:
            raise RegistrationError("You are not registered for this event")

        if self.repos.attendance.get(event_id, user.id) is not None:
            raise RegistrationError("You have already checked in; registration cannot be cancelled")

        was_confirmed = registration.status == REG_CONFIRMED
        registration.status = REG_CANCELLED
        registration.waitlist_position = None

        self.repos.audit.log(
            "registration.cancelled", actor_id=user.id, entity="registration",
            entity_id=registration.id, meta={"event_id": event_id},
        )
        self.repos.commit()

        if self.bus:
            self.bus.publish(
                TOPIC_REGISTRATION_CANCELLED,
                {"event_id": event_id, "user_id": user.id,
                 "registration_id": registration.id},
            )

        if was_confirmed:
            self.promote_waitlist(event_id)
        return registration

    # -- waitlist ----------------------------------------------------------- #
    def promote_waitlist(self, event_id: int) -> int:
        """Promote waitlisted students into seats freed by cancellations.

        The number of free seats and the promotion set are both computed up
        front, from a single pair of queries. Re-querying inside a loop would
        not terminate: the session runs with autoflush disabled, so a status
        change made in Python is invisible to the next SELECT, and the same
        waitlisted row would be selected forever.
        """
        event = self.repos.events.get(event_id)
        if event is None:
            return 0

        free_seats = event.capacity - self.repos.registrations.confirmed_count(event_id)
        if free_seats <= 0:
            return 0

        waitlisted = sorted(
            self.repos.registrations.for_event(event_id, status=REG_WAITLISTED),
            key=lambda r: (r.waitlist_position or 10**6, r.created_at, r.id),
        )

        promoted = 0
        for registration in waitlisted[:free_seats]:
            registration.status = REG_CONFIRMED
            registration.waitlist_position = None
            registration.qr_token = registration.qr_token or new_qr_token()
            promoted += 1
            if self.bus:
                self.bus.publish(
                    TOPIC_NOTIFY,
                    {"user_id": registration.user_id, "title": "A seat opened up",
                     "body": f"You are now confirmed for {event.title}. "
                             "Your QR check-in code is ready.",
                     "event_id": event_id},
                )

        if promoted:
            self._resequence_waitlist(event_id)
            self.repos.commit()
            log.info("promoted %d from waitlist for event %s", promoted, event_id)
        return promoted

    def _resequence_waitlist(self, event_id: int) -> None:
        """Keep waitlist positions contiguous after promotions or cancellations.

        The status filter is re-applied in Python because the rows just
        promoted are still WAITLISTED in the database (not yet flushed); the
        identity map hands back the same objects, so their in-memory status is
        the authoritative one here.
        """
        rows = [
            r for r in self.repos.registrations.for_event(event_id, status=REG_WAITLISTED)
            if r.status == REG_WAITLISTED
        ]
        for position, registration in enumerate(
            sorted(rows, key=lambda r: (r.waitlist_position or 10**6, r.created_at, r.id)),
            start=1,
        ):
            registration.waitlist_position = position

    # -- reads -------------------------------------------------------------- #
    def for_user(self, user_id: int) -> Sequence[Registration]:
        return self.repos.registrations.for_user(user_id)

    def roster(self, event_id: int, actor: User) -> Sequence[Registration]:
        event = self.repos.events.get(event_id)
        if event is None:
            raise RegistrationError(f"Event {event_id} not found")
        if actor.role != "admin" and event.organizer_id != actor.id:
            raise RegistrationError("Only the organiser or an admin can view the roster")
        return self.repos.registrations.for_event(event_id)
