"""Notification service.

Runs as a bus consumer: other services publish domain events and never call
this directly, which is the asynchronous decoupling the synopsis specifies.
Delivery is pluggable - `InAppChannel` persists to the database (what the UI
reads), and `EmailChannel`/`SmsChannel` are the provider seams.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol

from ..data.db import session_scope
from ..data.repositories import Repositories
from ..infrastructure.bus import (
    TOPIC_CHECKIN,
    TOPIC_FEEDBACK,
    TOPIC_NOTIFY,
    TOPIC_REGISTRATION,
    InProcessBus,
    Message,
)
from ..infrastructure.logging import get_logger

log = get_logger("scee.services.notifications")


@dataclass
class Envelope:
    user_id: int
    title: str
    body: str
    channel: str = "in-app"
    event_id: Optional[int] = None


class Channel(Protocol):
    name: str

    def send(self, envelope: Envelope, repos: Repositories) -> bool: ...


class InAppChannel:
    """Default channel - a row the student sees in their notification tray."""

    name = "in-app"

    def send(self, envelope: Envelope, repos: Repositories) -> bool:
        repos.notifications.create(
            user_id=envelope.user_id, event_id=envelope.event_id, channel=self.name,
            title=envelope.title, body=envelope.body, status="sent",
        )
        return True


class EmailChannel:  # pragma: no cover - requires an SMTP/provider credential
    name = "email"

    def __init__(self, sender: str = "events@college.edu") -> None:
        self.sender = sender

    def send(self, envelope: Envelope, repos: Repositories) -> bool:
        user = repos.users.get(envelope.user_id)
        if user is None:
            return False
        # Wire an SMTP client or transactional provider here.
        log.info("[email->%s] %s", user.email, envelope.title)
        repos.notifications.create(
            user_id=envelope.user_id, event_id=envelope.event_id, channel=self.name,
            title=envelope.title, body=envelope.body, status="sent",
        )
        return True


class NotificationService:
    def __init__(self, bus: InProcessBus, channels: Optional[list[Channel]] = None) -> None:
        self.bus = bus
        self.channels: list[Channel] = channels or [InAppChannel()]
        self.sent = 0

    # -- outbound ----------------------------------------------------------- #
    def request(
        self, user_id: int, title: str, body: str, *, event_id: Optional[int] = None,
        channel: str = "in-app",
    ) -> None:
        """Fire-and-forget: publish, let the consumer deliver."""
        self.bus.publish(
            TOPIC_NOTIFY,
            {"user_id": user_id, "title": title, "body": body, "event_id": event_id,
             "channel": channel},
        )

    def deliver(self, envelope: Envelope, repos: Optional[Repositories] = None) -> bool:
        def _send(active_repos: Repositories) -> bool:
            delivered = False
            for channel in self.channels:
                if channel.name == envelope.channel or envelope.channel == "all":
                    delivered = channel.send(envelope, active_repos) or delivered
            if not delivered and self.channels:
                delivered = self.channels[0].send(envelope, active_repos)
            return delivered

        if repos is not None:
            result = _send(repos)
        else:
            with session_scope() as session:
                result = _send(Repositories(session))
        if result:
            self.sent += 1
        return result

    # -- bus wiring --------------------------------------------------------- #
    def subscribe(self) -> None:
        self.bus.subscribe(TOPIC_NOTIFY, self._on_notify_requested)
        self.bus.subscribe(TOPIC_REGISTRATION, self._on_registration)
        self.bus.subscribe(TOPIC_CHECKIN, self._on_checkin)
        self.bus.subscribe(TOPIC_FEEDBACK, self._on_feedback)

    def _on_notify_requested(self, message: Message) -> None:
        payload = message.payload
        try:
            self.deliver(
                Envelope(
                    user_id=int(payload["user_id"]), title=str(payload["title"]),
                    body=str(payload.get("body", "")),
                    channel=str(payload.get("channel", "in-app")),
                    event_id=payload.get("event_id"),
                )
            )
        except (KeyError, ValueError, TypeError):
            log.exception("malformed notification payload: %r", payload)

    def _on_registration(self, message: Message) -> None:
        payload = message.payload
        status = payload.get("status", "confirmed")
        title = payload.get("event_title", "an event")
        if status == "waitlisted":
            position = payload.get("waitlist_position")
            body = (f"You are on the waitlist for {title}"
                    + (f" at position {position}." if position else ".")
                    + " We will notify you if a seat frees up.")
        else:
            body = (f"Your seat for {title} is confirmed. "
                    f"Show your QR code at the venue to check in.")
        self.deliver(
            Envelope(user_id=int(payload["user_id"]), title=f"Registration {status}",
                     body=body, event_id=payload.get("event_id"))
        )

    def _on_checkin(self, message: Message) -> None:
        payload = message.payload
        self.deliver(
            Envelope(
                user_id=int(payload["user_id"]),
                title="Checked in",
                body=f"You are checked in to {payload.get('event_title', 'the event')}. "
                     "Your certificate will be available after the event.",
                event_id=payload.get("event_id"),
            )
        )

    def _on_feedback(self, message: Message) -> None:
        payload = message.payload
        if payload.get("sentiment_label") != "negative":
            return
        # Negative feedback pings the organiser, not the student.
        organizer_id = payload.get("organizer_id")
        if not organizer_id:
            return
        aspects = ", ".join(payload.get("negative_aspects", [])) or "general experience"
        self.deliver(
            Envelope(
                user_id=int(organizer_id),
                title="Negative feedback received",
                body=f"'{payload.get('event_title', 'An event')}' received negative feedback "
                     f"about: {aspects}. Review the feedback panel.",
                event_id=payload.get("event_id"),
            )
        )

    # -- scheduled reminders ------------------------------------------------ #
    def send_event_reminders(self, hours_ahead: int = 24) -> int:
        """Remind confirmed registrants about events starting soon.

        Idempotent per (user, event, window): a reminder already recorded in the
        notification table is not sent twice.
        """
        from datetime import timedelta

        from ..data.db import utcnow
        from ..data.models import REG_CONFIRMED

        sent = 0
        with session_scope() as session:
            repos = Repositories(session)
            now = utcnow()
            horizon = now + timedelta(hours=hours_ahead)

            for event in repos.events.upcoming(limit=200):
                if not (now <= event.starts_at <= horizon):
                    continue
                marker = f"Reminder: {event.title}"
                for registration in repos.registrations.for_event(event.id, status=REG_CONFIRMED):
                    existing = [
                        n for n in repos.notifications.for_user(registration.user_id, limit=100)
                        if n.title == marker
                    ]
                    if existing:
                        continue
                    self.deliver(
                        Envelope(
                            user_id=registration.user_id,
                            title=marker,
                            body=f"{event.title} starts at {event.starts_at:%d %b, %I:%M %p}"
                                 + (f" in {event.venue.name}." if event.venue else "."),
                            event_id=event.id,
                        ),
                        repos=repos,
                    )
                    sent += 1
        if sent:
            log.info("sent %d event reminder(s)", sent)
        return sent

    @property
    def stats(self) -> dict[str, Any]:
        return {"delivered": self.sent, "channels": [c.name for c in self.channels]}
