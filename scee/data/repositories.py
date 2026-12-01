"""Repositories - the only place that speaks SQL.

Services depend on these rather than on the session directly, which keeps the
microservice boundaries honest and makes the data layer swappable.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional, Sequence

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, selectinload

from .db import utcnow
from .models import (
    EVENT_CANCELLED,
    EVENT_COMPLETED,
    EVENT_PUBLISHED,
    REG_CANCELLED,
    REG_CONFIRMED,
    REG_WAITLISTED,
    Attendance,
    AuditLog,
    Certificate,
    ChatTurn,
    Event,
    EventReport,
    Feedback,
    KnowledgeDoc,
    Notification,
    OccupancyReading,
    Registration,
    User,
    Venue,
)


# --------------------------------------------------------------------------- #
# Users
# --------------------------------------------------------------------------- #
class UserRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, user_id: int) -> Optional[User]:
        return self.session.get(User, user_id)

    def by_email(self, email: str) -> Optional[User]:
        return self.session.scalar(select(User).where(User.email == email.strip().lower()))

    def create(self, **kwargs: Any) -> User:
        user = User(**kwargs)
        self.session.add(user)
        self.session.flush()
        return user

    def list(self, role: Optional[str] = None, limit: int = 200) -> Sequence[User]:
        stmt = select(User).order_by(User.id)
        if role:
            stmt = stmt.where(User.role == role)
        return self.session.scalars(stmt.limit(limit)).all()

    def count(self, role: Optional[str] = None) -> int:
        stmt = select(func.count(User.id))
        if role:
            stmt = stmt.where(User.role == role)
        return int(self.session.scalar(stmt) or 0)


# --------------------------------------------------------------------------- #
# Venues
# --------------------------------------------------------------------------- #
class VenueRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, venue_id: int) -> Optional[Venue]:
        return self.session.get(Venue, venue_id)

    def list(self) -> Sequence[Venue]:
        return self.session.scalars(select(Venue).order_by(Venue.name)).all()

    def create(self, **kwargs: Any) -> Venue:
        venue = Venue(**kwargs)
        self.session.add(venue)
        self.session.flush()
        return venue


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #
class EventRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, event_id: int, with_relations: bool = False) -> Optional[Event]:
        if not with_relations:
            return self.session.get(Event, event_id)
        return self.session.scalar(
            select(Event)
            .options(selectinload(Event.venue), selectinload(Event.organizer))
            .where(Event.id == event_id)
        )

    def create(self, **kwargs: Any) -> Event:
        event = Event(**kwargs)
        self.session.add(event)
        self.session.flush()
        return event

    def delete(self, event: Event) -> None:
        self.session.delete(event)

    def _base(self, include_unpublished: bool = False) -> Select:
        stmt = select(Event).options(selectinload(Event.venue), selectinload(Event.organizer))
        if not include_unpublished:
            stmt = stmt.where(Event.status.in_([EVENT_PUBLISHED, EVENT_COMPLETED]))
        return stmt

    def search(
        self,
        query: Optional[str] = None,
        category: Optional[str] = None,
        department: Optional[str] = None,
        status: Optional[str] = None,
        upcoming_only: bool = False,
        organizer_id: Optional[int] = None,
        include_unpublished: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[Event]:
        stmt = self._base(include_unpublished)
        if query:
            like = f"%{query.strip().lower()}%"
            stmt = stmt.where(
                func.lower(Event.title).like(like) | func.lower(Event.description).like(like)
            )
        if category:
            stmt = stmt.where(Event.category == category)
        if department:
            stmt = stmt.where(Event.department == department)
        if status:
            stmt = stmt.where(Event.status == status)
        if organizer_id:
            stmt = stmt.where(Event.organizer_id == organizer_id)
        if upcoming_only:
            stmt = stmt.where(Event.ends_at >= utcnow())
        stmt = stmt.order_by(Event.starts_at).offset(offset).limit(limit)
        return self.session.scalars(stmt).all()

    def upcoming(self, limit: int = 100) -> Sequence[Event]:
        return self.search(upcoming_only=True, status=EVENT_PUBLISHED, limit=limit)

    def all_for_index(self) -> Sequence[Event]:
        return self.session.scalars(
            select(Event).where(Event.status != EVENT_CANCELLED)
        ).all()

    def live(self) -> Sequence[Event]:
        now = utcnow()
        return self.session.scalars(
            select(Event)
            .options(selectinload(Event.venue))
            .where(Event.starts_at <= now, Event.ends_at >= now, Event.status == EVENT_PUBLISHED)
            .order_by(Event.starts_at)
        ).all()

    def past(self, limit: int = 200) -> Sequence[Event]:
        return self.session.scalars(
            select(Event)
            .where(Event.ends_at < utcnow(), Event.status != EVENT_CANCELLED)
            .order_by(Event.ends_at.desc())
            .limit(limit)
        ).all()

    def count(self, status: Optional[str] = None) -> int:
        stmt = select(func.count(Event.id))
        if status:
            stmt = stmt.where(Event.status == status)
        return int(self.session.scalar(stmt) or 0)

    def count_upcoming(self) -> int:
        return int(
            self.session.scalar(
                select(func.count(Event.id)).where(
                    Event.starts_at >= utcnow(), Event.status == EVENT_PUBLISHED
                )
            )
            or 0
        )

    def conflicts(
        self, starts_at: datetime, ends_at: datetime, venue_id: Optional[int] = None,
        exclude_event_id: Optional[int] = None,
    ) -> Sequence[Event]:
        """Overlapping events - venue double-booking and calendar clashes."""
        stmt = select(Event).where(
            Event.status.in_([EVENT_PUBLISHED, EVENT_COMPLETED]),
            Event.starts_at < ends_at,
            Event.ends_at > starts_at,
        )
        if venue_id is not None:
            stmt = stmt.where(Event.venue_id == venue_id)
        if exclude_event_id is not None:
            stmt = stmt.where(Event.id != exclude_event_id)
        return self.session.scalars(stmt).all()

    def categories(self) -> list[str]:
        return [r for r in self.session.scalars(select(Event.category).distinct()).all() if r]

    def departments(self) -> list[str]:
        return [r for r in self.session.scalars(select(Event.department).distinct()).all() if r]


# --------------------------------------------------------------------------- #
# Registrations
# --------------------------------------------------------------------------- #
class RegistrationRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, registration_id: int) -> Optional[Registration]:
        return self.session.get(Registration, registration_id)

    def by_event_and_user(self, event_id: int, user_id: int) -> Optional[Registration]:
        return self.session.scalar(
            select(Registration).where(
                Registration.event_id == event_id, Registration.user_id == user_id
            )
        )

    def by_qr_token(self, token: str) -> Optional[Registration]:
        if not token:
            return None
        return self.session.scalar(select(Registration).where(Registration.qr_token == token))

    def create(self, **kwargs: Any) -> Registration:
        registration = Registration(**kwargs)
        self.session.add(registration)
        self.session.flush()
        return registration

    def for_user(self, user_id: int, active_only: bool = True) -> Sequence[Registration]:
        stmt = (
            select(Registration)
            .options(selectinload(Registration.event).selectinload(Event.venue))
            .where(Registration.user_id == user_id)
        )
        if active_only:
            stmt = stmt.where(Registration.status != REG_CANCELLED)
        return self.session.scalars(stmt.order_by(Registration.created_at.desc())).all()

    def for_event(self, event_id: int, status: Optional[str] = None) -> Sequence[Registration]:
        stmt = (
            select(Registration)
            .options(selectinload(Registration.user))
            .where(Registration.event_id == event_id)
        )
        if status:
            stmt = stmt.where(Registration.status == status)
        return self.session.scalars(stmt.order_by(Registration.created_at)).all()

    def confirmed_count(self, event_id: int) -> int:
        return int(
            self.session.scalar(
                select(func.count(Registration.id)).where(
                    Registration.event_id == event_id, Registration.status == REG_CONFIRMED
                )
            )
            or 0
        )

    def waitlist_count(self, event_id: int) -> int:
        return int(
            self.session.scalar(
                select(func.count(Registration.id)).where(
                    Registration.event_id == event_id, Registration.status == REG_WAITLISTED
                )
            )
            or 0
        )

    def next_waitlisted(self, event_id: int) -> Optional[Registration]:
        return self.session.scalar(
            select(Registration)
            .where(Registration.event_id == event_id, Registration.status == REG_WAITLISTED)
            .order_by(Registration.waitlist_position, Registration.created_at)
            .limit(1)
        )

    def total(self) -> int:
        return int(
            self.session.scalar(
                select(func.count(Registration.id)).where(Registration.status != REG_CANCELLED)
            )
            or 0
        )

    def user_event_ids(self, user_id: int) -> set[int]:
        rows = self.session.scalars(
            select(Registration.event_id).where(
                Registration.user_id == user_id, Registration.status != REG_CANCELLED
            )
        ).all()
        return set(rows)

    def interaction_pairs(self) -> list[tuple[int, int]]:
        """(user_id, event_id) pairs feeding collaborative filtering."""
        return [
            (int(u), int(e))
            for u, e in self.session.execute(
                select(Registration.user_id, Registration.event_id).where(
                    Registration.status != REG_CANCELLED
                )
            ).all()
        ]

    def registrations_by_day(self, days: int = 30) -> list[tuple[str, int]]:
        since = utcnow() - timedelta(days=days)
        rows = self.session.execute(
            select(func.date(Registration.created_at), func.count(Registration.id))
            .where(Registration.created_at >= since)
            .group_by(func.date(Registration.created_at))
            .order_by(func.date(Registration.created_at))
        ).all()
        return [(str(day), int(count)) for day, count in rows]


# --------------------------------------------------------------------------- #
# Attendance
# --------------------------------------------------------------------------- #
class AttendanceRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, event_id: int, user_id: int) -> Optional[Attendance]:
        return self.session.scalar(
            select(Attendance).where(
                Attendance.event_id == event_id, Attendance.user_id == user_id
            )
        )

    def create(self, **kwargs: Any) -> Attendance:
        attendance = Attendance(**kwargs)
        self.session.add(attendance)
        self.session.flush()
        return attendance

    def count_for_event(self, event_id: int) -> int:
        return int(
            self.session.scalar(
                select(func.count(Attendance.id)).where(Attendance.event_id == event_id)
            )
            or 0
        )

    def for_event(self, event_id: int) -> Sequence[Attendance]:
        return self.session.scalars(
            select(Attendance)
            .where(Attendance.event_id == event_id)
            .order_by(Attendance.checked_in_at)
        ).all()

    def user_event_ids(self, user_id: int) -> set[int]:
        return set(
            self.session.scalars(
                select(Attendance.event_id).where(Attendance.user_id == user_id)
            ).all()
        )

    def total(self) -> int:
        return int(self.session.scalar(select(func.count(Attendance.id))) or 0)

    def history(self, limit: int = 500) -> list[dict[str, Any]]:
        """Completed events with registered/attended pairs - training data."""
        rows = self.session.execute(
            select(
                Event.id,
                Event.category,
                Event.capacity,
                Event.starts_at,
                Event.is_paid,
                func.count(func.distinct(Registration.id)),
                func.count(func.distinct(Attendance.id)),
            )
            .join(Registration, Registration.event_id == Event.id, isouter=True)
            .join(Attendance, Attendance.event_id == Event.id, isouter=True)
            .where(Event.ends_at < utcnow(), Event.status != EVENT_CANCELLED)
            .group_by(Event.id)
            .order_by(Event.ends_at.desc())
            .limit(limit)
        ).all()
        return [
            {
                "event_id": int(r[0]),
                "category": r[1],
                "capacity": int(r[2] or 0),
                "starts_at": r[3],
                "is_paid": bool(r[4]),
                "registered": int(r[5] or 0),
                "attended": int(r[6] or 0),
            }
            for r in rows
        ]


# --------------------------------------------------------------------------- #
# Feedback
# --------------------------------------------------------------------------- #
class FeedbackRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, **kwargs: Any) -> Feedback:
        feedback = Feedback(**kwargs)
        self.session.add(feedback)
        self.session.flush()
        return feedback

    def by_event_and_user(self, event_id: int, user_id: int) -> Optional[Feedback]:
        return self.session.scalar(
            select(Feedback).where(Feedback.event_id == event_id, Feedback.user_id == user_id)
        )

    def for_event(self, event_id: int) -> Sequence[Feedback]:
        return self.session.scalars(
            select(Feedback).where(Feedback.event_id == event_id).order_by(Feedback.created_at)
        ).all()

    def average_rating(self, event_id: Optional[int] = None) -> Optional[float]:
        stmt = select(func.avg(Feedback.rating))
        if event_id is not None:
            stmt = stmt.where(Feedback.event_id == event_id)
        value = self.session.scalar(stmt)
        return None if value is None else round(float(value), 2)

    def sentiment_split(self, event_id: Optional[int] = None) -> dict[str, int]:
        stmt = select(Feedback.sentiment_label, func.count(Feedback.id))
        if event_id is not None:
            stmt = stmt.where(Feedback.event_id == event_id)
        rows = self.session.execute(stmt.group_by(Feedback.sentiment_label)).all()
        split = {"positive": 0, "neutral": 0, "negative": 0}
        for label, count in rows:
            split[str(label)] = int(count)
        return split

    def recent(self, limit: int = 20) -> Sequence[Feedback]:
        return self.session.scalars(
            select(Feedback).order_by(Feedback.created_at.desc()).limit(limit)
        ).all()

    def all(self) -> Sequence[Feedback]:
        return self.session.scalars(select(Feedback)).all()


# --------------------------------------------------------------------------- #
# Occupancy
# --------------------------------------------------------------------------- #
class OccupancyRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, **kwargs: Any) -> OccupancyReading:
        reading = OccupancyReading(**kwargs)
        self.session.add(reading)
        self.session.flush()
        return reading

    def latest_for_event(self, event_id: int) -> Sequence[OccupancyReading]:
        """Most recent reading per zone."""
        rows = self.session.scalars(
            select(OccupancyReading)
            .where(OccupancyReading.event_id == event_id)
            .order_by(OccupancyReading.recorded_at.desc())
            .limit(200)
        ).all()
        seen: dict[str, OccupancyReading] = {}
        for row in rows:
            seen.setdefault(row.zone, row)
        return list(seen.values())

    def series_for_event(self, event_id: int, limit: int = 240) -> Sequence[OccupancyReading]:
        return list(
            reversed(
                self.session.scalars(
                    select(OccupancyReading)
                    .where(OccupancyReading.event_id == event_id)
                    .order_by(OccupancyReading.recorded_at.desc())
                    .limit(limit)
                ).all()
            )
        )

    def peak_for_event(self, event_id: int) -> int:
        """Highest simultaneous head count across all zones.

        A multi-zone venue reports one row per zone per timestamp, so the peak
        is the maximum of the per-timestamp totals - taking max(head_count)
        would report only the busiest single zone.
        """
        totals = (
            select(func.sum(OccupancyReading.head_count).label("total"))
            .where(OccupancyReading.event_id == event_id)
            .group_by(OccupancyReading.recorded_at)
            .subquery()
        )
        return int(self.session.scalar(select(func.max(totals.c.total))) or 0)


# --------------------------------------------------------------------------- #
# Notifications, certificates, reports, chat, audit, knowledge
# --------------------------------------------------------------------------- #
class NotificationRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, **kwargs: Any) -> Notification:
        notification = Notification(**kwargs)
        self.session.add(notification)
        self.session.flush()
        return notification

    def for_user(self, user_id: int, limit: int = 50) -> Sequence[Notification]:
        return self.session.scalars(
            select(Notification)
            .where(Notification.user_id == user_id)
            .order_by(Notification.created_at.desc())
            .limit(limit)
        ).all()

    def unread_count(self, user_id: int) -> int:
        return int(
            self.session.scalar(
                select(func.count(Notification.id)).where(
                    Notification.user_id == user_id, Notification.read_at.is_(None)
                )
            )
            or 0
        )

    def mark_read(self, user_id: int) -> int:
        rows = self.session.scalars(
            select(Notification).where(
                Notification.user_id == user_id, Notification.read_at.is_(None)
            )
        ).all()
        for row in rows:
            row.read_at = utcnow()
        return len(rows)


class CertificateRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, **kwargs: Any) -> Certificate:
        certificate = Certificate(**kwargs)
        self.session.add(certificate)
        self.session.flush()
        return certificate

    def get(self, event_id: int, user_id: int) -> Optional[Certificate]:
        return self.session.scalar(
            select(Certificate).where(
                Certificate.event_id == event_id, Certificate.user_id == user_id
            )
        )

    def by_serial(self, serial: str) -> Optional[Certificate]:
        return self.session.scalar(select(Certificate).where(Certificate.serial == serial))

    def for_user(self, user_id: int) -> Sequence[Certificate]:
        return self.session.scalars(
            select(Certificate)
            .where(Certificate.user_id == user_id)
            .order_by(Certificate.issued_at.desc())
        ).all()


class ReportRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, **kwargs: Any) -> EventReport:
        report = EventReport(**kwargs)
        self.session.add(report)
        self.session.flush()
        return report

    def latest_for_event(self, event_id: int) -> Optional[EventReport]:
        return self.session.scalar(
            select(EventReport)
            .where(EventReport.event_id == event_id)
            .order_by(EventReport.generated_at.desc())
            .limit(1)
        )


class ChatRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, **kwargs: Any) -> ChatTurn:
        turn = ChatTurn(**kwargs)
        self.session.add(turn)
        self.session.flush()
        return turn

    def escalations(self, limit: int = 50) -> Sequence[ChatTurn]:
        return self.session.scalars(
            select(ChatTurn)
            .where(ChatTurn.escalated.is_(True))
            .order_by(ChatTurn.created_at.desc())
            .limit(limit)
        ).all()

    def stats(self) -> dict[str, Any]:
        total = int(self.session.scalar(select(func.count(ChatTurn.id))) or 0)
        escalated = int(
            self.session.scalar(
                select(func.count(ChatTurn.id)).where(ChatTurn.escalated.is_(True))
            )
            or 0
        )
        avg_conf = self.session.scalar(select(func.avg(ChatTurn.confidence)))
        return {
            "total_turns": total,
            "escalated": escalated,
            "escalation_rate": round(escalated / total, 3) if total else 0.0,
            "avg_confidence": round(float(avg_conf), 3) if avg_conf is not None else 0.0,
        }


class AuditRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def log(
        self, action: str, actor_id: Optional[int] = None, entity: str = "",
        entity_id: Optional[int] = None, meta: Optional[dict] = None, ip: str = "",
    ) -> AuditLog:
        entry = AuditLog(
            action=action, actor_id=actor_id, entity=entity, entity_id=entity_id,
            meta=meta or {}, ip=ip,
        )
        self.session.add(entry)
        self.session.flush()
        return entry

    def recent(self, limit: int = 100) -> Sequence[AuditLog]:
        return self.session.scalars(
            select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)
        ).all()


class KnowledgeRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, **kwargs: Any) -> KnowledgeDoc:
        doc = KnowledgeDoc(**kwargs)
        self.session.add(doc)
        self.session.flush()
        return doc

    def all(self) -> Sequence[KnowledgeDoc]:
        return self.session.scalars(select(KnowledgeDoc).order_by(KnowledgeDoc.id)).all()

    def count(self) -> int:
        return int(self.session.scalar(select(func.count(KnowledgeDoc.id))) or 0)


class Repositories:
    """Convenience bundle so a service takes one argument instead of eight."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.users = UserRepository(session)
        self.venues = VenueRepository(session)
        self.events = EventRepository(session)
        self.registrations = RegistrationRepository(session)
        self.attendance = AttendanceRepository(session)
        self.feedback = FeedbackRepository(session)
        self.occupancy = OccupancyRepository(session)
        self.notifications = NotificationRepository(session)
        self.certificates = CertificateRepository(session)
        self.reports = ReportRepository(session)
        self.chat = ChatRepository(session)
        self.audit = AuditRepository(session)
        self.knowledge = KnowledgeRepository(session)

    def commit(self) -> None:
        self.session.commit()

    def rollback(self) -> None:
        self.session.rollback()
